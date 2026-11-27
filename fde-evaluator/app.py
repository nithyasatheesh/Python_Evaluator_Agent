"""Project Submission Evaluator – Streamlit app.

Upload the assignment (starter zip / problem statement / rubric) and the learners'
submissions zip. The app re-runs every exercise offline, diffs it against the starter,
flags identical code and committed secrets, asks the AI model (OpenAI or Claude) to score each learner strictly
against the rubric, and builds a criteria-wise Excel scorecard.
"""
import hmac
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from evaluator.checks import collect_evidence, evidence_summary_rows
from evaluator.excel import build_workbook
from evaluator.ingest import load_assignment, load_submissions
from evaluator.rubric_io import TEMPLATE_CSV, load_rubric
from evaluator.llm import DEFAULT_MODELS, draft_rubric, score_learner, test_connection

st.set_page_config(page_title="FDE Submission Evaluator", page_icon="📝", layout="wide")


# ---------------- access control ----------------
def check_password() -> bool:
    expected = st.secrets.get("APP_PASSWORD", "")
    if not expected:
        st.error("APP_PASSWORD is not set in Streamlit secrets. The app is locked.")
        return False
    if st.session_state.get("auth_ok"):
        return True
    pwd = st.text_input("Password", type="password")
    if pwd and hmac.compare_digest(pwd.strip(), str(expected).strip()):
        st.session_state.auth_ok = True
        st.rerun()
    elif pwd:
        st.error("Wrong password")
    return False


if not check_password():
    st.stop()

# OpenAI is used when OPENAI_API_KEY is set; otherwise Anthropic (Claude).
if st.secrets.get("OPENAI_API_KEY"):
    PROVIDER, _KEY = "openai", st.secrets["OPENAI_API_KEY"]
elif st.secrets.get("ANTHROPIC_API_KEY"):
    PROVIDER, _KEY = "anthropic", st.secrets["ANTHROPIC_API_KEY"]
else:
    PROVIDER, _KEY = "openai", ""
API_KEY = (PROVIDER, _KEY) if _KEY else None
MODEL_SECRET = "OPENAI_MODEL" if PROVIDER == "openai" else "CLAUDE_MODEL"

# ---------------- sidebar settings ----------------
with st.sidebar:
    st.header("Settings")
    cap = st.number_input("Score cap (max final score)", 50, 100, 85)
    floor = st.number_input("Score floor (min final score)", 0, 100, 60)
    st.caption("AI provider: **" + ("OpenAI" if PROVIDER == "openai" else "Anthropic (Claude)") + "**")
    model = st.text_input("Model", st.secrets.get(MODEL_SECRET, DEFAULT_MODELS[PROVIDER]))
    run_code = st.checkbox("Run learners' Python files offline", value=True,
                           help="Each file runs in a temp folder with no secrets in its environment.")
    timeout = st.slider("Run timeout per file (seconds)", 5, 120, 30)
    pass_marker = st.text_input("Success text printed by a passing file", "All checks passed")
    extra = st.text_area("Extra instructions for the evaluator (optional)",
                         placeholder="e.g. Ex3–5 are optional bonus; the client said deleted tickets go to quarantine…")
    if API_KEY and st.button("Test AI connection"):
        try:
            test_connection(API_KEY, model)
            st.success(f"Connected – model '{model}' works.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"AI connection failed: {exc}")
    if not API_KEY:
        st.warning("OPENAI_API_KEY is missing in secrets – checks will run, scoring will not.")

st.title("📝 FDE Submission Evaluator")
st.caption("Strict, evidence-based evaluation → criteria-wise Excel with strengths, improvements and flags.")

tab_a, tab_s, tab_r = st.tabs(["1. Assignment", "2. Submissions", "3. Rubric (optional)"])
with tab_a:
    assignment_files = st.file_uploader(
        "Starter zip, problem statement PDF, exercise files",
        type=["zip", "pdf", "py", "md", "txt"], accept_multiple_files=True)
with tab_s:
    submissions_zip = st.file_uploader("Learners' submissions zip", type=["zip"])
with tab_r:
    st.caption("Leave empty and the AI drafts a rubric from the assignment. A CSV/Excel table with "
               "columns criterion, max, what_checked is used exactly as given (scaled to 100). "
               "PDF, Word, Markdown or pasted text is converted by the AI, keeping your criteria and weights.")
    rubric_file = st.file_uploader("Upload rubric", type=["csv", "xlsx", "xls", "pdf", "docx", "md", "txt"])
    rubric_paste = st.text_area("…or paste the rubric", height=150,
                                placeholder="e.g. Correctness – 40\nRuns offline – 20\nCode quality – 20\nDepth – 20")
    st.download_button("Download rubric template (CSV)", TEMPLATE_CSV, "rubric_template.csv", "text/csv")

user_rubric, user_rubric_text = None, ""
if rubric_file is not None:
    try:
        user_rubric, user_rubric_text = load_rubric(rubric_file.name, rubric_file.getvalue())
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read the rubric file: {exc}")
elif rubric_paste.strip():
    user_rubric_text = rubric_paste
title = st.text_input("Report title", "FDE Batch – Hands-on Evaluation")

# ---------------- step 1: checks ----------------
if st.button("Run checks", type="primary", disabled=not (assignment_files and submissions_zip)):
    work = Path(tempfile.mkdtemp(prefix="fde_eval_"))
    with st.spinner("Unpacking…"):
        starter = load_assignment([(f.name, f.getvalue()) for f in assignment_files], work)
        learners = load_submissions(submissions_zip.getvalue(), work)
    if not learners:
        st.error("No learner folders found in the submissions zip.")
        st.stop()
    bar = st.progress(0.0, "Starting checks")
    evidence = collect_evidence(learners, starter, timeout=timeout, pass_marker=pass_marker,
                                run_code=run_code, progress=lambda p, t: bar.progress(p, t))
    st.session_state.update(starter=starter, evidence=evidence, results=None, xlsx=None)
    if user_rubric:
        st.session_state.rubric = user_rubric
        st.success(f"Using your rubric table ({len(user_rubric)} criteria).")
    elif API_KEY:
        with st.spinner("Preparing rubric with AI…"):
            try:
                st.session_state.rubric = draft_rubric(API_KEY, model, starter.docs_text,
                                                       sorted(starter.files), extra,
                                                       rubric_text=user_rubric_text)
            except Exception as exc:  # noqa: BLE001
                st.session_state.rubric = None
                st.error(f"Rubric drafting failed – using a default rubric you can edit. Reason: {exc}")

if st.session_state.get("evidence"):
    ev = st.session_state.evidence
    starter = st.session_state.starter
    st.subheader(f"Checks – {len(ev)} learners, {len(starter.files)} starter files")
    st.dataframe(pd.DataFrame(evidence_summary_rows(ev)), use_container_width=True, hide_index=True)

    # A rubric table uploaded after the checks ran is applied straight away.
    if user_rubric and st.session_state.get("rubric") != user_rubric:
        st.session_state.rubric = user_rubric
    st.subheader("Rubric (edit before scoring; Max must total 100)")
    rubric_df = st.data_editor(
        pd.DataFrame(st.session_state.get("rubric") or
                     [{"name": "Correctness", "max": 50, "what_checked": "Required parts work"},
                      {"name": "Runs offline, output matches", "max": 20, "what_checked": ""},
                      {"name": "Code quality & integrity", "max": 15, "what_checked": ""},
                      {"name": "Depth beyond the minimum", "max": 15, "what_checked": ""}]),
        num_rows="dynamic", use_container_width=True,
        key=f"rubric_editor_{hash(str(st.session_state.get('rubric')))}")
    total = int(pd.to_numeric(rubric_df["max"], errors="coerce").fillna(0).sum())
    st.write(f"Rubric total: **{total}**")

    # ---------------- step 2: scoring ----------------
    if st.button("Score learners and build Excel", type="primary",
                 disabled=(total != 100 or not API_KEY)):
        criteria = [{"name": str(r["name"]), "max": int(r["max"]), "what_checked": str(r["what_checked"])}
                    for _, r in rubric_df.iterrows() if str(r["name"]).strip()]
        results, bar = [], st.progress(0.0, "Scoring")
        for i, (name, e) in enumerate(ev.items()):
            bar.progress(i / len(ev), f"Scoring {name}")
            try:
                results.append(score_learner(API_KEY, model, starter.docs_text, criteria, e, extra))
            except Exception as exc:  # noqa: BLE001 – keep going, flag the learner
                if i == 0:
                    st.error(f"Scoring failed for the first learner, so it was stopped. Reason: {exc}")
                    st.stop()
                results.append({"name": name, "scores": [0] * len(criteria),
                                "run_summary": "", "strengths": [],
                                "improvements": ["Automatic scoring failed – score manually."],
                                "flags": f"Scoring error: {exc}"})
        bar.progress(1.0, "Done")
        st.session_state.results = results
        st.session_state.criteria = criteria
        st.session_state.xlsx = build_workbook(title, criteria, results, cap=cap, floor=floor)

if st.session_state.get("results"):
    res = st.session_state.results
    max_total = sum(int(c["max"]) for c in st.session_state.criteria) or 100
    df = pd.DataFrame([{"Participant": r["name"],
                        "Score": round(floor + sum(r["scores"]) / max_total * (cap - floor)),
                        "Flags": r["flags"]} for r in res]).sort_values("Score", ascending=False)
    st.subheader("Results")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download Excel scorecard", st.session_state.xlsx,
                       file_name=f"{title.replace(' ', '_')}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.info("Scores are an AI draft from the evidence. Review flagged learners before publishing marks.")
