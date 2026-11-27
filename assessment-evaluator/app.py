"""
AI Assessment Evaluator – Python | ML | GenAI | Django
Streamlit front-end. Run locally:  streamlit run app.py
"""
from __future__ import annotations

import io
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd
import streamlit as st

from evaluator.engine import EvalResult, EvalSettings, Evaluator, generate_rubric, structure_rubric
from evaluator.extractors import read_reference, split_bulk_zip, submission_from_uploads, _clean_name
from evaluator.llm import LLMClient, LLMConfig
from evaluator.report import build_report
from evaluator.rubric import criteria_to_df, df_to_criteria, load_rubric_file

st.set_page_config(page_title="AI Assessment Evaluator", page_icon="🧮", layout="wide")

ANTHROPIC_MODELS = ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5", "Custom…"]
OPENAI_MODELS = ["gpt-4.1", "gpt-4o", "gpt-4.1-mini", "Custom…"]
TRACKS = ["Auto-detect", "Python programming", "Machine Learning", "Generative AI / LLM apps",
          "Django web development", "Data analysis (pandas / Excel)"]


def secret(key: str, default: str = "") -> str:
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:  # noqa: BLE001  (no secrets.toml locally)
        return os.getenv(key, default)


# ---------------------------------------------------------------- password gate
pw = secret("APP_PASSWORD")
if pw and not st.session_state.get("authed"):
    st.title("🔒 AI Assessment Evaluator")
    entered = st.text_input("Password", type="password")
    if st.button("Enter"):
        if entered == pw:
            st.session_state.authed = True
            st.rerun()
        st.error("Wrong password")
    st.stop()

ss = st.session_state
ss.setdefault("criteria_df", None)
ss.setdefault("results", None)
ss.setdefault("report", None)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Model")
    provider = st.radio("Provider", ["anthropic", "openai"], horizontal=True,
                        format_func=lambda x: "Anthropic (Claude)" if x == "anthropic" else "OpenAI / compatible")
    models = ANTHROPIC_MODELS if provider == "anthropic" else OPENAI_MODELS
    default_model = secret("ANTHROPIC_MODEL" if provider == "anthropic" else "OPENAI_MODEL")
    if default_model and default_model not in models:
        models = [default_model] + models
    model = st.selectbox("Model", models, index=models.index(default_model) if default_model in models else 0)
    if model == "Custom…":
        model = st.text_input("Model id")
    key_name = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
    stored_key = secret(key_name)
    api_key = st.text_input(f"{key_name}", value="", type="password",
                            placeholder="Loaded from secrets ✔" if stored_key else "paste key") or stored_key
    base_url = None
    if provider == "openai":
        base_url = st.text_input("Base URL (optional – Azure/gateway)", value=secret("OPENAI_BASE_URL")) or None

    st.header("🎯 Strictness")
    cap = st.number_input("Maximum score anyone can get (/100)", 50.0, 100.0, 85.0, 1.0)
    cap_mode = st.radio("Cap method", ["compress", "hard"], horizontal=True,
                        format_func=lambda x: "Compress top band" if x == "compress" else "Hard cap",
                        help="Compress: scores above the knee are squeezed so 100→cap; keeps ranking between "
                             "top performers.\nHard: anything above cap becomes cap.")
    knee = st.slider("Compression starts at", 40, int(cap), min(60, int(cap)), disabled=cap_mode == "hard")
    track = st.selectbox("Assessment track", TRACKS)
    runs = st.select_slider("Runs per submission (averaged)", [1, 2, 3], 1,
                            help="2–3 runs average out model variance; costs more.")
    workers = st.slider("Parallel evaluations", 1, 8, 3)
    char_budget = st.select_slider("Max submission characters sent", [60_000, 120_000, 200_000, 300_000], 120_000)
    with st.expander("Advanced guards"):
        irr = st.slider("Irrelevant submission max (%)", 0, 30, 10)
        unv = st.slider("Criterion cap when evidence not found (%)", 0, 100, 40)

settings = EvalSettings(score_cap=cap, cap_mode=cap_mode, compress_knee=float(knee), irrelevant_cap_pct=float(irr),
                        unverified_cap_pct=float(unv), char_budget=int(char_budget), runs=int(runs), track=track)


def get_client() -> LLMClient | None:
    if not api_key:
        st.error("Add an API key in the sidebar (or in Streamlit secrets).")
        return None
    if not model:
        st.error("Choose a model.")
        return None
    return LLMClient(LLMConfig(provider=provider, model=model, api_key=api_key, base_url=base_url))


# ---------------------------------------------------------------- header
st.title("🧮 AI Assessment Evaluator")
st.caption("Python • Machine Learning • GenAI • Django — strict rubric-based grading with evidence, "
           "small-mistake detection and an Excel report.")

tab1, tab2, tab3 = st.tabs(["1️⃣ Assessment setup", "2️⃣ Submissions", "3️⃣ Evaluate & report"])

# ================================================================ TAB 1
with tab1:
    assessment_name = st.text_input("Assessment name", value=ss.get("assessment_name", "Assessment"))
    ss.assessment_name = assessment_name

    st.subheader("Problem statement *")
    c1, c2 = st.columns([2, 1])
    with c1:
        problem_text = st.text_area("Paste problem statement", height=200, key="problem_text")
    with c2:
        prob_files = st.file_uploader("…or upload (pdf/docx/md/txt/ipynb/html)", accept_multiple_files=True,
                                      key="prob_files")
    problem = problem_text + "".join("\n\n" + read_reference(f.name, f.getvalue()) for f in prob_files or [])

    st.subheader("Rubric *")
    r1, r2 = st.columns([1, 1])
    with r1:
        rub_file = st.file_uploader("Upload rubric (xlsx/csv best; pdf/docx/txt also work)", key="rub_file")
        rub_text = st.text_area("…or paste rubric text", height=120, key="rub_text")
    with r2:
        tmpl = pd.DataFrame({"Criterion": ["Problem understanding & approach", "Code correctness & functionality",
                                           "Model / solution quality", "Evaluation & results interpretation",
                                           "Code quality & best practices", "Documentation & explanation"],
                             "Max Marks": [10, 25, 20, 20, 15, 10],
                             "Description": ["What full marks look like…"] * 6})
        b = io.BytesIO()
        tmpl.to_excel(b, index=False)
        st.download_button("⬇️ Rubric template (.xlsx)", b.getvalue(), "rubric_template.xlsx")
        load_btn = st.button("📥 Load rubric", type="primary")
        gen_btn = st.button("✨ Auto-generate rubric from problem statement")

    if load_btn:
        crit, raw = (None, rub_text)
        if rub_file is not None:
            crit, raw = load_rubric_file(rub_file.name, rub_file.getvalue())
        if not crit and raw.strip():
            client = get_client()
            if client:
                with st.spinner("Structuring rubric with the LLM…"):
                    crit = structure_rubric(client, raw)
        if crit:
            ss.criteria_df = criteria_to_df(crit)
        else:
            st.warning("Could not read a rubric. Upload an xlsx/csv with Criterion + Max Marks columns, or paste text.")
    if gen_btn:
        if not problem.strip():
            st.warning("Add the problem statement first.")
        else:
            client = get_client()
            if client:
                with st.spinner("Generating rubric…"):
                    ss.criteria_df = criteria_to_df(generate_rubric(client, problem))

    if ss.criteria_df is not None:
        st.markdown("**Review / edit the rubric** (this exact table is used for grading):")
        ss.criteria_df = st.data_editor(ss.criteria_df, num_rows="dynamic", width="stretch",
                                        column_config={"name": "Criterion", "max_marks": st.column_config.NumberColumn(
                                            "Max marks", min_value=0.5, step=0.5), "description": st.column_config.TextColumn(
                                            "Description / expectations", width="large")}, key="rub_editor")
        tot = pd.to_numeric(ss.criteria_df["max_marks"], errors="coerce").sum()
        st.caption(f"Total marks: **{tot:g}** — final score is reported out of 100 and capped at {cap:g}.")

    st.subheader("Optional context")
    o1, o2 = st.columns(2)
    with o1:
        ds_files = st.file_uploader("Dataset(s) – csv/xlsx/json/zip (schema + sample rows are used)",
                                    accept_multiple_files=True, key="ds_files")
    with o2:
        sol_files = st.file_uploader("Reference solution – any format", accept_multiple_files=True, key="sol_files")
    extra = st.text_area("Extra instructions for the evaluator (optional)",
                         placeholder="e.g. Penalise use of global variables. Must use LangChain. Ignore UI styling.")
    settings.extra_instructions = extra
    dataset_ctx = "\n\n".join(read_reference(f.name, f.getvalue(), 15000) for f in ds_files or [])
    solution_ctx = "\n\n".join(read_reference(f.name, f.getvalue(), 40000) for f in sol_files or [])

# ================================================================ TAB 2
with tab2:
    mode = st.radio("How are submissions organised?", [
        "Bulk ZIP – one folder / zip / file per participant inside",
        "Multiple uploads – each uploaded file (or zip) is one participant",
        "Single participant – all uploaded files belong to one person"])
    uploads = st.file_uploader("Upload submissions (.zip .py .ipynb .pdf .html .xlsx .json .docx .csv …)",
                               accept_multiple_files=True, key="subs")
    single_name = ""
    if mode.startswith("Single"):
        single_name = st.text_input("Participant name", "Participant 1")

    submissions = []
    if uploads:
        with st.spinner("Extracting files…"):
            if mode.startswith("Bulk"):
                for up in uploads:
                    if up.name.lower().endswith((".zip", ".tar", ".tgz", ".tar.gz")):
                        submissions.extend(split_bulk_zip(up.name, up.getvalue()))
                    else:
                        submissions.append(submission_from_uploads(_clean_name(up.name), [(up.name, up.getvalue())]))
            elif mode.startswith("Multiple"):
                submissions = [submission_from_uploads(_clean_name(up.name), [(up.name, up.getvalue())])
                               for up in uploads]
            else:
                submissions = [submission_from_uploads(single_name or "Participant",
                                                       [(u.name, u.getvalue()) for u in uploads])]
        # de-duplicate participant names
        seen = {}
        for s in submissions:
            if s.participant in seen:
                seen[s.participant] += 1
                s.participant = f"{s.participant} ({seen[s.participant]})"
            else:
                seen[s.participant] = 1
        ss.submissions = submissions
        prev = pd.DataFrame([{"Participant": s.participant, "Files": len(s.files),
                              "Readable": len(s.readable_files()),
                              "Types": ", ".join(sorted({f.ext or 'none' for f in s.files})),
                              "Warnings": " | ".join(s.warnings)[:300]} for s in submissions])
        st.success(f"Detected **{len(submissions)}** participant submission(s).")
        st.dataframe(prev, width="stretch", hide_index=True)
        with st.expander("🔍 Inspect extracted content"):
            if submissions:
                pick = st.selectbox("Participant", [s.participant for s in submissions])
                sub = next(s for s in submissions if s.participant == pick)
                st.code(sub.file_tree or "(no files)")
                ctx, trunc = sub.build_context(settings.char_budget)
                st.text_area("Text the evaluator will read", ctx[:20000] + ("\n…" if len(ctx) > 20000 else ""),
                             height=300)

# ================================================================ TAB 3
with tab3:
    subs = ss.get("submissions") or []
    criteria = df_to_criteria(ss.criteria_df) if ss.criteria_df is not None else []
    ready = bool(problem.strip()) and bool(criteria) and bool(subs)
    cols = st.columns(4)
    cols[0].metric("Problem statement", "✔" if problem.strip() else "✖")
    cols[1].metric("Rubric criteria", len(criteria))
    cols[2].metric("Participants", len(subs))
    cols[3].metric("Score cap", f"{cap:g}")
    if not ready:
        st.info("Complete the problem statement, rubric (click **Load rubric**) and submissions first.")

    only = st.multiselect("Evaluate only these participants (leave empty = all) – useful for a quick trial run",
                          [x.participant for x in subs])
    if st.button("🚀 Evaluate submissions", type="primary", disabled=not ready):
        client = get_client()
        if only:
            subs = [x for x in subs if x.participant in only]
        if client:
            ev = Evaluator(client, criteria, problem, dataset_ctx, solution_ctx, settings)
            results: list[EvalResult] = []
            bar = st.progress(0.0, text="Starting…")
            log = st.empty()
            t0 = time.time()

            def run(sub):
                try:
                    return ev.evaluate(sub)
                except Exception as e:  # noqa: BLE001
                    r = EvalResult(participant=sub.participant, status="ERROR", error=str(e)[:500],
                                   files=[f.path for f in sub.files])
                    r.review_flags.append("Evaluation failed – re-run this participant.")
                    return r

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(run, s): s for s in subs}
                for i, fut in enumerate(as_completed(futs), 1):
                    r = fut.result()
                    results.append(r)
                    bar.progress(i / len(subs), text=f"{i}/{len(subs)} evaluated – last: {r.participant} "
                                                       f"({r.final_score if r.status == 'OK' else r.status})")
            order = {s.participant: k for k, s in enumerate(subs)}
            results.sort(key=lambda r: order.get(r.participant, 0))
            ss.results = results
            ss.report = build_report(results, criteria, settings, f"{provider}:{model}", assessment_name)
            log.success(f"Done in {time.time() - t0:.0f}s")

    if ss.results:
        results = ss.results
        df = pd.DataFrame([{"Participant": r.participant, "Final /100": r.final_score, "Grade": r.grade,
                            "Raw % (pre-cap)": r.raw_total_pct, "Relevant": r.relevant, "Status": r.status,
                            "Flags": len(r.review_flags)} for r in results])
        st.dataframe(df, width="stretch", hide_index=True)
        fname = f"{assessment_name.replace(' ', '_')}_evaluation_{datetime.now():%Y%m%d_%H%M}.xlsx"
        st.download_button("⬇️ Download Excel report", ss.report, fname, type="primary",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        failed = [r for r in results if r.status == "ERROR"]
        if failed:
            st.warning(f"{len(failed)} evaluation(s) failed: " + ", ".join(r.participant for r in failed))
        for r in results:
            with st.expander(f"{r.participant} — {r.final_score}/100 · {r.grade}"
                             f"{' · ⚠ review' if r.review_flags else ''}"):
                if r.error:
                    st.error(r.error)
                st.dataframe(pd.DataFrame([{"Criterion": c.name, "Score": c.final_score, "Max": c.max_marks,
                                            "Level": c.level, "Justification": c.justification}
                                           for c in r.criteria]), hide_index=True, width="stretch")
                a, b = st.columns(2)
                a.markdown("**Areas of strength**\n" + "\n".join(f"- {x}" for x in r.strengths))
                b.markdown("**Areas of improvement**\n" + "\n".join(f"- {x}" for x in r.improvements))
                if r.small_mistakes:
                    st.markdown("**Small mistakes**")
                    st.dataframe(pd.DataFrame(r.small_mistakes), hide_index=True, width="stretch")
                if r.review_flags:
                    st.warning("\n".join(f"- {x}" for x in r.review_flags))
                with st.popover("🔧 Debug – what the model read & returned"):
                    st.caption(f"Characters read: {r.chars_read:,} · Files: {len(r.files)}")
                    st.code("\n".join(r.files[:60]) or "(none)")
                    st.code(r.raw_output or "(no model output)", language="json")
