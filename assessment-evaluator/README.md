# 🧮 AI Assessment Evaluator — Python · ML · GenAI · Django

This app grades participant submissions against a **problem statement + rubric**. You can also give it a **dataset** and a **reference solution** (both optional).
It produces an **Excel report** with:

- scores for each rubric criterion
- areas of strength
- areas of improvement
- small mistakes with suggested fixes
- flags for submissions that need a manual review

Grading is strict. The score cap is set in the sidebar. By default nobody can score above **85/100**, even with excellent work.

---

## What it accepts

| Input | Formats |
|---|---|
| Submissions | `.py .ipynb .pdf .html .xlsx/.xls .csv .json .docx .txt .md .sql`, Django projects, `.zip`/`.tar.gz`. Zips can contain **multiple folders and nested zips**. |
| Problem statement | Paste it as text, or upload pdf / docx / md / txt / ipynb / html |
| Rubric | `.xlsx`/`.csv` (columns *Criterion*, *Max Marks*, *Description*), or pdf / docx / text that the LLM turns into a table. It can also be **auto-generated** from the problem statement. You review the rubric in an editable table before grading starts. |
| Dataset (optional) | csv / xlsx / json / zip. The evaluator only sees the column schema and some sample rows. |
| Reference solution (optional) | Any format. It is used as a guide. Other valid approaches still get full credit. |

### Three ways to upload submissions
1. **Bulk ZIP**: each top-level folder, zip or file is one participant. A single wrapping folder such as `submissions/` is removed automatically.
   ```
   batch.zip
   ├── Alice/            (any files, sub-folders, nested zips)
   ├── Bob.zip
   └── Carol.ipynb
   ```
2. **Multiple uploads**: each uploaded file is one participant.
3. **Single participant**: all uploaded files belong to one person.

Use **Inspect extracted content** on tab 2 to see exactly what the AI will read.

---

## How the app keeps scoring strict and grounded

| Guard | What it does |
|---|---|
| Strict calibration prompt | Each criterion is scored in fixed bands: 0 = missing, 1–30% = broken, 31–55% = partial, 56–75% = gaps, 76–90% = solid. Above 90% almost never happens. When unsure, the model picks the lower band. |
| Evidence required | Every score above 0 must quote the submission. The app **checks that each quote really exists** in the submission. If it doesn't, that criterion is capped at 40%. This stops made-up or irrelevant scores. |
| Relevance check | A submission that is off-topic, a blank template or the question pasted back is capped at 10%. It is also flagged for review. |
| Empty / unreadable | Gets 0 automatically, with no LLM call. Includes scanned PDFs and image-only submissions. |
| Automated static checks | These run before the LLM and are passed to it as facts. They catch syntax errors, bare `except`, swallowed errors, unused imports, hard-coded keys, and notebooks that weren't executed or ran out of order. For ML they catch missing `random_state`, data leakage and models with no metrics. For GenAI they catch LLM calls without error handling and RAG with no chunking. For Django they catch `DEBUG=True`, a hard-coded `SECRET_KEY`, `ALLOWED_HOSTS=['*']`, `csrf_exempt`, raw SQL, and missing tests or requirements. |
| Score cap (85) | **Compress** mode (default): scores above 60 are scaled down so that a raw 100 becomes 85. Top performers stay in their relative order. **Hard** mode simply cuts anything above the cap. Criterion scores are scaled by the same factor, so they always add up to the final score. |
| Consistency | Temperature is set to 0. You can run each submission 2–3 times and average the results. If the runs disagree a lot, the criterion is flagged. |
| Secret redaction | API keys and passwords found in submissions are redacted before anything is sent to the LLM. |

### Excel report sheets
`Summary` · `Criterion Details` (raw vs final score, justification, verified evidence) · `Small Mistakes` · `Automated Checks` · `Statistics` · `Rubric & Settings`

---

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add your API key
streamlit run app.py
```
Offline self-tests (fake LLM, no key needed): `python -m tests.test_pipeline` and `python -m tests.test_robustness`

**Results look wrong?** Open a participant on tab 3 → **🔧 Debug** to see how many characters were read and the raw model output. Use *Evaluate only these participants* to trial 2–3 submissions before running the whole batch.

## Deploy: GitHub → Streamlit Community Cloud
1. Create a **private** GitHub repo, then push this folder:
   ```bash
   git init && git add . && git commit -m "AI assessment evaluator"
   git branch -M main
   git remote add origin https://github.com/<you>/ai-assessment-evaluator.git
   git push -u origin main
   ```
   `.gitignore` already keeps `secrets.toml` out of the repo.
2. Go to **share.streamlit.io**, choose **Create app**, pick the repo and branch `main`, and set the main file to `app.py`.
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   APP_PASSWORD = "your-password"
   ```
   To use OpenAI instead, add `OPENAI_API_KEY`. For Azure or a gateway, also add `OPENAI_BASE_URL`.
4. Click **Deploy**. Every `git push` redeploys the app automatically.

Upload limit is 500 MB (set in `.streamlit/config.toml`).

## Tuning
- Change the grading rules in `evaluator/prompts.py` (`SYSTEM_PROMPT`).
- Change grade bands in `evaluator/engine.py` → `grade_band()`.
- Add static checks in `evaluator/static_checks.py`.
- Change the cap, cap mode, guard percentages, parallelism and context size in the sidebar.

## Cost and speed
Each submission uses one LLM call per run. With a Sonnet-class model and a typical notebook, a batch of 40 takes about 3–6 minutes with 3 parallel workers. Raising *Parallel evaluations* speeds this up, but you may hit API rate limits.

> AI grading is a strong first pass. Always review submissions flagged in the **Review Flags** column before you publish marks.
