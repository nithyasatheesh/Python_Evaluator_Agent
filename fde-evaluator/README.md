# FDE Submission Evaluator (Streamlit)

Evaluates a batch of learner submissions strictly against an assignment and rubric. It produces a criteria-wise Excel scorecard with areas of strength, areas of improvement and critical flags.

## What it does
1. **Unpacks** the assignment (starter zip, problem statement PDF, rubric PDF) and the submissions zip, including nested zips inside each learner's folder.
2. **Checks each learner's work** (no AI involved in this step):
   - It re-runs every exercise file offline in a temporary folder. No secrets are passed to the learner code.
   - It compares each file with the starter. An unchanged file means the learner did not attempt the exercise.
   - It flags code that is identical between learners (comments and whitespace ignored).
   - It flags committed `.env`, database files, `node_modules`, `.venv`, `dist` and API keys. Only the key's length is shown, never the key.
3. **Uses your rubric, or drafts one.** The **Rubric (optional)** tab takes a CSV/Excel table (columns `criterion, max, what_checked`; used exactly, scaled to 100), a PDF/Word/Markdown file, or pasted text (the AI converts it, keeping your criteria and weights). If you leave it empty, the AI drafts a rubric from the brief. Either way you can edit it in the app before scoring. A CSV template can be downloaded from that tab.
4. **Scores each learner with an AI model (OpenAI or Claude)** using that evidence. Every learner gets at least 3 areas of improvement. Each score is limited to its criterion's maximum before it goes into the sheet.
5. **Builds the Excel file** with three tabs (Scores, Rubric, Notes). There is one Score column: each learner's marks are scaled into the floor–cap range (full marks = 85, zero = 60 by default), so differences between learners are kept. Score and band are formulas, and the cap and floor are editable cells.

## Deploy on Streamlit Community Cloud
1. Create a **private** GitHub repo and push these files:
   ```
   app.py
   requirements.txt
   README.md
   .gitignore
   .streamlit/config.toml
   .streamlit/secrets.toml.example
   evaluator/__init__.py
   evaluator/ingest.py
   evaluator/checks.py
   evaluator/llm.py
   evaluator/excel.py
   evaluator/rubric_io.py
   ```
2. Go to https://share.streamlit.io → **Create app** → pick the repo, branch `main`, main file `app.py`.
3. **Advanced settings → Python version 3.12**.
4. **Secrets** (App settings → Secrets):
   ```toml
   APP_PASSWORD = "a-strong-password"
   OPENAI_API_KEY = "your-openai-api-key"
   OPENAI_MODEL = "gpt-4.1"
   ```
   The app uses OpenAI when `OPENAI_API_KEY` is set. To use Claude instead, leave it out and set
   `ANTHROPIC_API_KEY` and `CLAUDE_MODEL`.
5. Deploy. Share the URL and password only with trainers.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then fill it in
streamlit run app.py
```

## Using it
1. Upload the assignment files and the submissions zip. Set the cap and floor in the sidebar, and add any extra instructions (for example "Ex3–5 are bonus").
2. Click **Run checks**. Review the checks table and the drafted rubric, and edit the rubric so it totals 100.
3. Click **Score learners and build Excel**, then download the scorecard.
4. Review the flagged learners before you publish any marks. The scores are an AI draft based on the evidence.

## Limits and safety
- **Learner code is untrusted.** It runs with a timeout in a temporary folder with a minimal environment, which limits what it can reach but is not a full sandbox. Keep the app private and password-protected, or untick "Run learners' Python files" to score from diffs only.
- Daily exercises that use only the standard library run fully. For full projects (FastAPI + React, heavy machine-learning dependencies) the app does not install each project's requirements. It scores from the code, documents and diffs instead, so run project test suites separately if you need pass counts.
- Submissions contain learner data. Do not make the repo or the app public.
- Each learner is one AI call. For about 20 learners that is roughly 21 calls in total, counting the rubric draft.
