"""
Deterministic, evidence-based checks that run BEFORE the LLM.
They catch the small mistakes LLMs often miss and give the model hard facts
(syntax errors, notebook errors, Django misconfig, ML hygiene) to ground its scores.
"""
from __future__ import annotations

import ast
import json
import re

from .extractors import Submission


def _py_checks(path: str, src: str) -> list[str]:
    f: list[str] = []
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"{path}: SyntaxError line {e.lineno}: {e.msg} – file will not run."]

    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    if funcs:
        no_doc = [n.name for n in funcs if not ast.get_docstring(n)]
        if len(no_doc) / len(funcs) > 0.6 and len(funcs) >= 3:
            f.append(f"{path}: {len(no_doc)}/{len(funcs)} functions lack docstrings.")
        long_fn = [n.name for n in funcs if (getattr(n, 'end_lineno', n.lineno) - n.lineno) > 60]
        if long_fn:
            f.append(f"{path}: very long function(s) >60 lines: {', '.join(long_fn[:4])} – consider splitting.")
    bare = sum(1 for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and n.type is None)
    if bare:
        f.append(f"{path}: {bare} bare 'except:' clause(s) – catch specific exceptions.")
    broad_pass = sum(
        1 for n in ast.walk(tree)
        if isinstance(n, ast.ExceptHandler) and len(n.body) == 1 and isinstance(n.body[0], ast.Pass)
    )
    if broad_pass:
        f.append(f"{path}: {broad_pass} exception handler(s) silently 'pass' – errors are swallowed.")
    star = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)]
    if star:
        f.append(f"{path}: wildcard import(s) from {', '.join(filter(None, star))}.")
    # unused imports (simple heuristic)
    imported = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                imported[(a.asname or a.name).split(".")[0]] = n.lineno
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.name != "*":
                    imported[a.asname or a.name] = n.lineno
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    unused = [k for k in imported if k not in names and not path.endswith("__init__.py")]
    if len(unused) >= 2:
        f.append(f"{path}: possibly unused imports: {', '.join(unused[:6])}.")
    if re.search(r"(?i)\b(TODO|FIXME|XXX)\b", src):
        f.append(f"{path}: contains TODO/FIXME markers – unfinished work.")
    prints = len(re.findall(r"^\s*print\(", src, re.M))
    if prints > 15 and (classes or len(funcs) > 5):
        f.append(f"{path}: {prints} print() calls – consider logging.")
    if re.search(r"(?i)(api_key|secret_key|password|token)\s*=\s*['\"][^'\"]{8,}['\"]", src) or re.search(r"\bsk-[A-Za-z0-9]{16,}", src):
        f.append(f"{path}: hard-coded secret/API key detected – use environment variables.")
    f.extend(_ml_checks(path, src))
    f.extend(_genai_checks(path, src))
    return f


def _ml_checks(path: str, src: str) -> list[str]:
    f = []
    if "train_test_split" in src and not re.search(r"train_test_split\([^)]*random_state", src, re.S):
        f.append(f"{path}: train_test_split without random_state – results not reproducible.")
    fit_pos = [m.start() for m in re.finditer(r"\.(fit_transform|fit)\(", src)]
    split_pos = src.find("train_test_split(")
    if split_pos > 0 and fit_pos and min(fit_pos) < split_pos and re.search(r"(Scaler|Encoder|Imputer|PCA|Vectorizer)\(", src):
        f.append(f"{path}: preprocessing fitted before train/test split – possible data leakage.")
    if re.search(r"\.fit\(", src) and not re.search(r"(accuracy_score|f1_score|precision|recall|roc_auc|mean_squared_error|r2_score|classification_report|confusion_matrix|mean_absolute_error|\.score\()", src):
        f.append(f"{path}: model is trained but no evaluation metric found.")
    if re.search(r"(?i)accuracy", src) and re.search(r"(?i)imbalanc|value_counts", src) and not re.search(r"(?i)f1|recall|precision|roc_auc|stratify", src):
        f.append(f"{path}: only accuracy used although class balance was inspected – consider F1/recall/stratify.")
    return f


def _genai_checks(path: str, src: str) -> list[str]:
    f = []
    uses_llm = re.search(r"(openai|anthropic|ChatOpenAI|langchain|llama_index|genai|ollama|HuggingFace|transformers)", src)
    if not uses_llm:
        return f
    if re.search(r"(chat\.completions\.create|messages\.create|invoke\(|generate_content)", src) and not re.search(r"\btry\s*:", src):
        f.append(f"{path}: LLM API calls without try/except – no handling for timeouts/rate limits.")
    if re.search(r"(?i)temperature\s*=\s*(1(\.\d+)?|[2-9])", src):
        f.append(f"{path}: high temperature used – check if deterministic output was required.")
    if re.search(r"(?i)(vectorstore|faiss|chroma|pinecone|retriever)", src) and not re.search(r"(?i)(chunk_size|text_splitter|RecursiveCharacterTextSplitter|chunk)", src):
        f.append(f"{path}: retrieval used but no explicit chunking strategy found.")
    return f


def _notebook_checks(path: str, raw: bytes) -> list[str]:
    f = []
    try:
        nb = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return [f"{path}: notebook JSON is corrupt."]
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    counts = [c.get("execution_count") for c in code_cells if c.get("execution_count") is not None]
    if counts and counts != sorted(counts):
        f.append(f"{path}: cells executed out of order – notebook may not reproduce top-to-bottom.")
    if code_cells and not counts:
        f.append(f"{path}: no cell outputs – notebook not executed before submission.")
    empty = sum(1 for c in code_cells if not "".join(c.get("source", [])).strip())
    if empty >= 3:
        f.append(f"{path}: {empty} empty code cells.")
    md = [c for c in nb.get("cells", []) if c.get("cell_type") == "markdown"]
    if code_cells and len(md) == 0:
        f.append(f"{path}: no markdown explanation cells – analysis is undocumented.")
    src = "\n".join("".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", ""))
                    for c in code_cells)
    # magics/shell lines break ast – strip them
    clean = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))
    try:
        ast.parse(clean)
    except SyntaxError as e:
        f.append(f"{path}: syntax error inside notebook code (line {e.lineno}: {e.msg}).")
    f.extend(_ml_checks(path, src))
    f.extend(_genai_checks(path, src))
    return f


def _django_checks(sub: Submission) -> list[str]:
    paths = [x.path for x in sub.files]
    is_django = any(p.endswith(("settings.py", "manage.py")) for p in paths) or any(
        "django" in (x.text or "")[:3000] for x in sub.files if x.ext == ".py")
    if not is_django:
        return []
    f = []
    for x in sub.files:
        if x.path.endswith("settings.py") and x.raw:
            src = x.raw.decode("utf-8", errors="replace")
            if re.search(r"^\s*DEBUG\s*=\s*True", src, re.M):
                f.append(f"{x.path}: DEBUG = True – must be False in production.")
            if re.search(r"^\s*SECRET_KEY\s*=\s*['\"]", src, re.M):
                f.append(f"{x.path}: SECRET_KEY hard-coded – load from environment.")
            if re.search(r"ALLOWED_HOSTS\s*=\s*\[\s*['\"]\*['\"]\s*\]", src):
                f.append(f"{x.path}: ALLOWED_HOSTS = ['*'] – too permissive.")
        if x.path.endswith("views.py") and x.raw:
            src = x.raw.decode("utf-8", errors="replace")
            if "csrf_exempt" in src:
                f.append(f"{x.path}: @csrf_exempt used – CSRF protection disabled.")
            if re.search(r"\.objects\.get\(", src) and "get_object_or_404" not in src and "DoesNotExist" not in src:
                f.append(f"{x.path}: .objects.get() without get_object_or_404/DoesNotExist handling.")
            if re.search(r"(raw\(|cursor\.execute\().*(%s|\+|f['\"])", src):
                f.append(f"{x.path}: raw SQL with string building – SQL-injection risk.")
    if not any(p.endswith("requirements.txt") or p.endswith("pyproject.toml") or p.endswith("Pipfile") for p in paths):
        f.append("Django project has no requirements.txt / pyproject.toml.")
    if not any("test" in p.lower() for p in paths):
        f.append("Django project has no tests.")
    if not any(p.endswith(".html") for p in paths) and not any("serializers" in p for p in paths):
        f.append("No templates or DRF serializers found – check front-end/API layer completeness.")
    if any("db.sqlite3" in p for p in paths):
        f.append("db.sqlite3 committed with the submission – should be excluded.")
    return f


def run_static_checks(sub: Submission) -> list[str]:
    findings: list[str] = []
    for x in sub.files:
        if x.ext == ".py" and x.raw:
            findings.extend(_py_checks(x.path, x.raw.decode("utf-8", errors="replace")))
        elif x.ext == ".ipynb" and x.raw:
            findings.extend(_notebook_checks(x.path, x.raw))
    findings.extend(_django_checks(sub))
    if any(x.ext in (".py", ".ipynb") for x in sub.files) and not any(
            x.path.lower().endswith("readme.md") or x.ext == ".ipynb" for x in sub.files):
        findings.append("No README / documentation file for the code.")
    # de-dup keep order
    seen, out = set(), []
    for item in findings:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out[:40]
