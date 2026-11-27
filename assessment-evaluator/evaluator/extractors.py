"""
Universal submission extractor.

Turns any uploaded file (or a zip containing nested folders / nested zips) into
plain text the evaluator can read. Supported:
  .py .ipynb .pdf .html/.htm .xlsx/.xls/.xlsm .csv .json .docx .txt .md
  .sql .yaml/.yml .toml .cfg .ini .js .css .r  + Django templates
  .zip / .tar / .tar.gz / .tgz (recursively, with zip-slip + size protection)
Images and binaries are listed but not read.
"""
from __future__ import annotations

import io
import json
import os
import re
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath

# ---------------------------------------------------------------- settings
MAX_FILE_BYTES = 25 * 1024 * 1024        # skip single files bigger than 25 MB
MAX_ARCHIVE_TOTAL = 300 * 1024 * 1024    # stop expanding archives past 300 MB
MAX_ARCHIVE_DEPTH = 4                    # zip inside zip inside zip ...
MAX_ROWS_PREVIEW = 15                    # rows shown per sheet / csv
MAX_CELL_OUTPUT = 1500                   # chars of each notebook cell output

SKIP_DIRS = {
    "__pycache__", ".git", ".svn", ".idea", ".vscode", "node_modules", "venv",
    ".venv", "env", ".env", "site-packages", ".ipynb_checkpoints", "__MACOSX",
    "dist", "build", ".pytest_cache", ".mypy_cache", "staticfiles",
}
SKIP_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}

CODE_EXT = {".py", ".r", ".sql", ".js", ".ts", ".sh"}
TEXT_EXT = {".txt", ".md", ".rst", ".yaml", ".yml", ".toml", ".cfg", ".ini",
            ".css", ".env.example", ".gitignore", ".dockerfile", ".log"}
HTML_EXT = {".html", ".htm"}
SHEET_EXT = {".xlsx", ".xlsm", ".xls"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp"}
MODEL_EXT = {".pkl", ".pickle", ".joblib", ".h5", ".pt", ".pth", ".onnx", ".sav", ".keras"}
ARCHIVE_EXT = {".zip", ".tar", ".gz", ".tgz"}

# Priority: lower = read first when the character budget is tight
PRIORITY = {".py": 0, ".ipynb": 0, ".sql": 1, ".r": 1, ".html": 2, ".htm": 2,
            ".pdf": 3, ".docx": 3, ".md": 3, ".txt": 4, ".json": 4,
            ".xlsx": 5, ".xls": 5, ".xlsm": 5, ".csv": 5}


@dataclass
class ExtractedFile:
    path: str
    ext: str
    size: int
    text: str = ""
    kind: str = "text"          # code | notebook | document | data | binary | skipped
    note: str = ""              # warnings for the reviewer
    raw: bytes | None = field(default=None, repr=False)  # kept for static checks (.py/.ipynb)


@dataclass
class Submission:
    participant: str
    files: list[ExtractedFile] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def file_tree(self) -> str:
        return "\n".join(f"- {f.path} ({_human(f.size)}, {f.kind})" for f in self.files)

    def readable_files(self):
        return [f for f in self.files if f.text.strip()]

    def build_context(self, char_budget: int = 120_000) -> tuple[str, bool]:
        """Concatenate files, most important first, within a character budget."""
        files = sorted(
            self.readable_files(),
            key=lambda f: (PRIORITY.get(f.ext, 6), _is_boilerplate(f.path), len(f.text)),
        )
        parts, used, truncated = [], 0, False
        for f in files:
            header = f"\n\n===== FILE: {f.path} =====\n"
            remaining = char_budget - used - len(header)
            if remaining <= 500:
                truncated = True
                parts.append(f"\n\n===== FILE: {f.path} ===== [NOT SHOWN – size budget reached]")
                continue
            body = f.text
            if len(body) > remaining:
                body = body[:remaining] + "\n... [TRUNCATED]"
                truncated = True
            parts.append(header + body)
            used += len(header) + len(body)
        return "".join(parts), truncated


# ---------------------------------------------------------------- helpers
def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def _is_boilerplate(path: str) -> int:
    p = path.lower()
    return int(any(k in p for k in ("/migrations/", "manage.py", "wsgi.py", "asgi.py", "__init__.py")))


def _ext(name: str) -> str:
    low = name.lower()
    if low.endswith(".tar.gz"):
        return ".tgz"
    return os.path.splitext(low)[1]


def _decode(data: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _safe_member(name: str) -> str | None:
    """Reject absolute paths / path traversal (zip-slip)."""
    name = name.replace("\\", "/")
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts:
        return None
    return str(p)


def _skip_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    if any(part in SKIP_DIRS for part in parts[:-1]):
        return True
    name = parts[-1] if parts else path
    return name in SKIP_FILES or name.startswith("._")


_SECRET_RE = re.compile(
    r"""(?ix)
    (secret_key|api_key|apikey|password|passwd|token|access_key|private_key|openai_api_key|anthropic_api_key)
    (\s*[:=]\s*)
    (['"])([^'"\n]{6,})(['"])
    """
)
_KEYLIKE_RE = re.compile(r"\b(sk-[A-Za-z0-9_\-]{16,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{30,})\b")


def redact_secrets(text: str) -> str:
    text = _SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}<REDACTED>{m.group(5)}", text)
    return _KEYLIKE_RE.sub("<REDACTED_KEY>", text)


# ---------------------------------------------------------------- per-type readers
def read_notebook(data: bytes) -> tuple[str, str]:
    try:
        nb = json.loads(_decode(data))
    except Exception as e:  # noqa: BLE001
        return "", f"Notebook JSON could not be parsed: {e}"
    cells = nb.get("cells", [])
    out, n_code, n_exec, n_err = [], 0, 0, 0
    for i, c in enumerate(cells, 1):
        src = c.get("source", "")
        src = "".join(src) if isinstance(src, list) else str(src)
        ctype = c.get("cell_type", "code")
        if ctype == "markdown":
            out.append(f"\n[Cell {i} • markdown]\n{src.strip()}")
            continue
        if ctype != "code":
            continue
        n_code += 1
        ec = c.get("execution_count")
        if ec is not None:
            n_exec += 1
        out.append(f"\n[Cell {i} • code • exec_count={ec}]\n{src.rstrip()}")
        for o in c.get("outputs", []) or []:
            otype = o.get("output_type")
            if otype == "error":
                n_err += 1
                out.append(f"  >> ERROR OUTPUT: {o.get('ename')}: {str(o.get('evalue'))[:400]}")
            elif otype == "stream":
                t = o.get("text", "")
                t = "".join(t) if isinstance(t, list) else str(t)
                out.append("  >> OUTPUT:\n" + t[:MAX_CELL_OUTPUT])
            elif otype in ("execute_result", "display_data"):
                d = o.get("data", {})
                if "text/plain" in d:
                    t = d["text/plain"]
                    t = "".join(t) if isinstance(t, list) else str(t)
                    out.append("  >> RESULT:\n" + t[:MAX_CELL_OUTPUT])
                if any(k.startswith("image/") for k in d):
                    out.append("  >> [chart/image output present]")
    header = (f"[Notebook summary: {len(cells)} cells, {n_code} code cells, "
              f"{n_exec} executed, {n_err} with errors]\n")
    note = ""
    if n_code and n_exec == 0:
        note = "Notebook submitted without executed outputs."
    if n_err:
        note += f" {n_err} cell(s) contain error outputs."
    return header + "\n".join(out), note.strip()


def read_pdf(data: bytes) -> tuple[str, str]:
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for i, p in enumerate(reader.pages, 1):
            try:
                pages.append(f"[Page {i}]\n{p.extract_text() or ''}")
            except Exception:  # noqa: BLE001
                pages.append(f"[Page {i}] <unreadable>")
        text = "\n".join(pages)
        note = "" if text.strip().replace("[Page", "").strip() else "PDF has no extractable text (scanned image?)."
        if len(re.sub(r"\[Page \d+\]|\s", "", text)) < 40:
            note = "PDF has little/no extractable text (possibly scanned images)."
        return text, note
    except Exception as e:  # noqa: BLE001
        return "", f"PDF could not be read: {e}"


def read_html(data: bytes) -> tuple[str, str]:
    from bs4 import BeautifulSoup
    html = _decode(data)
    soup = BeautifulSoup(html, "lxml")
    # Jupyter HTML export: keep code blocks distinguishable
    for s in soup(["script", "style", "noscript"]):
        s.decompose()
    for pre in soup.find_all(["pre", "code"]):
        pre.insert_before("\n```\n")
        pre.insert_after("\n```\n")
    text = soup.get_text("\n")
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip(), ""


def read_docx(data: bytes) -> tuple[str, str]:
    try:
        import docx
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            for r in t.rows:
                parts.append(" | ".join(c.text.strip() for c in r.cells))
        return "\n".join(parts), ""
    except Exception as e:  # noqa: BLE001
        return "", f"DOCX could not be read: {e}"


def read_sheet(data: bytes, ext: str) -> tuple[str, str]:
    import pandas as pd
    try:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine=None if ext == ".xls" else "openpyxl")
    except Exception as e:  # noqa: BLE001
        return "", f"Spreadsheet could not be read: {e}"
    out = []
    for name, df in sheets.items():
        out.append(f"[Sheet '{name}' – {df.shape[0]} rows × {df.shape[1]} cols]")
        out.append("Columns: " + ", ".join(map(str, df.columns)))
        out.append(df.head(MAX_ROWS_PREVIEW).to_string(max_colwidth=40))
    # also report formulas (Excel-based assessments)
    if ext in (".xlsx", ".xlsm"):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(io.BytesIO(data), data_only=False, read_only=True)
            formulas = []
            for ws in wb.worksheets:
                for row in ws.iter_rows():
                    for c in row:
                        if isinstance(c.value, str) and c.value.startswith("="):
                            formulas.append(f"{ws.title}!{c.coordinate}: {c.value}")
                            if len(formulas) >= 60:
                                break
            if formulas:
                out.append("[Formulas found]\n" + "\n".join(formulas))
        except Exception:  # noqa: BLE001
            pass
    return "\n".join(out), ""


def read_csv(data: bytes) -> tuple[str, str]:
    import pandas as pd
    try:
        df = pd.read_csv(io.BytesIO(data), low_memory=False)
    except Exception:  # noqa: BLE001
        return _decode(data)[:5000], "CSV could not be parsed as a table; raw preview used."
    desc = [f"[CSV – {df.shape[0]} rows × {df.shape[1]} cols]",
            "Columns/dtypes: " + ", ".join(f"{c}:{t}" for c, t in df.dtypes.astype(str).items()),
            df.head(MAX_ROWS_PREVIEW).to_string(max_colwidth=40)]
    return "\n".join(desc), ""


def read_json(data: bytes) -> tuple[str, str]:
    txt = _decode(data)
    try:
        obj = json.loads(txt)
        pretty = json.dumps(obj, indent=2, ensure_ascii=False, default=str)
        return pretty[:20000] + ("\n... [JSON TRUNCATED]" if len(pretty) > 20000 else ""), ""
    except Exception:  # noqa: BLE001
        return txt[:20000], "JSON is not valid JSON."


# ---------------------------------------------------------------- dispatch
def extract_bytes(path: str, data: bytes) -> ExtractedFile:
    ext = _ext(path)
    ef = ExtractedFile(path=path, ext=ext, size=len(data))
    if len(data) > MAX_FILE_BYTES:
        ef.kind, ef.note = "skipped", f"File too large ({_human(len(data))}) – not read."
        return ef
    if path.lower().endswith(("dockerfile", "procfile", "requirements.txt", "makefile")):
        ef.text, ef.kind = _decode(data), "text"
        return ef
    if ext == ".py" or ext in CODE_EXT:
        ef.text, ef.kind, ef.raw = redact_secrets(_decode(data)), "code", data
    elif ext == ".ipynb":
        ef.text, ef.note = read_notebook(data)
        ef.text, ef.kind, ef.raw = redact_secrets(ef.text), "notebook", data
    elif ext == ".pdf":
        ef.text, ef.note = read_pdf(data)
        ef.kind = "document"
    elif ext in HTML_EXT:
        # Django templates are HTML with {% %} – keep raw so template logic is visible
        raw = _decode(data)
        if "{%" in raw or "{{" in raw:
            ef.text, ef.kind = raw, "code"
        else:
            ef.text, ef.note = read_html(data)
            ef.kind = "document"
    elif ext == ".docx":
        ef.text, ef.note = read_docx(data)
        ef.kind = "document"
    elif ext in SHEET_EXT:
        ef.text, ef.note = read_sheet(data, ext)
        ef.kind = "data"
    elif ext == ".csv":
        ef.text, ef.note = read_csv(data)
        ef.kind = "data"
    elif ext == ".json":
        ef.text, ef.note = read_json(data)
        ef.kind = "data"
    elif ext in TEXT_EXT or ext == "":
        txt = _decode(data)
        if "\x00" in txt[:2000]:
            ef.kind, ef.note = "binary", "Binary file – not read."
        else:
            ef.text, ef.kind = redact_secrets(txt), "text"
    elif ext in IMAGE_EXT:
        ef.kind, ef.note = "binary", "Image file (listed, content not read)."
    elif ext in MODEL_EXT:
        ef.kind, ef.note = "binary", "Saved model artefact (listed, not loaded)."
    elif ext in (".sqlite3", ".db"):
        ef.kind, ef.note = "binary", "Database file (listed)."
    else:
        txt = _decode(data)
        if "\x00" in txt[:2000]:
            ef.kind, ef.note = "binary", "Unsupported binary file."
        else:
            ef.text, ef.kind = txt, "text"
    return ef


def _iter_archive(name: str, data: bytes, depth: int, budget: list[int]):
    """Yield (relative_path, bytes) for every file inside an archive, recursively."""
    if depth > MAX_ARCHIVE_DEPTH:
        return
    ext = _ext(name)
    members: list[tuple[str, bytes]] = []
    try:
        if ext == ".zip":
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    safe = _safe_member(info.filename)
                    if not safe or _skip_path(safe):
                        continue
                    if info.file_size > MAX_FILE_BYTES * 4:
                        continue
                    budget[0] += info.file_size
                    if budget[0] > MAX_ARCHIVE_TOTAL:
                        return
                    members.append((safe, zf.read(info)))
        else:
            mode = "r:gz" if ext in (".tgz", ".gz") else "r:*"
            with tarfile.open(fileobj=io.BytesIO(data), mode=mode) as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    safe = _safe_member(m.name)
                    if not safe or _skip_path(safe):
                        continue
                    budget[0] += m.size
                    if budget[0] > MAX_ARCHIVE_TOTAL:
                        return
                    f = tf.extractfile(m)
                    if f:
                        members.append((safe, f.read()))
    except Exception:  # noqa: BLE001
        return
    for path, blob in members:
        if _ext(path) in ARCHIVE_EXT:
            inner_prefix = path.rsplit(".", 1)[0] if not path.lower().endswith(".tar.gz") else path[:-7]
            for sub_path, sub_blob in _iter_archive(path, blob, depth + 1, budget):
                yield f"{inner_prefix}/{sub_path}", sub_blob
        else:
            yield path, blob


def extract_upload(name: str, data: bytes) -> list[ExtractedFile]:
    """Extract one uploaded file (archive or not) into a flat list of ExtractedFile."""
    if _ext(name) in ARCHIVE_EXT:
        files = [extract_bytes(p, b) for p, b in _iter_archive(name, data, 0, [0])]
        return _strip_common_root(files)
    return [extract_bytes(name, data)]


def _strip_common_root(files: list[ExtractedFile]) -> list[ExtractedFile]:
    """If everything sits inside one top folder (common for zips), drop it."""
    if not files:
        return files
    tops = {PurePosixPath(f.path).parts[0] for f in files if len(PurePosixPath(f.path).parts) > 1}
    if len(tops) == 1 and all(len(PurePosixPath(f.path).parts) > 1 for f in files):
        for f in files:
            f.path = str(PurePosixPath(*PurePosixPath(f.path).parts[1:]))
    return files


# ---------------------------------------------------------------- participant splitting
def _clean_name(name: str) -> str:
    base = PurePosixPath(name).name
    for suf in (".tar.gz", ".zip", ".tgz", ".tar", ".ipynb", ".py", ".pdf", ".html", ".htm",
                ".xlsx", ".xls", ".json", ".docx", ".csv", ".txt", ".md"):
        if base.lower().endswith(suf):
            base = base[: -len(suf)]
            break
    return base.strip() or name


def split_bulk_zip(name: str, data: bytes, unwrap: bool = True) -> list[Submission]:
    """
    A single 'bulk' archive where each top-level entry is one participant:
        bulk.zip/
          Alice/            (folder with any files / nested zips)
          Bob.zip           (nested zips are expanded into a folder 'Bob')
          Carol_solution.ipynb  (a loose file = one participant)
    If the whole archive is wrapped in one folder (e.g. 'submissions/'), it is unwrapped.
    """
    items = list(_iter_archive(name, data, 0, [0]))
    # unwrap single wrapping folders: bulk.zip/submissions/Alice/... -> Alice/...
    while unwrap and items:
        tops = {PurePosixPath(p).parts[0] for p, _ in items}
        all_nested = all(len(PurePosixPath(p).parts) > 1 for p, _ in items)
        if len(tops) == 1 and all_nested:
            second = {PurePosixPath(p).parts[1] for p, _ in items}
            if len(second) < 2:
                items = [("/".join(PurePosixPath(p).parts[1:]), b) for p, b in items]
                continue
            items = [("/".join(PurePosixPath(p).parts[1:]), b) for p, b in items]
        break

    groups: dict[str, list[tuple[str, bytes]]] = {}
    loose: list[tuple[str, bytes]] = []
    for path, blob in items:
        parts = PurePosixPath(path).parts
        if len(parts) > 1:
            groups.setdefault(parts[0], []).append(("/".join(parts[1:]), blob))
        else:
            loose.append((path, blob))

    subs: list[Submission] = []
    for key, members in groups.items():
        s = Submission(participant=_clean_name(key))
        s.files = [extract_bytes(rel, blob) for rel, blob in members]
        subs.append(s)
    for path, blob in loose:
        s = Submission(participant=_clean_name(path))
        s.files = extract_upload(path, blob)
        subs.append(s)
    for s in subs:
        _finalise(s)
    return sorted(subs, key=lambda s: s.participant.lower())


def submission_from_uploads(participant: str, uploads: list[tuple[str, bytes]]) -> Submission:
    s = Submission(participant=participant)
    for name, data in uploads:
        s.files.extend(extract_upload(name, data))
    _finalise(s)
    return s


def _finalise(s: Submission) -> None:
    if not s.files:
        s.warnings.append("No files found in submission.")
    elif not s.readable_files():
        s.warnings.append("No readable content (only binaries/images or unreadable files).")
    for f in s.files:
        if f.note:
            s.warnings.append(f"{f.path}: {f.note}")


def read_reference(name: str, data: bytes, limit: int = 40_000) -> str:
    """Read a problem statement / solution / dataset file into text."""
    files = extract_upload(name, data)
    text = "\n\n".join(f"--- {f.path} ---\n{f.text}" for f in files if f.text.strip())
    return text[:limit] + ("\n...[TRUNCATED]" if len(text) > limit else "")
