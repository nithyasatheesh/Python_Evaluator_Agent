"""Unpack uploads safely and collect each learner's files."""
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

IGNORED_DIRS = {"__MACOSX", "node_modules", ".venv", "venv", "__pycache__", ".git",
                "dist", "build", ".pytest_cache", ".mypy_cache", ".next"}
TEXT_EXT = {".py", ".md", ".txt", ".json", ".csv", ".ipynb", ".js", ".jsx", ".ts",
            ".tsx", ".toml", ".yml", ".yaml", ".html", ".ini", ".cfg", ".sql", ".env"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
MAX_UNZIPPED_BYTES = 400 * 1024 * 1024
MAX_FILE_READ = 200_000


def safe_extract(zip_source, dest: Path, depth: int = 0, max_depth: int = 3):
    """Extract a zip (path or bytes) without zip-slip, then extract nested zips."""
    dest.mkdir(parents=True, exist_ok=True)
    data = zip_source if isinstance(zip_source, (bytes, bytearray)) else Path(zip_source).read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        total = sum(i.file_size for i in zf.infolist())
        if total > MAX_UNZIPPED_BYTES:
            raise ValueError(f"Zip expands to {total/1e6:.0f} MB, above the limit.")
        root = dest.resolve()
        for info in zf.infolist():
            name = info.filename
            if name.startswith("__MACOSX") or "/__MACOSX/" in name:
                continue
            target = (dest / name).resolve()
            if not str(target).startswith(str(root)):
                continue  # zip-slip attempt
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                out.write(src.read())
    if depth < max_depth:
        for inner in list(dest.rglob("*.zip")):
            if any(p in IGNORED_DIRS for p in inner.parts):
                continue
            out_dir = inner.parent / f"x_{inner.stem}"
            if not out_dir.exists():
                try:
                    safe_extract(inner, out_dir, depth + 1, max_depth)
                except (zipfile.BadZipFile, ValueError):
                    pass


def pdf_text(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception as exc:  # noqa: BLE001
        return f"[could not read PDF: {exc}]"


def read_text(path: Path) -> str:
    try:
        return path.read_bytes()[:MAX_FILE_READ].decode("utf-8", errors="replace").replace("\r", "")
    except OSError:
        return ""


def walk_files(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and not any(part in IGNORED_DIRS for part in p.relative_to(root).parts) \
                and p.name != ".DS_Store" and not p.name.startswith("._"):
            yield p


def canonical_name(filename: str) -> str:
    """NA_Q1_Exercise_1_x_day22_25_Nov_name.py -> Exercise_1_x.py (best effort)."""
    name = re.sub(r"^(NA_Q\d+_)+", "", filename)
    return name


@dataclass
class Starter:
    files: dict = field(default_factory=dict)      # canonical name -> text
    docs_text: str = ""                              # problem statement / rubric text
    data_files: dict = field(default_factory=dict)  # name -> bytes (csv/json data)


def load_assignment(uploads, work: Path) -> Starter:
    """uploads: list of (filename, bytes). Accepts zips, PDFs, .py, .md, .txt."""
    st = Starter()
    docs = []
    for fname, data in uploads:
        low = fname.lower()
        if low.endswith(".zip"):
            dest = work / "assignment" / Path(fname).stem
            safe_extract(data, dest)
            for p in walk_files(dest):
                if p.suffix == ".py":
                    st.files[canonical_name(p.name)] = read_text(p)
                elif p.suffix.lower() == ".pdf":
                    docs.append(f"## {p.name}\n{pdf_text(p.read_bytes())}")
                elif p.suffix.lower() in {".md", ".txt"}:
                    docs.append(f"## {p.name}\n{read_text(p)}")
                elif p.suffix.lower() in {".csv", ".json"}:
                    st.data_files[p.name] = p.read_bytes()
        elif low.endswith(".pdf"):
            docs.append(f"## {fname}\n{pdf_text(data)}")
        elif low.endswith(".py"):
            st.files[canonical_name(fname)] = data.decode("utf-8", errors="replace").replace("\r", "")
        else:
            docs.append(f"## {fname}\n{data.decode('utf-8', errors='replace')}")
    # Docstrings of starter files usually hold the exercise brief.
    for name, text in st.files.items():
        m = re.match(r'\s*"""(.*?)"""', text, re.S)
        if m:
            docs.append(f"## {name} (brief from docstring)\n{m.group(1)}")
    st.docs_text = "\n\n".join(docs)
    return st


@dataclass
class Learner:
    name: str
    root: Path
    files: list = field(default_factory=list)  # Paths


def load_submissions(data: bytes, work: Path):
    dest = work / "submissions"
    safe_extract(data, dest)
    base = dest
    # Unwrap single wrapper folders (e.g. a UUID folder).
    while True:
        kids = [k for k in base.iterdir() if k.is_dir() and k.name not in IGNORED_DIRS]
        files = [k for k in base.iterdir() if k.is_file()]
        if len(kids) == 1 and not files:
            base = kids[0]
        else:
            break
    learners = []
    for d in sorted(k for k in base.iterdir() if k.is_dir() and k.name not in IGNORED_DIRS):
        name = re.sub(r"_NA$", "", d.name).replace("_", " ")
        files = [p for p in walk_files(d) if p.suffix.lower() != ".zip"]
        learners.append(Learner(name=name, root=d, files=files))
    return learners
