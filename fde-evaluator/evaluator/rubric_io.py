"""Read an optional trainer rubric (CSV/Excel table, or PDF/Word/Markdown/text)."""
import io
import re
import zipfile

import pandas as pd

from .ingest import pdf_text

TEMPLATE_CSV = (
    "criterion,max,what_checked\n"
    "Ex1 TODO correctness,20,All TODOs implemented correctly incl. edge cases\n"
    "Ex1 runs offline with expected output,10,Prints the expected table and 'All checks passed'\n"
    "Ex2 correctness,30,route() and choose() correct incl. None and tie-break\n"
    "Ex2 runs offline with expected output,10,Expected threshold chosen; checks pass\n"
    "Code quality & integrity,15,Readable minimal edits; no dead code; original work\n"
    "Depth beyond the minimum,15,Edge cases; own measurements; analysis; extra exercises\n"
)

NAME_COLS = ("criterion", "criteria", "name", "parameter", "component", "area")
MAX_COLS = ("max", "marks", "max marks", "maximum", "points", "weight", "weightage", "score")
DESC_COLS = ("what_checked", "what checked", "description", "details", "descriptor", "guidance")


def scale_to_100(criteria):
    """Scale max values proportionally so they total exactly 100."""
    total = sum(c["max"] for c in criteria)
    if not criteria or total <= 0 or total == 100:
        return criteria
    for c in criteria:
        c["max"] = max(1, round(c["max"] * 100 / total))
    diff = 100 - sum(c["max"] for c in criteria)
    max(criteria, key=lambda c: c["max"])["max"] += diff
    return criteria


def _pick(cols, options):
    low = {str(c).strip().lower(): c for c in cols}
    for o in options:
        if o in low:
            return low[o]
    for o in options:  # partial match, e.g. "Max Marks (20)"
        for k, v in low.items():
            if o in k:
                return v
    return None


def _table_to_criteria(df: pd.DataFrame):
    df = df.dropna(how="all")
    name_c, max_c = _pick(df.columns, NAME_COLS), _pick(df.columns, MAX_COLS)
    if name_c is None or max_c is None:
        return None
    desc_c = _pick(df.columns, DESC_COLS)
    crit = []
    for _, row in df.iterrows():
        name = str(row[name_c]).strip()
        try:
            mx = float(str(row[max_c]).replace("%", "").strip())
        except ValueError:
            continue
        if not name or name.lower() in ("nan", "total") or mx <= 0:
            continue
        crit.append({"name": name, "max": int(round(mx)),
                     "what_checked": "" if desc_c is None or pd.isna(row[desc_c]) else str(row[desc_c])})
    return scale_to_100(crit) if crit else None


def _docx_text(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
        xml = re.sub(r"</w:p>", "\n", xml)
        xml = re.sub(r"</w:tc>", " | ", xml)
        return re.sub(r"<[^>]+>", "", xml)
    except (zipfile.BadZipFile, KeyError):
        return ""


def load_rubric(filename: str, data: bytes):
    """Return (criteria or None, text). Tables give criteria directly; documents give text
    that the AI turns into criteria while keeping the trainer's names and weights."""
    low = filename.lower()
    if low.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(data))
        return _table_to_criteria(df), df.to_csv(index=False)
    if low.endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        for df in sheets.values():
            crit = _table_to_criteria(df)
            if crit:
                return crit, df.to_csv(index=False)
        return None, "\n\n".join(df.to_csv(index=False) for df in sheets.values())
    if low.endswith(".pdf"):
        return None, pdf_text(data)
    if low.endswith(".docx"):
        return None, _docx_text(data)
    return None, data.decode("utf-8", errors="replace")
