"""Rubric loading: Excel/CSV tables are parsed directly; free text / PDF / DOCX is
structured by the LLM, then shown in an editable table for the trainer to confirm."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, asdict

import pandas as pd

NAME_COLS = ("criterion", "criteria", "parameter", "component", "area", "item", "aspect", "dimension", "name")
MAX_COLS = ("max", "marks", "points", "weight", "weightage", "score", "out of", "total")
DESC_COLS = ("description", "details", "expectation", "guideline", "what", "descriptor", "evaluation")


@dataclass
class Criterion:
    name: str
    max_marks: float
    description: str = ""

    def to_dict(self):
        return asdict(self)


def _find_col(cols, keys):
    for c in cols:
        lc = str(c).strip().lower()
        if any(k in lc for k in keys):
            return c
    return None


def parse_rubric_table(df: pd.DataFrame) -> list[Criterion]:
    df = df.dropna(how="all")
    df.columns = [str(c) for c in df.columns]
    name_c = _find_col(df.columns, NAME_COLS) or df.columns[0]
    max_c = _find_col([c for c in df.columns if c != name_c], MAX_COLS)
    if max_c is None:  # first numeric column
        for c in df.columns:
            if c != name_c and pd.to_numeric(df[c], errors="coerce").notna().sum() >= max(1, len(df) // 2):
                max_c = c
                break
    desc_cols = [c for c in df.columns if c not in (name_c, max_c)]
    out = []
    for _, r in df.iterrows():
        name = str(r[name_c]).strip()
        if not name or name.lower() in ("nan", "total", "grand total"):
            continue
        mx = pd.to_numeric(r[max_c], errors="coerce") if max_c else None
        if mx is None or pd.isna(mx) or mx <= 0:
            continue
        desc = " | ".join(f"{c}: {r[c]}" for c in desc_cols if pd.notna(r[c]) and str(r[c]).strip())
        out.append(Criterion(name=name, max_marks=float(mx), description=desc))
    return out


def load_rubric_file(name: str, data: bytes) -> tuple[list[Criterion] | None, str]:
    """Returns (criteria, raw_text). criteria is None if the file must be structured by the LLM."""
    low = name.lower()
    try:
        if low.endswith((".xlsx", ".xls", ".xlsm")):
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
            for df in sheets.values():
                crit = parse_rubric_table(df)
                if crit:
                    return crit, df.to_string()
            return None, "\n".join(d.to_string() for d in sheets.values())
        if low.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(data))
            crit = parse_rubric_table(df)
            return (crit or None), df.to_string()
    except Exception:  # noqa: BLE001
        pass
    from .extractors import read_reference
    return None, read_reference(name, data)


def criteria_to_df(criteria: list[Criterion]) -> pd.DataFrame:
    return pd.DataFrame([c.to_dict() for c in criteria], columns=["name", "max_marks", "description"])


def df_to_criteria(df: pd.DataFrame) -> list[Criterion]:
    out = []
    for _, r in df.iterrows():
        name = str(r.get("name", "")).strip()
        mx = pd.to_numeric(r.get("max_marks"), errors="coerce")
        if name and name != "nan" and pd.notna(mx) and mx > 0:
            out.append(Criterion(name=name, max_marks=float(mx), description=str(r.get("description") or "")))
    return out


def safe_sheet_label(name: str, n: int = 28) -> str:
    return re.sub(r"\s+", " ", name)[:n]
