"""Excel report writer (openpyxl)."""
from __future__ import annotations

import io
import statistics
from datetime import datetime

from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .engine import EvalResult, EvalSettings
from .rubric import Criterion

HEAD_FILL = PatternFill("solid", fgColor="1F3864")
HEAD_FONT = Font(bold=True, color="FFFFFF", name="Calibri", size=11)
SUB_FILL = PatternFill("solid", fgColor="D9E1F2")
FLAG_FILL = PatternFill("solid", fgColor="FCE4D6")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="top", wrap_text=True)


def _bullets(items) -> str:
    return "\n".join(f"• {x}" for x in items if str(x).strip())


def _header(ws, headers, widths):
    ws.append(headers)
    for i, h in enumerate(headers, 1):
        c = ws.cell(row=1, column=i)
        c.fill, c.font, c.alignment, c.border = HEAD_FILL, HEAD_FONT, CENTER, BORDER
        ws.column_dimensions[get_column_letter(i)].width = widths[i - 1] if i - 1 < len(widths) else 18
    ws.freeze_panes = "C2" if len(headers) > 3 else "A2"
    ws.row_dimensions[1].height = 42


def _style_rows(ws, start=2, numeric_cols=()):
    for row in ws.iter_rows(min_row=start, max_row=ws.max_row):
        for c in row:
            c.border = BORDER
            c.alignment = CENTER if c.column in numeric_cols else WRAP


def build_report(results: list[EvalResult], criteria: list[Criterion], settings: EvalSettings,
                 model_name: str, assessment_name: str = "Assessment") -> bytes:
    wb = Workbook()
    total_max = sum(c.max_marks for c in criteria)

    # ---------------------------------------------------------------- Summary
    ws = wb.active
    ws.title = "Summary"
    crit_heads = [f"{c.name}\n(/{c.max_marks:g})" for c in criteria]
    headers = (["S.No", "Participant"] + crit_heads +
               [f"Total\n(/{total_max:g})", "Final Score\n(/100)", "Grade", "Relevant?",
                "Areas of Strength", "Areas of Improvement", "Small Mistakes & Fixes",
                "Overall Feedback", "Review Flags", "Status"])
    widths = [6, 24] + [14] * len(criteria) + [11, 12, 16, 11, 55, 60, 60, 55, 45, 10]
    _header(ws, headers, widths)
    for i, r in enumerate(results, 1):
        crit_scores = {c.name: c.final_score for c in r.criteria}
        mistakes = _bullets(f"[{m.get('file', '')} – {m.get('location', '')}] {m.get('issue', '')} → Fix: {m.get('fix', '')}"
                            for m in r.small_mistakes)
        row = ([i, r.participant] + [crit_scores.get(c.name, 0) for c in criteria] +
               [round(sum(crit_scores.values()), 1), r.final_score, r.grade,
                "Yes" if r.relevant else "NO", _bullets(r.strengths), _bullets(r.improvements),
                mistakes, r.overall_comment,
                _bullets(r.review_flags + [f"Integrity: {x}" for x in r.integrity_flags] +
                         ([r.error] if r.error else [])),
                r.status])
        ws.append(row)
    n_num = 2 + len(criteria) + 4
    _style_rows(ws, numeric_cols=set(range(1, n_num + 1)) - {2})
    final_col = get_column_letter(2 + len(criteria) + 2)
    if results:
        ws.conditional_formatting.add(
            f"{final_col}2:{final_col}{len(results) + 1}",
            ColorScaleRule(start_type="num", start_value=0, start_color="F8696B",
                           mid_type="num", mid_value=55, mid_color="FFEB84",
                           end_type="num", end_value=settings.score_cap, end_color="63BE7B"))
    flag_col = 2 + len(criteria) + 9
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        if row[flag_col - 1].value:
            row[flag_col - 1].fill = FLAG_FILL
        row[1].font = Font(bold=True)
    ws.auto_filter.ref = ws.dimensions

    # ---------------------------------------------------------------- Criterion detail
    wd = wb.create_sheet("Criterion Details")
    _header(wd, ["Participant", "Criterion", "Max Marks", "Raw Score (before cap)", "Final Score",
                 "Level", "Justification", "Evidence from submission", "Evidence verified"],
            [24, 28, 10, 13, 11, 12, 70, 70, 11])
    for r in results:
        for c in r.criteria:
            wd.append([r.participant, c.name, c.max_marks, c.raw_score, c.final_score, c.level,
                       c.justification, c.evidence, "Yes" if c.verified else "NO"])
    _style_rows(wd, numeric_cols={3, 4, 5, 6, 9})
    wd.auto_filter.ref = wd.dimensions

    # ---------------------------------------------------------------- Small mistakes
    wm = wb.create_sheet("Small Mistakes")
    _header(wm, ["Participant", "File", "Location", "Issue", "Suggested Fix"], [24, 30, 22, 60, 60])
    for r in results:
        for m in r.small_mistakes:
            wm.append([r.participant, m.get("file", ""), m.get("location", ""), m.get("issue", ""), m.get("fix", "")])
    _style_rows(wm)
    wm.auto_filter.ref = wm.dimensions

    # ---------------------------------------------------------------- Static checks
    wsc = wb.create_sheet("Automated Checks")
    _header(wsc, ["Participant", "Automated finding (deterministic)", "Files received"], [24, 90, 60])
    for r in results:
        files = "\n".join(r.files[:40]) + (f"\n… +{len(r.files) - 40} more" if len(r.files) > 40 else "")
        if r.static_findings:
            for j, f in enumerate(r.static_findings):
                wsc.append([r.participant, f, files if j == 0 else ""])
        else:
            wsc.append([r.participant, "(no issues detected)", files])
    _style_rows(wsc)

    # ---------------------------------------------------------------- Statistics
    st = wb.create_sheet("Statistics")
    scored = [r.final_score for r in results if r.status == "OK"]
    st.append(["Metric", "Value"])
    stats = [
        ("Assessment", assessment_name),
        ("Participants evaluated", len(results)),
        ("Successfully scored", len(scored)),
        ("Average final score", round(statistics.mean(scored), 1) if scored else 0),
        ("Median", round(statistics.median(scored), 1) if scored else 0),
        ("Highest", max(scored) if scored else 0),
        ("Lowest", min(scored) if scored else 0),
        ("Std deviation", round(statistics.pstdev(scored), 1) if len(scored) > 1 else 0),
        ("Flagged for manual review", sum(1 for r in results if r.review_flags or r.status != "OK")),
        ("Not relevant / empty", sum(1 for r in results if not r.relevant)),
    ]
    for s in stats:
        st.append(list(s))
    st.append([])
    st.append(["Grade band", "Count"])
    for band in ("Excellent", "Good", "Satisfactory", "Needs Improvement", "Unsatisfactory"):
        st.append([band, sum(1 for r in results if r.grade == band)])
    st.append([])
    st.append(["Criterion", "Average final score", "Max marks", "Average %"])
    for c in criteria:
        vals = [cr.final_score for r in results for cr in r.criteria if cr.name == c.name]
        avg = statistics.mean(vals) if vals else 0
        st.append([c.name, round(avg, 2), c.max_marks, round(avg / c.max_marks * 100, 1) if c.max_marks else 0])
    for row in st.iter_rows():
        for c in row:
            c.border = BORDER
            if c.value in ("Metric", "Grade band", "Criterion") or (c.row == 1):
                pass
    for r_idx in [1] + [i for i in range(1, st.max_row + 1) if st.cell(i, 1).value in ("Grade band", "Criterion")]:
        for c in st[r_idx]:
            c.fill, c.font = HEAD_FILL, HEAD_FONT
    st.column_dimensions["A"].width, st.column_dimensions["B"].width = 32, 22
    st.column_dimensions["C"].width = st.column_dimensions["D"].width = 14

    # ---------------------------------------------------------------- Settings / rubric
    se = wb.create_sheet("Rubric & Settings")
    se.append(["Rubric criterion", "Max marks", "Description"])
    for c in criteria:
        se.append([c.name, c.max_marks, c.description])
    se.append(["TOTAL", total_max, ""])
    se.append([])
    for k, v in [("Generated", datetime.now().strftime("%Y-%m-%d %H:%M")), ("Model", model_name),
                 ("Score cap (/100)", settings.score_cap),
                 ("Cap mode", "Compress top band (keeps ranking)" if settings.cap_mode == "compress" else "Hard cap"),
                 ("Compression starts at", settings.compress_knee if settings.cap_mode == "compress" else "-"),
                 ("Irrelevant submission cap (%)", settings.irrelevant_cap_pct),
                 ("Unverified-evidence criterion cap (%)", settings.unverified_cap_pct),
                 ("Runs per submission (averaged)", settings.runs),
                 ("Track", settings.track)]:
        se.append([k, v])
    for c in se[1]:
        c.fill, c.font = HEAD_FILL, HEAD_FONT
    se.column_dimensions["A"].width, se.column_dimensions["B"].width, se.column_dimensions["C"].width = 38, 30, 90
    for row in se.iter_rows(min_row=2):
        for c in row:
            c.alignment = WRAP

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
