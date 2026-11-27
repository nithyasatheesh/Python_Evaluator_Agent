"""Build the evaluation workbook (formulas, editable cap/floor)."""
import io

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

F = "Arial"
THIN = Side(style="thin", color="BFBFBF")
B = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HDR = PatternFill("solid", start_color="1F3864")
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="top", wrap_text=True)


def bullets(items):
    return "\n".join(f"• {s.strip().lstrip('•- ').strip()}" for s in items if s.strip())


def build_workbook(title, criteria, results, cap=85, floor=60, notes=()):
    wb = Workbook()
    ws = wb.active
    ws.title = "Scores"
    ws["A1"] = title
    ws["A1"].font = Font(name=F, bold=True, size=14)
    ws["A2"], ws["B2"], ws["C2"], ws["D2"] = "Score cap", cap, "Score floor", floor
    for c in ("A2", "C2"):
        ws[c].font = Font(name=F, bold=True, size=10)
    for c in ("B2", "D2"):
        ws[c].font = Font(name=F, bold=True, color="0000FF")
        ws[c].fill = PatternFill("solid", start_color="FFFF00")
    ws["E2"] = "← edit cap/floor here; Score recalculates."
    ws["E2"].font = Font(name=F, italic=True, size=9)

    n = len(criteria)
    headers = (["S.No", "Participant"] + [f"{c['name']} (/{c['max']})" for c in criteria]
               + ["Score", "Band", "Run result (re-run by evaluator)",
                  "Areas of strength", "Areas of improvement", "Critical flags"])
    hr = 4
    for i, h in enumerate(headers, 1):
        c = ws.cell(row=hr, column=i, value=h)
        c.font = Font(name=F, bold=True, color="FFFFFF", size=10)
        c.fill, c.alignment, c.border = HDR, CENTER, B

    sc = 3 + n                      # the single score column
    l1, l2 = get_column_letter(3), get_column_letter(sc - 1)
    fin_l = get_column_letter(sc)
    r = hr + 1
    ws.cell(row=r, column=2, value="Maximum")
    for j, c in enumerate(criteria):
        ws.cell(row=r, column=3 + j, value=int(c["max"]))
    ws.cell(row=r, column=sc, value="=$B$2")
    maxrow = r
    for col in range(1, len(headers) + 1):
        cc = ws.cell(row=r, column=col)
        cc.font = Font(name=F, bold=True, size=10)
        cc.fill = PatternFill("solid", start_color="D9E1F2")
        cc.border, cc.alignment = B, CENTER

    ordered = sorted(results, key=lambda x: -sum(x["scores"]))
    start = r + 1
    for k, res in enumerate(ordered):
        row = start + k
        ws.cell(row=row, column=1, value=k + 1)
        ws.cell(row=row, column=2, value=res["name"])
        for j, v in enumerate(res["scores"]):
            ws.cell(row=row, column=3 + j, value=v).font = Font(name=F, color="0000FF", size=10)
        # Scale the criteria marks linearly into floor..cap so differences are kept.
        ws.cell(row=row, column=sc,
                value=(f"=ROUND($D$2+SUM({l1}{row}:{l2}{row})/SUM({l1}${maxrow}:{l2}${maxrow})"
                       f"*($B$2-$D$2),0)"))
        ws.cell(row=row, column=sc + 1,
                value=(f'=IF({fin_l}{row}>=$B$2-3,"Excellent",IF({fin_l}{row}>=$B$2-7,"Good",'
                       f'IF({fin_l}{row}>=$B$2-15,"Satisfactory","Needs improvement")))'))
        ws.cell(row=row, column=sc + 2, value=res.get("run_summary", ""))
        ws.cell(row=row, column=sc + 3, value=bullets(res.get("strengths", [])))
        ws.cell(row=row, column=sc + 4, value=bullets(res.get("improvements", [])))
        ws.cell(row=row, column=sc + 5, value=res.get("flags", ""))
        for col in range(1, len(headers) + 1):
            cc = ws.cell(row=row, column=col)
            if not 3 <= col < sc:
                cc.font = Font(name=F, size=10, bold=col in (2, sc),
                               color="C00000" if col == sc + 5 else "000000")
            cc.border = B
            cc.alignment = WRAP if (col >= sc + 2 or col == 2) else CENTER
        ws.row_dimensions[row].height = 150
    end = start + max(0, len(ordered) - 1)

    sr = end + 2
    summary = [("Batch average", f"=AVERAGE({fin_l}{start}:{fin_l}{end})"),
               ("Highest / Lowest", f'=MAX({fin_l}{start}:{fin_l}{end})&" / "&MIN({fin_l}{start}:{fin_l}{end})'),
               ("Count at top score", f"=COUNTIF({fin_l}{start}:{fin_l}{end},$B$2)"),
               ("Count at lowest score", f"=COUNTIF({fin_l}{start}:{fin_l}{end},$D$2)")]
    for i, (lab, f) in enumerate(summary):
        ws.cell(row=sr + i, column=2, value=lab).font = Font(name=F, bold=True, size=10)
        c = ws.cell(row=sr + i, column=sc, value=f)
        c.font, c.alignment = Font(name=F, bold=True, size=10), CENTER
    ws.cell(row=sr, column=sc).number_format = "0.0"

    rng = f"{fin_l}{start}:{fin_l}{end}"
    ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThanOrEqual", formula=["$B$2-3"],
                                                  fill=PatternFill("solid", start_color="C6EFCE")))
    ws.conditional_formatting.add(rng, CellIsRule(operator="lessThan", formula=["$B$2-15"],
                                                  fill=PatternFill("solid", start_color="FFC7CE")))
    for i, w in enumerate([5, 22] + [11] * n + [9, 13, 24, 55, 65, 26], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.row_dimensions[hr].height = 60
    ws.freeze_panes = ws.cell(row=start, column=3)

    rb = wb.create_sheet("Rubric")
    rb.append(["Criterion", "Max", "What was checked"])
    for c in criteria:
        rb.append([c["name"], int(c["max"]), c.get("what_checked", "")])
    rb.append(["Total", f"=SUM(B2:B{len(criteria) + 1})", ""])
    for row in rb.iter_rows():
        for c in row:
            c.font = Font(name=F, size=10, bold=c.row in (1, len(criteria) + 2))
            c.alignment, c.border = WRAP, B
    for c in rb[1]:
        c.fill, c.font = HDR, Font(name=F, bold=True, color="FFFFFF")
    for col, w in zip("ABC", [36, 8, 110]):
        rb.column_dimensions[col].width = w

    nt = wb.create_sheet("Notes")
    base_notes = [
        "Method: every exercise file was re-run offline (no API key) and diffed against the starter; "
        "scores and feedback were drafted by the AI model from that evidence and should be reviewed by the trainer.",
        "Score = floor + (criteria marks / criteria maximum) x (cap - floor), rounded. Full marks = cap, zero = floor, and the gaps between learners are kept. Edit B2/D2 on the Scores tab to change cap or floor.",
        "Identical-code flags compare code with comments and whitespace removed – verify before acting.",
    ]
    for i, txt in enumerate([*base_notes, *notes], 1):
        c = nt.cell(row=i, column=1, value=txt)
        c.font, c.alignment = Font(name=F, size=10), WRAP
    nt.column_dimensions["A"].width = 140

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
