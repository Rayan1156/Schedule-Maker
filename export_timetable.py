"""
export_timetable.py — Render a solution CSV in the same layout as the
official Bahria timetable workbook: one BSCS sheet, sections stacked,
one row per course, day cells as "8:30-10:25(B2)".

Usage: python export_timetable.py output/solution_seed1.csv [out.xlsx]
"""
import csv, sys
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from dataset import load_dataset

def main():
    sol_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "../files/Generated_Timetable.xlsx"
    ds = load_dataset("../files/Timetable_Dataset_Template.xlsx")
    sessions = {}
    with open(sol_path) as f:
        for row in csv.DictReader(f):
            sessions.setdefault((row["Course"], row["Section"]), []).append(row)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "BSCS"
    headers = ["Course Code", "Course Title", "Status", "Cr. Hrs", "Resource Person",
               "Mon", "Tue", "Wed", "Thu", "Fri", "Type"]
    HDR = PatternFill("solid", fgColor="1F4E79")
    SEC = PatternFill("solid", fgColor="2E75B6")
    ALT = PatternFill("solid", fgColor="DDEBF7")
    thin = Side(style="thin", color="BFBFBF")
    B = Border(left=thin, right=thin, top=thin, bottom=thin)
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.fill = HDR; cell.font = Font(bold=True, color="FFFFFF"); cell.border = B
    widths = [12, 46, 11, 8, 26, 20, 20, 20, 20, 20, 8]
    from openpyxl.utils import get_column_letter
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w

    # course offerings in dataset order, grouped by section
    import openpyxl as oxl
    src = oxl.load_workbook("../files/Timetable_Dataset_Template.xlsx", data_only=True)
    cs = src["Courses"]
    offerings = []
    for r in range(4, cs.max_row + 1):
        code = cs.cell(row=r, column=2).value
        if code:
            offerings.append({"code": code, "title": cs.cell(row=r, column=3).value,
                              "section": cs.cell(row=r, column=4).value,
                              "cr": cs.cell(row=r, column=5).value,
                              "type": cs.cell(row=r, column=6).value,
                              "teacher": cs.cell(row=r, column=7).value})
    section_order = list(ds.sections)
    row = 2
    for sec in section_order:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=len(headers))
        cell = ws.cell(row=row, column=1, value=sec)
        cell.fill = SEC; cell.font = Font(bold=True, color="FFFFFF", size=12)
        row += 1
        for off in [o for o in offerings if o["section"] == sec]:
            cells = {d: [] for d in ["Mon", "Tue", "Wed", "Thu", "Fri"]}
            for s in sessions.get((off["code"], sec), []):
                cells[s["Day"]].append(f'{s["Start"]}-{s["End"]}({s["Room"]})')
            vals = [off["code"], off["title"], "Scheduled", off["cr"], off["teacher"]] + \
                   [" & ".join(cells[d]) for d in ["Mon", "Tue", "Wed", "Thu", "Fri"]] + \
                   ["Course" if off["type"] == "Theory" else "Lab"]
            for c, v in enumerate(vals, start=1):
                cell = ws.cell(row=row, column=c, value=v)
                cell.border = B
                cell.alignment = Alignment(wrap_text=True, vertical="center")
                if row % 2 == 0: cell.fill = ALT
            row += 1
    ws.freeze_panes = "A2"
    wb.save(out_path)
    print("written:", out_path, "| sections:", len(section_order), "| course rows:", len(offerings))

if __name__ == "__main__":
    main()
