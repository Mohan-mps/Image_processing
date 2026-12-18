"""Run with Python 3.9+ and openpyxl. Example:
python tick_heights.py Tick_heights_180pt.xlsx

Reads the first nine columns of Tick Measurements. Writes a separate
two-sheet report. Open in Excel to evaluate the live formulas.
"""
import argparse
import json
from math import isfinite
from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import FormulaRule

WIDTHS = [120, 160, 180, 239, 301, 360, 420, 501]
SHEET = "Tick Measurements"


def positive(value):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise ValueError(f"Expected a positive number, got {value}")
    return number


def read_ticks(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        source = book[SHEET]
        records = source.iter_rows(max_col=9, values_only=True)
        header = next(records)
        if header[5:8] != ("Tick Height (pt)", "Original Image Width (px)",
                           "Original Image Height (px)"):
            raise ValueError("Expected tick height in F and pixel dimensions in G:H.")
        rows = [r for r in records if any(v is not None for v in r)]
    finally:
        book.close()
    if not rows or len({(r[0], r[6], r[7]) for r in rows}) != 1:
        raise ValueError("Provide one source image with consistent dimensions per workbook.")
    for col in (6, 7):
        positive(rows[0][col])
    for i, row in enumerate(rows, 2):
        if row[5] is not None and not isinstance(row[5], (int, float)):
            raise ValueError(f"Expected a numeric tick height or blank at F{i}.")
    return header, rows


def compare(rows, widths, dpi, ratio):
    width_px, height_px = rows[0][6:8]
    width_pt = width_px * 72 / dpi
    for width in widths:
        ticks = [None if r[5] is None else r[5] * (width / width_pt) for r in rows]
        count = sum(5 <= v <= 6 for v in ticks if v is not None)
        yield width, width * height_px / width_px, width * ratio, count, ticks


def fill(color):
    return PatternFill("solid", fgColor=color)


def chart_crop_areas(rows):
    source_image = rows[0][0]
    stem = Path(source_image).stem
    json_path = Path("output") / f"{stem}.json"
    if not json_path.exists():
        return {}
    data = json.loads(json_path.read_text(encoding="utf-8"))
    areas = {}
    for chart in data.get("charts", []):
        box = chart.get("crop_bounding_box")
        if isinstance(box, (list, tuple)) and len(box) >= 4:
            width = abs(box[2] - box[0])
            height = abs(box[3] - box[1])
            areas[chart["chart_id"]] = width * height
    return areas


def report(header, rows, widths, dpi, ratio):
    book = Workbook()
    data = book.active
    data.title = SHEET
    summary = book.create_sheet("Summary")
    end = len(rows) + 1
    chart_areas = chart_crop_areas(rows)
    summary.append(["Metric", "Value"])
    summary.append(["Source image", rows[0][0]])
    summary.append(["Measured ticks", f"=COUNT('{SHEET}'!F2:F{end})"])
    summary.append([])
    summary.append(["Target DPI", dpi, "Original height / width", "=B8/B7"])
    summary.append(["Points per inch", 72, "Fixed height / width", ratio])
    summary.append(["Original width (pt)", f"='{SHEET}'!G2*B6/B5"])
    summary.append(["Original height (pt)", f"='{SHEET}'!H2*B6/B5"])
    summary.append([])
    summary.append(["New width (pt)", "Height at original ratio (pt)",
                    "Height at fixed ratio (pt)", "Ticks from 5 to 6 pt"])
    columns = [get_column_letter(13 + j) for j in range(len(widths))]
    data.append([*header, "Image width (pt)", "Image height (pt)", "Chart Crop Area (px^2)",
                 *widths])
    for i, row in enumerate(rows, 2):
        chart_area = chart_areas.get(row[1], "")
        data.append([*row, f"=G{i}*Summary!$B$6/Summary!$B$5",
                     f"=H{i}*Summary!$B$6/Summary!$B$5",
                     chart_area,
                     *[f'=IF($F{i}="","",$F{i}*({c}$1/$J{i}))' for c in columns]])
        for cell in data[i][9:]:
            cell.number_format = "0.00" if cell.column <= 11 else "0.0000"
    for i, (width, col) in enumerate(zip(widths, columns), 11):
        area = f"'{SHEET}'!{col}2:{col}{end}"
        summary.append([width, f"=A{i}*$D$5", f"=A{i}*$D$6",
                        f'=COUNTIFS({area},">=5",{area},"<=6")'])
        data[f"{col}1"].number_format = '"Tick ht (pt) at "0.##" pt"' if width % 1 else '"Tick ht (pt) at "0" pt"'
        for cell in summary[i][1:3]:
            cell.number_format = "0.00"
        summary[f"A{i}"].fill = fill("FFF2CC")
    last = 10 + len(widths)
    summary.conditional_formatting.add(f"A11:D{last}", FormulaRule(
        formula=[f"AND($D11>0,$D11=MAX($D$11:$D${last}))"], fill=fill("CDEFE2")))
    for ref in ("B5", "D6"):
        summary[ref].fill = fill("FFF2CC")
    for ref in ("B7", "B8"):
        summary[ref].number_format = "0.00"
    summary["D5"].number_format = "0.000000"
    for sheet, line in [(data, 1), (summary, 1), (summary, 10)]:
        for cell in sheet[line]:
            cell.fill = fill("1F4E78")
            cell.font = Font(bold=True, color="FFFFFF")
    data.freeze_panes = "E2"
    for i, size in enumerate([32, 10, 10, 24, 20, 20, 32, 32, 10, 22, 22] +
                             [25] * len(widths), 1):
        data.column_dimensions[get_column_letter(i)].width = size
    for col in "ABCD":
        summary.column_dimensions[col].width = 32
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--widths", nargs="+", type=positive, default=WIDTHS)
    parser.add_argument("--dpi", type=positive, default=300)
    parser.add_argument("--ratio", type=positive, default=None,
                        help="Fixed height/width ratio; defaults to the original image ratio")
    parser.add_argument("--preview", action="store_true", help="Print results without writing a file")
    args = parser.parse_args()
    output = args.output or args.input.with_name(args.input.stem + "_scaled.xlsx")
    try:
        header, rows = read_ticks(args.input)
        widths = sorted(set(args.widths))
        if args.ratio is None:
            args.ratio = positive(rows[0][7]) / positive(rows[0][6])
        results = list(compare(rows, widths, args.dpi, args.ratio))
        print("Width (pt)   Original ratio (pt)   Fixed ratio (pt)   Ticks 5-6 pt")
        for width, original, fixed, count, _ in results:
            print(f"{width:10g} {original:21.2f} {fixed:18.2f} {count:14d}")
        best = max(r[3] for r in results)
        winners = ", ".join(f"{r[0]:g}" for r in results if r[3] == best)
        print(f"Best width(s) in pt: {winners}" if best else "No matching ticks.")
        if not args.preview:
            if output.suffix.lower() != ".xlsx":
                parser.error("Choose an .xlsx output file.")
            book = report(header, rows, widths, args.dpi, args.ratio)
            with output.open("xb") as handle:
                book.save(handle)
            print(f"Created {output}")
    except FileExistsError:
        parser.error("Output already exists. Choose another filename with -o.")
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
