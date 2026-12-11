"""ChartXtract letter-height measurement (OpenCV only, standalone).

For every text label in a chart image, the height is measured on ONE letter,
chosen by your six rules, instead of on the whole word.

Letter groups
    Sequence 1  A-Z except Q        (25 letters)
    Sequence 2  Q                   (1 letter)
    Sequence 3  acemnorsuvwxz       (13 letters, LEAST priority)
    Sequence 4  bdfhiklt            (8 letters)
    Sequence 5  gjpqy               (5 letters)

Rules (the first character of the word decides, mixes use the first
character that is not in sequence 3)
    Step 1  starts with A-Z except Q        -> first letter        (Sun, Fight)
    Step 2  starts with Q                   -> Q                   (Quit)
    Step 3  only sequence 3 letters         -> first letter        (sun)
    Step 4  starts with sequence 4          -> first letter        (ting -> t)
    Step 5  starts with sequence 5          -> first letter        (got  -> g)
    Step 6  mix, starts with sequence 3     -> first letter that is NOT in
            sequence 3                                             (eight -> i)

Not covered by your rules (defaults chosen here, change if you want):
    * digits are treated like capitals (tick labels such as "10", "2.5")
    * punctuation (. - % , ...) is skipped when choosing the letter

Pipeline
    1. Load the image (read only, colour kept).
    2. Detect text regions with OpenCV.
    3. Read the text of each region from <output>/<stem>_labels.csv
       (first run writes a template; fill the "text" column and run again).
    4. Split the word into letters (connected components, dots of i/j merged).
    5. Choose the letter by the rules and measure its ink height.
    6. Write JSON, Excel and an annotated image (<output>/reviewed).

Run:  python -m src.letter_height_measurements chart.png [--dpi 96]
                                                         [--output-dir DIR]
                                                         [--vertical-text ccw|cw]
                                                         [--detect-vertical]
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

BUILD_TAG = "letter-height build v1"

DEFAULT_DPI = 96.0
POINTS_PER_INCH = 72.0
REVIEWED_SUBDIR = "reviewed"

# detection (pixels at the image's own resolution)
DETECT_CLOSE_W = 9
DETECT_CLOSE_H = 3
DETECT_MIN_HEIGHT = 6
DETECT_MAX_HEIGHT_RATIO = 0.25
DETECT_MIN_AREA = 40

# label matching
LABEL_MATCH_PX = 5

# glyph analysis
CROP_PAD_RATIO = 0.5
VERTICAL_ASPECT_RATIO = 1.5
VERTICAL_DETECT_RATIO = 1.2      # --detect-vertical: a joined box this much taller than wide is vertical
MIN_GLYPH_HEIGHT_RATIO = 0.05
MAX_GLYPH_HEIGHT_RATIO = 1.5
MAX_GLYPH_WIDTH_RATIO = 2.0
DOT_MERGE_OVERLAP = 0.5          # x-overlap (share of narrower blob) that joins i/j dots

# your letter groups
SEQ1 = frozenset("ABCDEFGHIJKLMNOPRSTUVWXYZ")   # capitals except Q
SEQ2 = frozenset("Q")
SEQ3 = frozenset("acemnorsuvwxz")                # least priority
SEQ4 = frozenset("bdfhiklt")
SEQ5 = frozenset("gjpqy")

FONT = "Arial"
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
INPUT_FONT = Font(name=FONT, color="0000FF")
FORMULA_FONT = Font(name=FONT, color="000000")
TEXT_FONT = Font(name=FONT)
TITLE_FONT = Font(name=FONT, bold=True, size=14)

Box = tuple[int, int, int, int]  # x_min, y_min, x_max, y_max (max exclusive)


# ---------------------------------------------------------------------------
# Step 1: load
# ---------------------------------------------------------------------------

def _to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        return np.rint(image / 257.0).astype(np.uint8)
    image = image.astype(np.float32)
    if image.max() <= 1.0:
        image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def load_color(path: Path) -> np.ndarray:
    """8-bit BGR image; alpha is composited on white; no contrast stretch."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    image = _to_uint8(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[..., 3:4].astype(np.float32) / 255.0
        blended = image[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        return np.clip(blended, 0, 255).astype(np.uint8)
    if image.shape[2] == 2:
        alpha = image[..., 1].astype(np.float32) / 255.0
        blended = image[..., 0].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        return cv2.cvtColor(np.clip(blended, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return image


def load_gray(path: Path) -> np.ndarray:
    return cv2.cvtColor(load_color(path), cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# Step 2: detect text regions
# ---------------------------------------------------------------------------

def _contour_boxes(mask: np.ndarray, kernel_size: tuple[int, int], image_height: int) -> list[Box]:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h < DETECT_MIN_HEIGHT or h > DETECT_MAX_HEIGHT_RATIO * image_height:
            continue
        if w * h < DETECT_MIN_AREA:
            continue
        boxes.append((x, y, x + w, y + h))
    return boxes


def detect_text_regions(gray: np.ndarray,
                        detect_vertical: bool = False) -> list[tuple[Box, bool]]:
    """Candidate text boxes as (box, is_vertical). With detect_vertical, a second pass
    joins the letters of rotated text, which the horizontal pass cannot join."""
    image_height = gray.shape[0]
    edges = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))
    _, mask = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    flat = _contour_boxes(mask, (DETECT_CLOSE_W, DETECT_CLOSE_H), image_height)
    found: list[tuple[Box, bool]] = [(b, is_vertical(b)) for b in flat]

    if detect_vertical:
        tall = [b for b in _contour_boxes(mask, (DETECT_CLOSE_H, DETECT_CLOSE_W), image_height)
                if (b[3] - b[1]) > VERTICAL_DETECT_RATIO * (b[2] - b[0])]

        def inside(a: Box, b: Box) -> bool:
            return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]

        # a tall blob inside a wide word box is just one tall letter, not vertical text
        tall = [t for t in tall
                if not any(inside(t, b) for b, v in found if not v and b != t)]
        found = [(b, v) for b, v in found if not any(inside(b, t) for t in tall)]
        found += [(t, True) for t in tall]

    found.sort(key=lambda item: (item[0][1], item[0][0]))
    return found


def is_vertical(box: Box) -> bool:
    x0, y0, x1, y1 = box
    return (y1 - y0) > VERTICAL_ASPECT_RATIO * (x1 - x0)


# ---------------------------------------------------------------------------
# Step 4: split a word into letters (always done on an UPRIGHT crop)
# ---------------------------------------------------------------------------

@dataclass
class Analysis:
    ink: np.ndarray                         # upright ink mask of the padded crop
    inner: Box                              # detected box inside the upright crop
    glyphs: list[Box]                       # letters, left to right (upright crop)
    word: Box                               # union of the letters (upright crop)
    to_image: Callable[[Box], Box]          # upright-crop box -> original image box


def _ink_mask(work: np.ndarray, inner: Box) -> np.ndarray:
    """Ink mask (255 = ink). Otsu threshold inside the text box; polarity (dark or
    light text) is decided from the background level of the padding around the box."""
    lx0, ly0, lx1, ly1 = inner
    region = work[ly0:ly1, lx0:lx1]
    if region.size == 0 or int(region.min()) == int(region.max()):
        return np.zeros(work.shape, dtype=np.uint8)
    threshold, _ = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    outside = np.ones(work.shape, dtype=bool)
    outside[ly0:ly1, lx0:lx1] = False
    if outside.any():
        background_is_light = float(np.median(work[outside])) > threshold
    else:  # no padding available (box fills the crop): fall back to the minority side
        background_is_light = float(np.mean(region <= threshold)) < 0.5
    mask = work <= threshold if background_is_light else work > threshold
    return np.where(mask, 255, 0).astype(np.uint8)


def _merge_dots(boxes: list[Box]) -> list[Box]:
    """Join blobs that sit above/below each other (the dot of i, j, ; : ! ?)."""
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                overlap = min(a[2], b[2]) - max(a[0], b[0])
                narrow = min(a[2] - a[0], b[2] - b[0])
                if narrow > 0 and overlap > DOT_MERGE_OVERLAP * narrow:
                    boxes[i] = (min(a[0], b[0]), min(a[1], b[1]),
                                max(a[2], b[2]), max(a[3], b[3]))
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return sorted(boxes, key=lambda b: b[0])


def analyze_region(gray: np.ndarray, detected: Box, vertical: bool,
                   vertical_text: str) -> Analysis | None:
    x0, y0, x1, y1 = detected
    full_h, full_w = gray.shape
    pad = max(1, round(CROP_PAD_RATIO * min(x1 - x0, y1 - y0)))
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(full_w, x1 + pad), min(full_h, y1 + pad)
    crop = gray[py0:py1, px0:px1]
    crop_h, crop_w = crop.shape
    bx0, by0, bx1, by1 = x0 - px0, y0 - py0, x1 - px0, y1 - py0

    if not vertical:
        work, inner = crop, (bx0, by0, bx1, by1)

        def to_crop(b: Box) -> Box:
            return b
    elif vertical_text == "ccw":
        # text reads bottom-to-top (normal y-axis labels): turn it clockwise
        work = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        inner = (crop_h - by1, bx0, crop_h - by0, bx1)

        def to_crop(b: Box) -> Box:
            ux0, uy0, ux1, uy1 = b
            return (uy0, crop_h - ux1, uy1, crop_h - ux0)
    else:
        # text reads top-to-bottom: turn it counter-clockwise
        work = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        inner = (by0, crop_w - bx1, by1, crop_w - bx0)

        def to_crop(b: Box) -> Box:
            ux0, uy0, ux1, uy1 = b
            return (crop_w - uy1, ux0, crop_w - uy0, ux1)

    def to_image(b: Box) -> Box:
        cx0, cy0, cx1, cy1 = to_crop(b)
        return (cx0 + px0, cy0 + py0, cx1 + px0, cy1 + py0)

    ink = _ink_mask(work, inner)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        ink, connectivity=8, ltype=cv2.CV_32S)
    lx0, ly0, lx1, ly1 = inner
    band = ly1 - ly0
    work_h, work_w = ink.shape

    blobs: list[Box] = []
    for label in range(1, count):
        cx, cy = centroids[label]
        if not (lx0 <= cx < lx1 and ly0 <= cy < ly1):
            continue
        x, y, w, h, area = (int(v) for v in stats[label])
        if x == 0 or y == 0 or x + w >= work_w or y + h >= work_h:
            continue                      # touches the crop edge: border / neighbour
        if area < 2:
            continue
        if h < MIN_GLYPH_HEIGHT_RATIO * band or h > MAX_GLYPH_HEIGHT_RATIO * band:
            continue
        if w > MAX_GLYPH_WIDTH_RATIO * band:
            continue
        blobs.append((x, y, x + w, y + h))
    if not blobs:
        return None

    glyphs = _merge_dots(blobs)
    word = (min(g[0] for g in glyphs), min(g[1] for g in glyphs),
            max(g[2] for g in glyphs), max(g[3] for g in glyphs))
    return Analysis(ink=ink, inner=inner, glyphs=glyphs, word=word, to_image=to_image)


# ---------------------------------------------------------------------------
# Step 3: labels
# ---------------------------------------------------------------------------

def write_label_template(regions: list[dict[str, Any]], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["object_id", "x", "y", "width", "height", "text"])
        for region in regions:
            writer.writerow([region["object_id"], region["x"], region["y"],
                             region["width"], region["height"], ""])


def read_labels(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def attach_labels(regions: list[dict[str, Any]], rows: list[dict[str, str]]) -> None:
    for region in regions:
        best_text, best_distance = "", None
        for row in rows:
            text = (row.get("text") or "").strip()
            if not text or not row.get("x") or not row.get("y"):
                continue
            distance = max(abs(int(row["x"]) - region["x"]),
                           abs(int(row["y"]) - region["y"]))
            if distance <= LABEL_MATCH_PX and (best_distance is None or distance < best_distance):
                best_text, best_distance = text, distance
        region["text"] = best_text


# ---------------------------------------------------------------------------
# Step 5: choose the letter by your rules and measure it
# ---------------------------------------------------------------------------

def select_letter(text: str) -> tuple[list[str], int, str] | None:
    """Return (characters without spaces, index of the chosen letter, rule name)."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return None
    candidates = [i for i, c in enumerate(chars) if c.isalnum()] or list(range(len(chars)))
    first = candidates[0]
    c0 = chars[first]

    if c0 in SEQ2:
        return chars, first, "step_2_starts_with_Q"
    if c0 in SEQ1:
        return chars, first, "step_1_starts_with_capital"
    if c0.isdigit():
        return chars, first, "digit_start_treated_as_capital"
    if c0 in SEQ4:
        return chars, first, "step_4_starts_with_sequence_4"
    if c0 in SEQ5:
        return chars, first, "step_5_starts_with_sequence_5"
    if c0 in SEQ3:
        for i in candidates:
            if chars[i] not in SEQ3:
                return chars, i, "step_6_mix_first_letter_outside_sequence_3"
        return chars, first, "step_3_only_sequence_3"
    return chars, first, "other_first_character"


def _slice_box(an: Analysis, index: int, count: int) -> Box | None:
    """Estimate one letter when the blob count does not match the letter count."""
    wl, _, wr, _ = an.word
    step = (wr - wl) / count
    a, b = int(round(wl + index * step)), int(round(wl + (index + 1) * step))
    _, ly0, _, ly1 = an.inner
    window = an.ink[ly0:ly1, a:max(b, a + 1)]
    rows, cols = np.nonzero(window)
    if rows.size == 0:
        return None
    return (a + int(cols.min()), ly0 + int(rows.min()),
            a + int(cols.max()) + 1, ly0 + int(rows.max()) + 1)


def measure_letter(an: Analysis, text: str) -> dict[str, Any]:
    picked = select_letter(text)
    if picked is None:
        return {"selected_character": None, "selected_index": None,
                "selection_rule": "no_text", "method": "none", "letter_box": None}
    chars, index, rule = picked
    count, glyph_count = len(chars), len(an.glyphs)

    if glyph_count == count:
        box, method = an.glyphs[index], "component"
    elif index == 0:
        box, method = an.glyphs[0], "first_component_count_mismatch"
    elif index == count - 1:
        box, method = an.glyphs[-1], "last_component_count_mismatch"
    else:
        box, method = _slice_box(an, index, count), "slice_estimate_count_mismatch"
        if box is None:
            box, method = an.word, "word_box_fallback"
    return {"selected_character": chars[index], "selected_index": index,
            "selection_rule": rule, "method": method, "letter_box": box}


def _pt(pixels: int, dpi: float) -> float:
    return round(pixels * POINTS_PER_INCH / dpi, 4)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(image_path: Path, dpi: float, label_rows: list[dict[str, str]],
                 vertical_text: str, detect_vertical: bool = False) -> dict[str, Any]:
    gray = load_gray(image_path)
    image_height, image_width = gray.shape

    regions: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for detected, vertical in detect_text_regions(gray, detect_vertical):
        an = analyze_region(gray, detected, vertical, vertical_text)
        if an is None:
            skipped.append({"reason": "no_letters_found", "detected_box": detected})
            continue
        wx0, wy0, wx1, wy1 = an.to_image(an.word)
        regions.append({
            "object_id": len(regions) + 1,
            "orientation": "vertical" if vertical else "horizontal",
            "x": wx0, "y": wy0, "width": wx1 - wx0, "height": wy1 - wy0,
            "word_height_px": an.word[3] - an.word[1],      # upright word height
            "glyph_count": len(an.glyphs),
            "detected_box": detected,
            "_analysis": an,
        })

    attach_labels(regions, label_rows)

    for region in regions:
        an: Analysis = region["_analysis"]
        result = measure_letter(an, region["text"])
        box = result.pop("letter_box")
        if box is None:
            region.update(result)
            region.update({"letter_height_px": None, "letter_height_pt": None,
                           "letter_box": None})
            continue
        letter_height = box[3] - box[1]                      # upright height of the letter
        lx0, ly0, lx1, ly1 = an.to_image(box)
        region.update(result)
        region.update({
            "letter_height_px": letter_height,
            "letter_height_pt": _pt(letter_height, dpi),
            "letter_box": {"x_min": lx0, "y_min": ly0, "x_max": lx1, "y_max": ly1},
        })
        region["word_box"] = {"x_min": region["x"], "y_min": region["y"],
                              "x_max": region["x"] + region["width"],
                              "y_max": region["y"] + region["height"]}
    for region in regions:
        region.pop("_analysis")
        region["detected_box"] = dict(zip(("x_min", "y_min", "x_max", "y_max"),
                                          region["detected_box"]))
        region.setdefault("word_box", None)

    return {
        "source_image": image_path.name,
        "original_width": int(image_width),
        "original_height": int(image_height),
        "dpi": dpi,
        "points_per_inch": POINTS_PER_INCH,
        "vertical_text": vertical_text,
        "regions": regions,
        "skipped": skipped,
    }


# ---------------------------------------------------------------------------
# Step 6: Excel and annotated image
# ---------------------------------------------------------------------------

def _box_text(box: dict[str, int] | None) -> str:
    if not box:
        return ""
    return f"({box['x_min']}, {box['y_min']}) to ({box['x_max']}, {box['y_max']})"


def write_excel(result: dict[str, Any], destination: Path) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Letter heights"
    ws["A1"] = "Letter height measurements (pixels in original image)"
    ws["A1"].font = TITLE_FONT
    ws["A2"], ws["B2"] = "Source image", result["source_image"]
    ws["A3"], ws["B3"] = "DPI (used for point conversion)", result["dpi"]
    for cell in ("A2", "A3"):
        ws[cell].font = TEXT_FONT
    for cell in ("B2", "B3"):
        ws[cell].font = INPUT_FONT

    headers = ["ID", "Text", "Selected letter", "Rule", "Method",
               "Letter height (px)", "Letter height (pt)", "Word height (px)",
               "Orientation", "Word box", "Letter box"]
    header_row = 5
    for col, name in enumerate(headers, 1):
        cell = ws.cell(row=header_row, column=col, value=name)
        cell.font, cell.fill = HEADER_FONT, HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[header_row].height = 32

    for index, region in enumerate(result["regions"]):
        r = header_row + 1 + index
        values = [
            region["object_id"], region["text"], region.get("selected_character"),
            region.get("selection_rule"), region.get("method"),
            region.get("letter_height_px"),
            f"=F{r}*72/$B$3" if region.get("letter_height_px") is not None else None,
            region["word_height_px"], region["orientation"],
            _box_text(region.get("word_box")), _box_text(region.get("letter_box")),
        ]
        for col, value in enumerate(values, 1):
            cell = ws.cell(row=r, column=col, value=value)
            cell.font = FORMULA_FONT if col == 7 else INPUT_FONT
        ws.cell(row=r, column=7).number_format = "0.00"

    for index, width in enumerate([6, 22, 14, 38, 30, 14, 14, 14, 12, 26, 26], 1):
        ws.column_dimensions[get_column_letter(index)].width = width
    ws.freeze_panes = "C6"

    skip_ws = wb.create_sheet("Skipped")
    for col, name in enumerate(["Reason", "Detected box"], 1):
        cell = skip_ws.cell(row=1, column=col, value=name)
        cell.font, cell.fill = HEADER_FONT, HEADER_FILL
    for index, item in enumerate(result["skipped"], 2):
        d = item["detected_box"]
        skip_ws.cell(row=index, column=1, value=item["reason"]).font = INPUT_FONT
        skip_ws.cell(row=index, column=2,
                     value=f"({d[0]}, {d[1]}) to ({d[2]}, {d[3]})").font = INPUT_FONT
    skip_ws.column_dimensions["A"].width = 24
    skip_ws.column_dimensions["B"].width = 30

    destination.parent.mkdir(parents=True, exist_ok=True)
    wb.save(destination)
    return destination


def save_reviewed(image_path: Path, result: dict[str, Any], destination: Path) -> Path:
    """Green box = word, red box = the measured letter. Built from the colour original."""
    annotated = load_color(image_path)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for region in result["regions"]:
        w = region.get("word_box")
        if w:
            cv2.rectangle(annotated, (w["x_min"], w["y_min"]),
                          (w["x_max"] - 1, w["y_max"] - 1), (0, 200, 0), 1)
        b = region.get("letter_box")
        if not b:
            continue
        cv2.rectangle(annotated, (b["x_min"], b["y_min"]),
                      (b["x_max"] - 1, b["y_max"] - 1), (0, 0, 255), 1)
        label = f"{region['selected_character']} {region['letter_height_px']}px"
        (tw, th), base = cv2.getTextSize(label, font, 0.35, 1)
        ty = w["y_min"] - 3 if w["y_min"] - 3 - th >= 0 else w["y_max"] + th + 3
        cv2.rectangle(annotated, (w["x_min"], ty - th - 2),
                      (min(w["x_min"] + tw, annotated.shape[1] - 1), ty + base), (0, 0, 0), -1)
        cv2.putText(annotated, label, (w["x_min"], ty), font, 0.35,
                    (0, 255, 255), 1, cv2.LINE_AA)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), annotated):
        raise OSError(f"Could not save reviewed image: {destination}")
    return destination


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure the height of the rule-selected letter of each text label.")
    parser.add_argument("image", type=Path, help="Original chart or figure (never modified)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: an 'output' folder next to the image")
    parser.add_argument("--dpi", type=float, default=DEFAULT_DPI)
    parser.add_argument("--vertical-text", choices=("ccw", "cw"), default="ccw",
                        help="ccw = vertical text reads bottom-to-top (usual y-axis label); "
                             "cw = reads top-to-bottom")
    parser.add_argument("--detect-vertical", action="store_true",
                        help="also detect rotated (vertical) text such as y-axis titles")
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")

    print(f"ChartXtract {BUILD_TAG} ({Path(__file__).name})")
    out_dir = args.output_dir or (args.image.resolve().parent / "output")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    labels_file = out_dir / f"{stem}_labels.csv"
    json_path = out_dir / f"{stem}_letter_heights.json"
    excel_path = out_dir / f"{stem}_letter_heights.xlsx"
    reviewed_path = out_dir / REVIEWED_SUBDIR / f"{stem}_letters_reviewed.png"

    label_rows = read_labels(labels_file) if labels_file.exists() else []
    result = run_pipeline(args.image, args.dpi, label_rows, args.vertical_text,
                          args.detect_vertical)
    if not labels_file.exists():
        write_label_template(result["regions"], labels_file)

    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    write_excel(result, excel_path)
    save_reviewed(args.image, result, reviewed_path)

    labelled = sum(1 for r in result["regions"] if r["text"])
    measured = sum(1 for r in result["regions"] if r.get("letter_height_px") is not None)
    print(f"Regions: {len(result['regions'])}  With text: {labelled}  "
          f"Letter measured: {measured}  Skipped: {len(result['skipped'])}")
    print(f"Labels:   {labels_file}")
    print(f"JSON:     {json_path}")
    print(f"Excel:    {excel_path}")
    print(f"Reviewed: {reviewed_path}")
    if not label_rows:
        print("Fill the 'text' column in the labels CSV, then run the same command again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
