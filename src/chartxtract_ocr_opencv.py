# """ChartXtract text pipeline: OpenCV for locating text, an OCR model for reading it.

# Per image:
#   Step 1  Load the original (read only, colour preserved).
#   Step 2  OpenCV detects candidate text regions (gradient, closing, contours).
#   Step 3  OpenCV refines each region to its ink pixels.
#   Step 4  OCR (PaddleOCR, recognition only) reads each region. No labels CSV.
#   Step 5  Symbols are ignored: punctuation, math/currency signs, Greek letters
#           (and optionally Roman-numeral words). OpenCV re-measures the box
#           around the remaining characters only.
#   Step 6  Measure X, Y, width, height in pixels and points.
#   Step 7  Write JSON, Excel and an annotated colour copy.

# Run:
#     python chartxtract_ocr_opencv.py <image_or_folder> [--output-dir DIR] [--dpi 96]
#                                      [--ignore-roman-words]

# Install:
#     pip install opencv-python numpy openpyxl paddleocr paddlepaddle
# """

# from __future__ import annotations

# import argparse
# import json
# import re
# from pathlib import Path
# from typing import Any

# import cv2
# import numpy as np
# from openpyxl import Workbook
# from openpyxl.styles import Alignment, Font, PatternFill
# from openpyxl.utils import get_column_letter

# BUILD_TAG = "ocr + opencv build v4"

# # ---------------------------------------------------------------------------
# # Configuration
# # ---------------------------------------------------------------------------

# OUTPUT_DIR = Path(r"C:\Users\Sahana.NS\Desktop\text_extraction\New folder (6)\New folder (2)\output")
# REVIEWED_SUBDIR = "reviewed"
# IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
# DEFAULT_DPI = 96.0
# POINTS_PER_INCH = 72.0

# # Detection (pixels at the image's own resolution)
# DETECT_CLOSE_W_MIN = 5           # smallest horizontal gap that is closed
# DETECT_CLOSE_W_RATIO = 0.3       # gap closed = this x typical text height (adapts to every image)
# DETECT_CLOSE_W_MAX = 15
# DETECT_CLOSE_H = 3               # joins strokes of one line
# DETECT_MIN_HEIGHT = 10           # removes tick-mark specks
# DETECT_MAX_HEIGHT_RATIO = 0.25   # taller regions are graphics, not text
# DETECT_MIN_AREA = 40

# # Refinement
# CROP_PAD_RATIO = 0.5
# VERTICAL_ASPECT_RATIO = 1.5
# MIN_GLYPH_HEIGHT_RATIO = 0.05
# MAX_GLYPH_HEIGHT_RATIO = 1.5
# MAX_GLYPH_WIDTH_RATIO = 2.0

# # OCR
# OCR_MIN_CONF = 0.5               # below this a region is flagged low_confidence
# OCR_MIN_HEIGHT = 48              # crops are enlarged to at least this height
# OCR_PAD = 3
# VERTICAL_READS_BOTTOM_TO_TOP = True   # rotated y-axis titles read upward

# # Symbol handling
# SYMBOL_MIN_HEIGHT_RATIO = 0.4    # fallback: marks shorter than this x tallest glyph are dropped
# GLYPH_MERGE_PAD = 2
# _ROMAN_WORD = re.compile(r"^[IVXLCDM]+$")

# # Height-character rules
# ASCENDERS = frozenset("bdfhklt")
# DESCENDERS = frozenset("gjpqy")

# # Excel styling
# FONT = "Arial"
# HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF")
# HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
# INPUT_FONT = Font(name=FONT, color="0000FF")
# FORMULA_FONT = Font(name=FONT, color="000000")
# TEXT_FONT = Font(name=FONT)
# TITLE_FONT = Font(name=FONT, bold=True, size=14)

# Box = tuple[int, int, int, int]  # x_min, y_min, x_max, y_max


# # ---------------------------------------------------------------------------
# # Step 1: load the original (read only)
# # ---------------------------------------------------------------------------

# def _to_uint8(image: np.ndarray) -> np.ndarray:
#     """Convert to 8-bit WITHOUT stretching contrast, so colours stay true."""
#     if image.dtype == np.uint8:
#         return image
#     if image.dtype == np.uint16:
#         return np.rint(image / 257.0).astype(np.uint8)
#     image = image.astype(np.float32)
#     if image.max() <= 1.0:
#         image = image * 255.0
#     return np.clip(image, 0, 255).astype(np.uint8)


# def load_color(path: Path) -> np.ndarray:
#     """8-bit, 3-channel BGR array. Alpha is composited onto white."""
#     image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
#     if image is None:
#         raise OSError(f"Could not read image: {path}")
#     image = _to_uint8(image)

#     if image.ndim == 2:
#         return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
#     channels = image.shape[2]
#     if channels == 4:
#         alpha = image[..., 3:4].astype(np.float32) / 255.0
#         blended = image[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
#         return np.clip(blended, 0, 255).astype(np.uint8)
#     if channels == 2:  # gray + alpha
#         alpha = image[..., 1].astype(np.float32) / 255.0
#         blended = image[..., 0].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
#         return cv2.cvtColor(np.clip(blended, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
#     return image


# # ---------------------------------------------------------------------------
# # Step 2: OpenCV text-region detection
# # ---------------------------------------------------------------------------

# def _contour_boxes(gray: np.ndarray, close_w: int) -> list[Box]:
#     edges = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))
#     _, mask = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
#     kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, DETECT_CLOSE_H))
#     joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
#     contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     boxes: list[Box] = []
#     for contour in contours:
#         x, y, w, h = cv2.boundingRect(contour)
#         if h < DETECT_MIN_HEIGHT or h > DETECT_MAX_HEIGHT_RATIO * gray.shape[0]:
#             continue
#         if w * h < DETECT_MIN_AREA:
#             continue
#         boxes.append((x, y, x + w, y + h))
#     return boxes


# def detect_text_regions(gray: np.ndarray) -> list[Box]:
#     """Candidate text boxes in reading order.

#     Pass 1 (narrow closing) estimates the typical text size; pass 2 closes gaps
#     proportional to it, so words merge but separate tick labels stay apart.
#     """
#     first = _contour_boxes(gray, DETECT_CLOSE_W_MIN)
#     if first:
#         typical = float(np.median([min(b[2] - b[0], b[3] - b[1]) for b in first]))
#         close_w = int(np.clip(round(DETECT_CLOSE_W_RATIO * typical * 2),
#                               DETECT_CLOSE_W_MIN, DETECT_CLOSE_W_MAX))
#     else:
#         close_w = DETECT_CLOSE_W_MIN
#     boxes = _contour_boxes(gray, close_w)
#     boxes.sort(key=lambda b: (b[1], b[0]))
#     return boxes


# def is_vertical(box: Box) -> bool:
#     x0, y0, x1, y1 = box
#     return (y1 - y0) > VERTICAL_ASPECT_RATIO * (x1 - x0)


# # ---------------------------------------------------------------------------
# # Step 3: OpenCV refinement to the ink pixels
# # ---------------------------------------------------------------------------

# def _ink_mask(work: np.ndarray, inner: Box) -> np.ndarray:
#     """Ink mask (255 = ink). Otsu threshold is computed inside the text box only."""
#     lx0, ly0, lx1, ly1 = inner
#     region = work[ly0:ly1, lx0:lx1]
#     if region.size == 0 or int(region.min()) == int(region.max()):
#         return np.zeros(work.shape, dtype=np.uint8)
#     threshold, _ = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
#     dark_share = float(np.mean(region <= threshold))
#     mask = work <= threshold if dark_share < 0.5 else work > threshold
#     return np.where(mask, 255, 0).astype(np.uint8)


# def _prepare_crop(gray: np.ndarray, box: Box, pad: int, vertical: bool):
#     """Padded crop, transposed when vertical. Returns (work, inner, (px0, py0))."""
#     x0, y0, x1, y1 = box
#     full_h, full_w = gray.shape
#     px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
#     px1, py1 = min(full_w, x1 + pad), min(full_h, y1 + pad)
#     crop = gray[py0:py1, px0:px1]
#     if vertical:
#         work = np.ascontiguousarray(crop.T)
#         inner = (y0 - py0, x0 - px0, y1 - py0, x1 - px0)
#     else:
#         work = crop
#         inner = (x0 - px0, y0 - py0, x1 - px0, y1 - py0)
#     return work, inner, (px0, py0)


# def _to_original(box: Box, origin: tuple[int, int], vertical: bool) -> Box:
#     """Map a box from the (possibly transposed) crop back to original pixels."""
#     bx0, by0, bx1, by1 = box
#     px0, py0 = origin
#     if vertical:
#         return (px0 + by0, py0 + bx0, px0 + by1, py0 + bx1)
#     return (px0 + bx0, py0 + by0, px0 + bx1, py0 + by1)


# def _word_box(ink: np.ndarray, inner: Box) -> Box | None:
#     """Union of plausible ink blobs whose centres lie inside the text box."""
#     count, _, stats, centroids = cv2.connectedComponentsWithStats(
#         ink, connectivity=8, ltype=cv2.CV_32S)
#     lx0, ly0, lx1, ly1 = inner
#     band = ly1 - ly0
#     height, width = ink.shape
#     left = top = right = bottom = None
#     for label in range(1, count):
#         cx, cy = centroids[label]
#         if not (lx0 <= cx < lx1 and ly0 <= cy < ly1):
#             continue
#         x, y, w, h, _ = (int(v) for v in stats[label])
#         if x == 0 or y == 0 or x + w >= width or y + h >= height:
#             continue  # touches the crop edge: a border or neighbouring line
#         if h < MIN_GLYPH_HEIGHT_RATIO * band or h > MAX_GLYPH_HEIGHT_RATIO * band:
#             continue
#         if w > MAX_GLYPH_WIDTH_RATIO * band:
#             continue
#         left = x if left is None else min(left, x)
#         top = y if top is None else min(top, y)
#         right = x + w if right is None else max(right, x + w)
#         bottom = y + h if bottom is None else max(bottom, y + h)
#     if left is None:
#         return None
#     return left, top, right, bottom


# def refine_box(gray: np.ndarray, detected: Box) -> tuple[Box, bool]:
#     """Shrink a detected box to its ink. Returns (box, refined?)."""
#     x0, y0, x1, y1 = detected
#     pad = max(1, round(CROP_PAD_RATIO * min(x1 - x0, y1 - y0)))
#     vertical = is_vertical(detected)
#     work, inner, origin = _prepare_crop(gray, detected, pad, vertical)
#     box = _word_box(_ink_mask(work, inner), inner)
#     if box is None:
#         return detected, False
#     return _to_original(box, origin, vertical), True


# # ---------------------------------------------------------------------------
# # Step 4: OCR (recognition only; OpenCV already found the box)
# # ---------------------------------------------------------------------------

# class TextReader:
#     """PaddleOCR text recognition. Supports PaddleOCR 3.x and 2.x."""

#     def __init__(self, lang: str = "en") -> None:
#         try:                                            # PaddleOCR 3.x
#             from paddleocr import TextRecognition
#             self._model = TextRecognition(model_name="PP-OCRv5_server_rec")
#             self._mode = "v3"
#         except ImportError:                             # PaddleOCR 2.x
#             from paddleocr import PaddleOCR
#             self._model = PaddleOCR(use_angle_cls=False, lang=lang, show_log=False)
#             self._mode = "v2"

#     def read(self, bgr: np.ndarray) -> tuple[str, float]:
#         """Return (text, confidence) for one upright text-line crop."""
#         if self._mode == "v3":
#             out = self._model.predict(input=bgr)
#             if not out:
#                 return "", 0.0
#             return str(out[0]["rec_text"]), float(out[0]["rec_score"])
#         result = self._model.ocr(bgr, det=False, cls=False)
#         if not result or not result[0]:
#             return "", 0.0
#         text, conf = result[0][0]
#         return str(text), float(conf)


# def crop_for_ocr(color: np.ndarray, box: Box, vertical: bool) -> np.ndarray:
#     """Colour crop, upright, enlarged and white-bordered for OCR."""
#     x0, y0, x1, y1 = box
#     h, w = color.shape[:2]
#     crop = color[max(0, y0 - OCR_PAD):min(h, y1 + OCR_PAD),
#                  max(0, x0 - OCR_PAD):min(w, x1 + OCR_PAD)]
#     if vertical:  # upward-reading text is turned clockwise to read left to right
#         code = cv2.ROTATE_90_CLOCKWISE if VERTICAL_READS_BOTTOM_TO_TOP \
#             else cv2.ROTATE_90_COUNTERCLOCKWISE
#         crop = cv2.rotate(crop, code)
#     if crop.shape[0] < OCR_MIN_HEIGHT:
#         scale = OCR_MIN_HEIGHT / crop.shape[0]
#         crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
#     return cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))


# # ---------------------------------------------------------------------------
# # Step 5: ignore symbols (OCR text says WHICH characters, OpenCV says WHERE)
# # ---------------------------------------------------------------------------

# def _is_greek(char: str) -> bool:
#     o = ord(char)
#     return (0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF
#             or o in (0x00B5, 0x2126))   # micro sign, ohm sign


# def is_symbol_char(char: str) -> bool:
#     """Punctuation, math/currency signs, Greek letters, Unicode Roman numerals."""
#     return (not char.isalnum()) or _is_greek(char) or 0x2160 <= ord(char) <= 0x2188


# def split_text(text: str, ignore_roman: bool = False) -> tuple[list[bool], str]:
#     """(one flag per non-space character, True = ignore) and the text without symbols."""
#     flags: list[bool] = []
#     kept_tokens: list[str] = []
#     for token in text.split():
#         whole = ignore_roman and bool(_ROMAN_WORD.match(token))
#         token_flags = [whole or is_symbol_char(c) for c in token]
#         flags.extend(token_flags)
#         kept = "".join(c for c, f in zip(token, token_flags) if not f)
#         if kept:
#             kept_tokens.append(kept)
#     return flags, " ".join(kept_tokens)


# def glyph_boxes(gray: np.ndarray, box: Box, vertical: bool) -> list[Box]:
#     """Glyph boxes in reading order. Components overlapping along the reading
#     direction are merged (dot of i, pieces of %)."""
#     work, inner, origin = _prepare_crop(gray, box, GLYPH_MERGE_PAD, vertical)
#     ink = _ink_mask(work, inner)
#     count, _, stats, centroids = cv2.connectedComponentsWithStats(
#         ink, connectivity=8, ltype=cv2.CV_32S)
#     lx0, ly0, lx1, ly1 = inner

#     comps: list[list[int]] = []
#     for label in range(1, count):
#         cx, cy = centroids[label]
#         if not (lx0 <= cx < lx1 and ly0 <= cy < ly1):
#             continue
#         x, y, w, h, _ = (int(v) for v in stats[label])
#         comps.append([x, y, x + w, y + h])
#     comps.sort(key=lambda c: c[0])

#     merged: list[list[int]] = []
#     for c in comps:
#         if merged and c[0] < merged[-1][2]:
#             m = merged[-1]
#             m[0], m[1] = min(m[0], c[0]), min(m[1], c[1])
#             m[2], m[3] = max(m[2], c[2]), max(m[3], c[3])
#         else:
#             merged.append(c)

#     out = [_to_original((b[0], b[1], b[2], b[3]), origin, vertical) for b in merged]
#     if vertical and VERTICAL_READS_BOTTOM_TO_TOP:
#         out.reverse()
#     return out


# def strip_symbols(gray: np.ndarray, box: Box, vertical: bool,
#                   flags: list[bool]) -> tuple[Box | None, str]:
#     """Box around the non-symbol glyphs only. Returns (box or None, method)."""
#     groups = glyph_boxes(gray, box, vertical)
#     if not groups:
#         return None, "no_glyphs"

#     if len(groups) == len(flags):                       # one glyph per character
#         keep = [g for g, f in zip(groups, flags) if not f]
#         method = "glyph_match"
#     else:                                               # fallback: trim the ends
#         lead = next((i for i, f in enumerate(flags) if not f), len(flags))
#         trail = next((i for i, f in enumerate(reversed(flags)) if not f), len(flags))
#         keep = groups[lead:len(groups) - trail] if len(groups) > lead + trail else groups
#         cross = (lambda g: g[2] - g[0]) if vertical else (lambda g: g[3] - g[1])
#         tallest = max(cross(g) for g in groups)
#         keep = [g for g in keep if cross(g) >= SYMBOL_MIN_HEIGHT_RATIO * tallest]
#         method = "edge_strip"

#     if not keep:
#         return None, method
#     return (min(g[0] for g in keep), min(g[1] for g in keep),
#             max(g[2] for g in keep), max(g[3] for g in keep)), method


# # ---------------------------------------------------------------------------
# # Step 6: measurement and the height-character rule
# # ---------------------------------------------------------------------------

# def _pt(pixels: int, dpi: float) -> float:
#     return round(pixels * POINTS_PER_INCH / dpi, 4)


# def _char_class(char: str) -> str:
#     if char.isupper() or char.isdigit():
#         return "capital"
#     if char in ASCENDERS:
#         return "ascender"
#     if char in DESCENDERS:
#         return "descender"
#     if char.islower():
#         return "x_height"
#     return "other"


# def select_height_character(text: str) -> tuple[str | None, str]:
#     """Character that represents the word, and the rule that picked it.

#     The reported height is the whole word's ink height; this choice is recorded
#     for reference.
#     """
#     chars = [c for c in text if not c.isspace()]
#     if not chars:
#         return None, "no_text"
#     classes = [_char_class(c) for c in chars]
#     if classes[0] == "capital":
#         return chars[0], "rule_1_capital_start"
#     for index, cls in enumerate(classes):
#         if index > 0 and cls == "capital":
#             return chars[index], "rule_1b_capital_in_middle"
#     for index, cls in enumerate(classes):
#         if cls in ("ascender", "descender"):
#             return chars[index], "rule_2_4_first_ascender_or_descender"
#     for index, cls in enumerate(classes):
#         if cls == "x_height":
#             return chars[index], "rule_5_x_height_only"
#     return chars[0], "rule_6_fallback_first_character"


# def _set_geometry(region: dict[str, Any], box: Box, dpi: float) -> None:
#     """Write box, size and point values into a region."""
#     x0, y0, x1, y1 = box
#     width, height = x1 - x0, y1 - y0
#     height_px = width if region["orientation"] == "vertical" else height
#     region.update({
#         "x": x0, "y": y0, "width": width, "height": height,
#         "text_height_px": height_px, "text_height_pt": _pt(height_px, dpi),
#         "width_pt": _pt(width, dpi), "height_pt": _pt(height, dpi),
#         "x_pt": _pt(x0, dpi), "y_pt": _pt(y0, dpi),
#         "refined_box": {"x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1},
#     })


# # ---------------------------------------------------------------------------
# # Pipeline (steps 1-6 for one image)
# # ---------------------------------------------------------------------------

# def run_pipeline(image_path: Path, dpi: float, reader: TextReader,
#                  ignore_roman: bool = False) -> dict[str, Any]:
#     color = load_color(image_path)
#     gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)     # detection/measurement only
#     image_height, image_width = gray.shape

#     regions: list[dict[str, Any]] = []
#     skipped: list[dict[str, Any]] = []

#     for detected in detect_text_regions(gray):                          # step 2
#         refined, refine_applied = refine_box(gray, detected)            # step 3
#         if refined[2] - refined[0] < 1 or refined[3] - refined[1] < 1:
#             skipped.append({"reason": "empty_after_refinement", "text": "",
#                             "detected_box": detected})
#             continue

#         vertical = is_vertical(detected)
#         region: dict[str, Any] = {
#             "object_id": len(regions) + len(skipped) + 1,
#             "orientation": "vertical" if vertical else "horizontal",
#             "refine_applied": refine_applied,
#             "detected_box": {"x_min": detected[0], "y_min": detected[1],
#                              "x_max": detected[2], "y_max": detected[3]},
#         }
#         _set_geometry(region, refined, dpi)

#         text, conf = reader.read(crop_for_ocr(color, refined, vertical))  # step 4
#         text = text.strip()
#         region.update({"text": text, "ocr_conf": round(conf, 3),
#                        "low_confidence": conf < OCR_MIN_CONF})
#         if not text:
#             skipped.append({"reason": "no_text", "text": "", "detected_box": refined})
#             continue

#         flags, cleaned = split_text(text, ignore_roman)                 # step 5
#         region["measured_text"] = cleaned
#         region["symbol_strip"] = "none"
#         if all(flags):
#             skipped.append({"reason": "symbols_only", "text": text, "detected_box": refined})
#             continue
#         if any(flags):
#             new_box, method = strip_symbols(gray, refined, vertical, flags)
#             region["symbol_strip"] = method
#             if new_box is not None:
#                 _set_geometry(region, new_box, dpi)                     # step 6

#         selected, rule = select_height_character(cleaned)
#         region["selected_character"], region["selection_rule"] = selected, rule
#         regions.append(region)

#     return {
#         "source_image": image_path.name,
#         "original_width": int(image_width),
#         "original_height": int(image_height),
#         "dpi": dpi,
#         "points_per_inch": POINTS_PER_INCH,
#         "detection_engine": "opencv",
#         "text_source": "paddleocr",
#         "refinement_engine": "opencv",
#         "regions": regions,
#         "skipped": skipped,
#     }


# # ---------------------------------------------------------------------------
# # Step 7a: Excel output
# # ---------------------------------------------------------------------------

# def _box_text(box: dict[str, int]) -> str:
#     return f"({box['x_min']}, {box['y_min']}) to ({box['x_max']}, {box['y_max']})"


# def write_excel(result: dict[str, Any], destination: Path) -> Path:
#     wb = Workbook()
#     ws = wb.active
#     ws.title = "Text measurements"

#     ws["A1"] = "Text measurements (pixels in original image)"
#     ws["A1"].font = TITLE_FONT
#     ws["A2"] = "Source image"
#     ws["A2"].font = TEXT_FONT
#     ws["B2"] = result["source_image"]
#     ws["B2"].font = INPUT_FONT
#     ws["A3"] = "DPI (used for point conversion)"
#     ws["A3"].font = TEXT_FONT
#     ws["B3"] = result["dpi"]
#     ws["B3"].font = INPUT_FONT

#     headers = ["ID", "Text (OCR)", "Measured text (no symbols)", "Symbol strip",
#                "OCR confidence", "X (px)", "Y (px)", "Width (px)", "Height (px)",
#                "Text height (px)", "Text height (pt)", "Orientation",
#                "Selected character", "Selection rule", "Detected box", "Refined box"]
#     widths = [6, 26, 22, 14, 12, 9, 9, 11, 11, 14, 14, 12, 12, 30, 26, 26]
#     px_col = headers.index("Text height (px)") + 1
#     pt_col = headers.index("Text height (pt)") + 1
#     px_letter = get_column_letter(px_col)

#     header_row = 5
#     for col, name in enumerate(headers, 1):
#         cell = ws.cell(row=header_row, column=col, value=name)
#         cell.font = HEADER_FONT
#         cell.fill = HEADER_FILL
#         cell.alignment = Alignment(wrap_text=True, vertical="center")
#     ws.row_dimensions[header_row].height = 32

#     for index, region in enumerate(result["regions"]):
#         r = header_row + 1 + index
#         values = [
#             region["object_id"], region["text"], region["measured_text"],
#             region["symbol_strip"], region["ocr_conf"],
#             region["x"], region["y"], region["width"], region["height"],
#             region["text_height_px"],
#             f"={px_letter}{r}*72/$B$3",                   # live formula: px to pt
#             region["orientation"], region["selected_character"],
#             region["selection_rule"],
#             _box_text(region["detected_box"]), _box_text(region["refined_box"]),
#         ]
#         for col, value in enumerate(values, 1):
#             cell = ws.cell(row=r, column=col, value=value)
#             cell.font = FORMULA_FONT if col == pt_col else INPUT_FONT
#         ws.cell(row=r, column=pt_col).number_format = "0.00"

#     for index, width in enumerate(widths, 1):
#         ws.column_dimensions[get_column_letter(index)].width = width
#     ws.freeze_panes = "D6"

#     skip_ws = wb.create_sheet("Skipped")
#     for col, name in enumerate(["Reason", "OCR text", "Box"], 1):
#         cell = skip_ws.cell(row=1, column=col, value=name)
#         cell.font = HEADER_FONT
#         cell.fill = HEADER_FILL
#     for index, item in enumerate(result["skipped"], 2):
#         d = item["detected_box"]
#         skip_ws.cell(row=index, column=1, value=item["reason"]).font = INPUT_FONT
#         skip_ws.cell(row=index, column=2, value=item.get("text", "")).font = INPUT_FONT
#         skip_ws.cell(row=index, column=3,
#                      value=f"({d[0]}, {d[1]}) to ({d[2]}, {d[3]})").font = INPUT_FONT
#     for index, width in enumerate([24, 22, 30], 1):
#         skip_ws.column_dimensions[get_column_letter(index)].width = width

#     destination.parent.mkdir(parents=True, exist_ok=True)
#     wb.save(destination)
#     return destination


# # ---------------------------------------------------------------------------
# # Step 7b: reviewed image (built from the COLOUR original)
# # ---------------------------------------------------------------------------

# def save_reviewed(image_path: Path, result: dict[str, Any], destination: Path) -> Path:
#     annotated = load_color(image_path)
#     font = cv2.FONT_HERSHEY_SIMPLEX
#     for region in result["regions"]:
#         b = region["refined_box"]
#         cv2.rectangle(annotated, (b["x_min"], b["y_min"]),
#                       (b["x_max"] - 1, b["y_max"] - 1), (0, 200, 0), 1)
#         name = region["measured_text"] or region["text"] or f"#{region['object_id']}"
#         label = f"{name} {region['text_height_px']}px"
#         (tw, th), base = cv2.getTextSize(label, font, 0.35, 1)
#         ty = b["y_min"] - 3 if b["y_min"] - 3 - th >= 0 else b["y_max"] + th + 3
#         cv2.rectangle(annotated, (b["x_min"], ty - th - 2),
#                       (min(b["x_min"] + tw, annotated.shape[1] - 1), ty + base), (0, 0, 0), -1)
#         cv2.putText(annotated, label, (b["x_min"], ty), font, 0.35,
#                     (0, 255, 255), 1, cv2.LINE_AA)

#     destination.parent.mkdir(parents=True, exist_ok=True)
#     if not cv2.imwrite(str(destination), annotated):
#         raise OSError(f"Could not save reviewed image: {destination}")
#     return destination


# # ---------------------------------------------------------------------------
# # Command line
# # ---------------------------------------------------------------------------

# def process_one(image: Path, out_dir: Path, dpi: float, reader: TextReader,
#                 ignore_roman: bool) -> None:
#     stem = image.stem
#     result = run_pipeline(image, dpi, reader, ignore_roman)
#     (out_dir / f"{stem}_measurements.json").write_text(
#         json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
#     write_excel(result, out_dir / f"{stem}_measurements.xlsx")
#     reviewed = save_reviewed(image, result, out_dir / REVIEWED_SUBDIR / f"{stem}_reviewed.png")
#     low = sum(1 for r in result["regions"] if r["low_confidence"])
#     edge = sum(1 for r in result["regions"] if r["symbol_strip"] == "edge_strip")
#     print(f"{image.name}: {len(result['regions'])} regions, {len(result['skipped'])} skipped, "
#           f"{low} low-confidence, {edge} edge_strip -> {reviewed.name}")


# def main(argv: list[str] | None = None) -> int:
#     parser = argparse.ArgumentParser(
#         description="Detect (OpenCV) and read (OCR) text in charts, ignoring symbols.")
#     parser.add_argument("path", type=Path, help="An image or a folder of images (never modified)")
#     parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
#     parser.add_argument("--dpi", type=float, default=DEFAULT_DPI)
#     parser.add_argument("--ignore-roman-words", action="store_true",
#                         help="also ignore words made only of I V X L C D M")
#     args = parser.parse_args(argv)
#     if args.dpi <= 0:
#         parser.error("--dpi must be positive")

#     print(f"ChartXtract {BUILD_TAG} ({Path(__file__).name})")
#     args.output_dir.mkdir(parents=True, exist_ok=True)
#     images = (sorted(p for p in args.path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
#               if args.path.is_dir() else [args.path])
#     if not images:
#         parser.error(f"no images found in {args.path}")

#     reader = TextReader()                       # loaded once for the whole batch
#     for image in images:
#         try:
#             process_one(image, args.output_dir, args.dpi, reader, args.ignore_roman_words)
#         except Exception as error:              # keep the batch going
#             print(f"{image.name}: FAILED ({error})")
#     return 0


# if __name__ == "__main__":
#     raise SystemExit(main())


"""ChartXtract text pipeline: OpenCV for locating text, an OCR model for reading it.

Per image:
  Step 1  Load the original (read only, colour preserved).
  Step 2  OpenCV detects candidate text regions (gradient, closing, contours).
  Step 3  OpenCV refines each region to its ink pixels.
  Step 4  OCR (PaddleOCR, recognition only) reads each region. No labels CSV.
  Step 5  Symbols are ignored: punctuation, math/currency signs, Greek letters
          (and optionally Roman-numeral words). OpenCV re-measures the box
          around the remaining characters only.
  Step 6  The height character is chosen with the sequence rules below, and
          OpenCV measures THAT character's glyph. Its height is the text height.
  Step 7  Write JSON, Excel and an annotated colour copy.

Height-character sequences:
  Sequence 1  ABCDEFGHIJKLMNOPRSTUVWXYZ  (25 capitals, no Q; digits also here)
  Sequence 2  Q
  Sequence 3  acemnorsuvwxz              (13, least priority)
  Sequence 4  bdfhiklt                   (8)
  Sequence 5  gjpqy                      (5)

Rules:
  Step 1  Starts with a Sequence 1 capital      -> that first capital   (Sun -> S)
  Step 2  Starts with Q                         -> Q                    (Quit -> Q)
  Step 3  Only Sequence 3 letters               -> first letter         (sun -> s)
  Step 4  Starts with a Sequence 4 letter       -> first letter         (ting -> t)
  Step 5  Starts with a Sequence 5 letter       -> first letter         (got -> g)
  Step 6  Mixed, starts with Sequence 3         -> first character that is NOT
                                                   Sequence 3           (eight -> i)

Run:
    python chartxtract_ocr_opencv.py <image_or_folder> [--output-dir DIR] [--dpi 96]
                                     [--ignore-roman-words]

Install:
    pip install opencv-python numpy openpyxl paddleocr paddlepaddle
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any
import os
import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
BUILD_TAG = "ocr + opencv build v5 (sequence rules, per-character height)"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path(r"C:\Users\Sahana.NS\Desktop\text_extraction\New folder (6)\New folder (2)\output")
REVIEWED_SUBDIR = "reviewed"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_DPI = 96.0
POINTS_PER_INCH = 72.0

# Detection (pixels at the image's own resolution)
DETECT_CLOSE_W_MIN = 5           # smallest horizontal gap that is closed
DETECT_CLOSE_W_RATIO = 0.3       # gap closed = this x typical text height (adapts to every image)
DETECT_CLOSE_W_MAX = 15
DETECT_CLOSE_H = 3               # joins strokes of one line
DETECT_MIN_HEIGHT = 10           # removes tick-mark specks
DETECT_MAX_HEIGHT_RATIO = 0.25   # taller regions are graphics, not text
DETECT_MIN_AREA = 40

# Refinement
CROP_PAD_RATIO = 0.5
VERTICAL_ASPECT_RATIO = 1.5
MIN_GLYPH_HEIGHT_RATIO = 0.05
MAX_GLYPH_HEIGHT_RATIO = 1.5
MAX_GLYPH_WIDTH_RATIO = 2.0

# OCR
OCR_MIN_CONF = 0.5               # below this a region is flagged low_confidence
OCR_MIN_HEIGHT = 48              # crops are enlarged to at least this height
OCR_PAD = 3
VERTICAL_READS_BOTTOM_TO_TOP = True   # rotated y-axis titles read upward

# Symbol handling
SYMBOL_MIN_HEIGHT_RATIO = 0.4    # fallback: marks shorter than this x tallest glyph are dropped
GLYPH_MERGE_PAD = 2
_ROMAN_WORD = re.compile(r"^[IVXLCDM]+$")

# Height-character sequences (exactly as specified)
SEQUENCE_1 = frozenset("ABCDEFGHIJKLMNOPRSTUVWXYZ")   # 25 capitals, Q excluded
SEQUENCE_2 = frozenset("Q")
SEQUENCE_3 = frozenset("acemnorsuvwxz")               # 13, least priority
SEQUENCE_4 = frozenset("bdfhiklt")                    # 8
SEQUENCE_5 = frozenset("gjpqy")                       # 5
DIGITS_AS_SEQUENCE_1 = True      # digits are capital height; set False to treat as unknown

# A measured character must be at least this share of the word height,
# otherwise the glyph match is rejected and the word height is used.
CHAR_MIN_HEIGHT_RATIO = 0.3

# Excel styling
FONT = "Arial"
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
INPUT_FONT = Font(name=FONT, color="0000FF")
FORMULA_FONT = Font(name=FONT, color="000000")
TEXT_FONT = Font(name=FONT)
TITLE_FONT = Font(name=FONT, bold=True, size=14)

Box = tuple[int, int, int, int]  # x_min, y_min, x_max, y_max


# ---------------------------------------------------------------------------
# Step 1: load the original (read only)
# ---------------------------------------------------------------------------

def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert to 8-bit WITHOUT stretching contrast, so colours stay true."""
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        return np.rint(image / 257.0).astype(np.uint8)
    image = image.astype(np.float32)
    if image.max() <= 1.0:
        image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def load_color(path: Path) -> np.ndarray:
    """8-bit, 3-channel BGR array. Alpha is composited onto white."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    image = _to_uint8(image)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    channels = image.shape[2]
    if channels == 4:
        alpha = image[..., 3:4].astype(np.float32) / 255.0
        blended = image[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        return np.clip(blended, 0, 255).astype(np.uint8)
    if channels == 2:  # gray + alpha
        alpha = image[..., 1].astype(np.float32) / 255.0
        blended = image[..., 0].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        return cv2.cvtColor(np.clip(blended, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return image


# ---------------------------------------------------------------------------
# Step 2: OpenCV text-region detection
# ---------------------------------------------------------------------------

def _contour_boxes(gray: np.ndarray, close_w: int) -> list[Box]:
    edges = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))
    _, mask = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, DETECT_CLOSE_H))
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[Box] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h < DETECT_MIN_HEIGHT or h > DETECT_MAX_HEIGHT_RATIO * gray.shape[0]:
            continue
        if w * h < DETECT_MIN_AREA:
            continue
        boxes.append((x, y, x + w, y + h))
    return boxes


def detect_text_regions(gray: np.ndarray) -> list[Box]:
    """Candidate text boxes in reading order.

    Pass 1 (narrow closing) estimates the typical text size; pass 2 closes gaps
    proportional to it, so words merge but separate tick labels stay apart.
    """
    first = _contour_boxes(gray, DETECT_CLOSE_W_MIN)
    if first:
        typical = float(np.median([min(b[2] - b[0], b[3] - b[1]) for b in first]))
        close_w = int(np.clip(round(DETECT_CLOSE_W_RATIO * typical * 2),
                              DETECT_CLOSE_W_MIN, DETECT_CLOSE_W_MAX))
    else:
        close_w = DETECT_CLOSE_W_MIN
    boxes = _contour_boxes(gray, close_w)
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def is_vertical(box: Box) -> bool:
    x0, y0, x1, y1 = box
    return (y1 - y0) > VERTICAL_ASPECT_RATIO * (x1 - x0)


# ---------------------------------------------------------------------------
# Step 3: OpenCV refinement to the ink pixels
# ---------------------------------------------------------------------------

def _ink_mask(work: np.ndarray, inner: Box) -> np.ndarray:
    """Ink mask (255 = ink). Otsu threshold is computed inside the text box only."""
    lx0, ly0, lx1, ly1 = inner
    region = work[ly0:ly1, lx0:lx1]
    if region.size == 0 or int(region.min()) == int(region.max()):
        return np.zeros(work.shape, dtype=np.uint8)
    threshold, _ = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark_share = float(np.mean(region <= threshold))
    mask = work <= threshold if dark_share < 0.5 else work > threshold
    return np.where(mask, 255, 0).astype(np.uint8)


def _prepare_crop(gray: np.ndarray, box: Box, pad: int, vertical: bool):
    """Padded crop, transposed when vertical. Returns (work, inner, (px0, py0))."""
    x0, y0, x1, y1 = box
    full_h, full_w = gray.shape
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(full_w, x1 + pad), min(full_h, y1 + pad)
    crop = gray[py0:py1, px0:px1]
    if vertical:
        work = np.ascontiguousarray(crop.T)
        inner = (y0 - py0, x0 - px0, y1 - py0, x1 - px0)
    else:
        work = crop
        inner = (x0 - px0, y0 - py0, x1 - px0, y1 - py0)
    return work, inner, (px0, py0)


def _to_original(box: Box, origin: tuple[int, int], vertical: bool) -> Box:
    """Map a box from the (possibly transposed) crop back to original pixels."""
    bx0, by0, bx1, by1 = box
    px0, py0 = origin
    if vertical:
        return (px0 + by0, py0 + bx0, px0 + by1, py0 + bx1)
    return (px0 + bx0, py0 + by0, px0 + bx1, py0 + by1)


def _word_box(ink: np.ndarray, inner: Box) -> Box | None:
    """Union of plausible ink blobs whose centres lie inside the text box."""
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        ink, connectivity=8, ltype=cv2.CV_32S)
    lx0, ly0, lx1, ly1 = inner
    band = ly1 - ly0
    height, width = ink.shape
    left = top = right = bottom = None
    for label in range(1, count):
        cx, cy = centroids[label]
        if not (lx0 <= cx < lx1 and ly0 <= cy < ly1):
            continue
        x, y, w, h, _ = (int(v) for v in stats[label])
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue  # touches the crop edge: a border or neighbouring line
        if h < MIN_GLYPH_HEIGHT_RATIO * band or h > MAX_GLYPH_HEIGHT_RATIO * band:
            continue
        if w > MAX_GLYPH_WIDTH_RATIO * band:
            continue
        left = x if left is None else min(left, x)
        top = y if top is None else min(top, y)
        right = x + w if right is None else max(right, x + w)
        bottom = y + h if bottom is None else max(bottom, y + h)
    if left is None:
        return None
    return left, top, right, bottom


def refine_box(gray: np.ndarray, detected: Box) -> tuple[Box, bool]:
    """Shrink a detected box to its ink. Returns (box, refined?)."""
    x0, y0, x1, y1 = detected
    pad = max(1, round(CROP_PAD_RATIO * min(x1 - x0, y1 - y0)))
    vertical = is_vertical(detected)
    work, inner, origin = _prepare_crop(gray, detected, pad, vertical)
    box = _word_box(_ink_mask(work, inner), inner)
    if box is None:
        return detected, False
    return _to_original(box, origin, vertical), True


# ---------------------------------------------------------------------------
# Step 4: OCR (recognition only; OpenCV already found the box)
# ---------------------------------------------------------------------------
class TextReader:
    """PaddleOCR text recognition. Supports PaddleOCR 3.x and 2.x."""

    def __init__(self, lang: str = "en") -> None:
        try:                                            # PaddleOCR 3.x
            from paddleocr import TextRecognition
        except ImportError:                             # PaddleOCR 2.x
            from paddleocr import PaddleOCR
            self._model = PaddleOCR(use_angle_cls=False, lang=lang, show_log=False)
            self._mode = "v2"
            return
        try:
            self._model = TextRecognition(model_name="PP-OCRv5_server_rec",
                                          enable_mkldnn=False)
        except (TypeError, ValueError):
            self._model = TextRecognition(model_name="PP-OCRv5_server_rec")
        self._mode = "v3"

    def read(self, bgr: np.ndarray) -> tuple[str, float]:
        """Return (text, confidence) for one upright text-line crop."""
        bgr = np.ascontiguousarray(bgr)
        try:
            if self._mode == "v3":
                out = self._model.predict(input=bgr)
                if not out:
                    return "", 0.0
                return str(out[0]["rec_text"]), float(out[0]["rec_score"])
            result = self._model.ocr(bgr, det=False, cls=False)
            if not result or not result[0]:
                return "", 0.0
            text, conf = result[0][0]
            return str(text), float(conf)
        except RuntimeError as error:
            print(f"OCR recognition failed on one crop: {error}")
            return "", 0.0

def crop_for_ocr(color: np.ndarray, box: Box, vertical: bool) -> np.ndarray:
    """Colour crop, upright, enlarged and white-bordered for OCR."""
    x0, y0, x1, y1 = box
    h, w = color.shape[:2]
    crop = color[max(0, y0 - OCR_PAD):min(h, y1 + OCR_PAD),
                 max(0, x0 - OCR_PAD):min(w, x1 + OCR_PAD)]
    if vertical:  # upward-reading text is turned clockwise to read left to right
        code = cv2.ROTATE_90_CLOCKWISE if VERTICAL_READS_BOTTOM_TO_TOP \
            else cv2.ROTATE_90_COUNTERCLOCKWISE
        crop = cv2.rotate(crop, code)
    if crop.shape[0] < OCR_MIN_HEIGHT:
        scale = OCR_MIN_HEIGHT / crop.shape[0]
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))


# ---------------------------------------------------------------------------
# Step 5: ignore symbols (OCR text says WHICH characters, OpenCV says WHERE)
# ---------------------------------------------------------------------------

def _is_greek(char: str) -> bool:
    o = ord(char)
    return (0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF
            or o in (0x00B5, 0x2126))   # micro sign, ohm sign


def is_symbol_char(char: str) -> bool:
    """Punctuation, math/currency signs, Greek letters, Unicode Roman numerals."""
    return (not char.isalnum()) or _is_greek(char) or 0x2160 <= ord(char) <= 0x2188


def split_text(text: str, ignore_roman: bool = False) -> tuple[list[bool], str]:
    """(one flag per non-space character, True = ignore) and the text without symbols."""
    flags: list[bool] = []
    kept_tokens: list[str] = []
    for token in text.split():
        whole = ignore_roman and bool(_ROMAN_WORD.match(token))
        token_flags = [whole or is_symbol_char(c) for c in token]
        flags.extend(token_flags)
        kept = "".join(c for c, f in zip(token, token_flags) if not f)
        if kept:
            kept_tokens.append(kept)
    return flags, " ".join(kept_tokens)


def glyph_boxes(gray: np.ndarray, box: Box, vertical: bool) -> list[Box]:
    """Glyph boxes in reading order. Components overlapping along the reading
    direction are merged (dot of i, pieces of %)."""
    work, inner, origin = _prepare_crop(gray, box, GLYPH_MERGE_PAD, vertical)
    ink = _ink_mask(work, inner)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        ink, connectivity=8, ltype=cv2.CV_32S)
    lx0, ly0, lx1, ly1 = inner

    comps: list[list[int]] = []
    for label in range(1, count):
        cx, cy = centroids[label]
        if not (lx0 <= cx < lx1 and ly0 <= cy < ly1):
            continue
        x, y, w, h, _ = (int(v) for v in stats[label])
        comps.append([x, y, x + w, y + h])
    comps.sort(key=lambda c: c[0])

    merged: list[list[int]] = []
    for c in comps:
        if merged and c[0] < merged[-1][2]:
            m = merged[-1]
            m[0], m[1] = min(m[0], c[0]), min(m[1], c[1])
            m[2], m[3] = max(m[2], c[2]), max(m[3], c[3])
        else:
            merged.append(c)

    out = [_to_original((b[0], b[1], b[2], b[3]), origin, vertical) for b in merged]
    if vertical and VERTICAL_READS_BOTTOM_TO_TOP:
        out.reverse()
    return out


def strip_symbols(gray: np.ndarray, box: Box, vertical: bool,
                  flags: list[bool]) -> tuple[Box | None, str]:
    """Box around the non-symbol glyphs only. Returns (box or None, method)."""
    groups = glyph_boxes(gray, box, vertical)
    if not groups:
        return None, "no_glyphs"

    if len(groups) == len(flags):                       # one glyph per character
        keep = [g for g, f in zip(groups, flags) if not f]
        method = "glyph_match"
    else:                                               # fallback: trim the ends
        lead = next((i for i, f in enumerate(flags) if not f), len(flags))
        trail = next((i for i, f in enumerate(reversed(flags)) if not f), len(flags))
        keep = groups[lead:len(groups) - trail] if len(groups) > lead + trail else groups
        cross = (lambda g: g[2] - g[0]) if vertical else (lambda g: g[3] - g[1])
        tallest = max(cross(g) for g in groups)
        keep = [g for g in keep if cross(g) >= SYMBOL_MIN_HEIGHT_RATIO * tallest]
        method = "edge_strip"

    if not keep:
        return None, method
    return (min(g[0] for g in keep), min(g[1] for g in keep),
            max(g[2] for g in keep), max(g[3] for g in keep)), method


# ---------------------------------------------------------------------------
# Step 6: height-character rules and measurement
# ---------------------------------------------------------------------------

def _pt(pixels: int, dpi: float) -> float:
    return round(pixels * POINTS_PER_INCH / dpi, 4)


def letter_sequence(char: str) -> int:
    """Sequence number 1-5 of a character, 0 when it is in no sequence."""
    if char in SEQUENCE_2:
        return 2
    if char in SEQUENCE_1:
        return 1
    if DIGITS_AS_SEQUENCE_1 and char.isdigit():
        return 1
    if char in SEQUENCE_4:
        return 4
    if char in SEQUENCE_5:
        return 5
    if char in SEQUENCE_3:
        return 3
    return 0


def select_height_character(text: str) -> tuple[str | None, int | None, str]:
    """Pick the character whose height represents the word.

    Returns (character, index among the non-space characters, rule).
    """
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return None, None, "no_text"
    seqs = [letter_sequence(c) for c in chars]

    first = seqs[0]
    if first == 1:
        return chars[0], 0, "step_1_capital_start"
    if first == 2:
        return chars[0], 0, "step_2_Q_start"
    if first == 4:
        return chars[0], 0, "step_4_sequence_4_start"
    if first == 5:
        return chars[0], 0, "step_5_sequence_5_start"

    # Starts with Sequence 3 (or an unknown character): Sequence 3 has the
    # least priority, so take the first character from any other sequence.
    for index, seq in enumerate(seqs):
        if seq in (1, 2, 4, 5):
            return chars[index], index, f"step_6_mix_first_sequence_{seq}"
    if all(seq == 3 for seq in seqs):
        return chars[0], 0, "step_3_only_sequence_3"
    return chars[0], 0, "fallback_first_character"


def measure_selected_character(gray: np.ndarray, box: Box, vertical: bool,
                               flags: list[bool], char_index: int) -> tuple[Box | None, str]:
    """Glyph box of the selected character.

    `box` is the region BEFORE symbol stripping, so its glyphs line up with
    `flags` (one flag per non-space OCR character). `char_index` counts only
    the kept (non-symbol) characters.
    """
    groups = glyph_boxes(gray, box, vertical)
    if not groups:
        return None, "no_glyphs"

    if len(groups) == len(flags):                       # one glyph per character
        kept = [g for g, f in zip(groups, flags) if not f]
        if char_index < len(kept):
            return kept[char_index], "glyph_match"

    if char_index == 0:                                 # first character: skip leading symbols
        lead = next((i for i, f in enumerate(flags) if not f), len(flags))
        if lead < len(groups):
            return groups[lead], "first_glyph"

    return None, "word_fallback"


def _set_geometry(region: dict[str, Any], box: Box, dpi: float) -> None:
    """Write box, size and point values into a region (word-level height)."""
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    height_px = width if region["orientation"] == "vertical" else height
    region.update({
        "x": x0, "y": y0, "width": width, "height": height,
        "text_height_px": height_px, "text_height_pt": _pt(height_px, dpi),
        "width_pt": _pt(width, dpi), "height_pt": _pt(height, dpi),
        "x_pt": _pt(x0, dpi), "y_pt": _pt(y0, dpi),
        "refined_box": {"x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1},
    })


def apply_character_height(region: dict[str, Any], gray: np.ndarray, box: Box,
                           vertical: bool, flags: list[bool], dpi: float) -> None:
    """Choose the height character and replace the word height with its height."""
    selected, index, rule = select_height_character(region["measured_text"])
    word_height = region["text_height_px"]
    region.update({
        "selected_character": selected, "selection_rule": rule,
        "word_height_px": word_height, "word_height_pt": _pt(word_height, dpi),
        "char_box": None, "height_source": "word_fallback",
    })
    if index is None:
        return

    char_box, method = measure_selected_character(gray, box, vertical, flags, index)
    if char_box is None:
        region["height_source"] = method
        return

    cx0, cy0, cx1, cy1 = char_box
    char_height = (cx1 - cx0) if vertical else (cy1 - cy0)
    if not (CHAR_MIN_HEIGHT_RATIO * word_height <= char_height <= word_height + 1):
        region["height_source"] = "word_fallback_implausible_glyph"
        return

    region.update({
        "text_height_px": char_height,
        "text_height_pt": _pt(char_height, dpi),
        "char_box": {"x_min": cx0, "y_min": cy0, "x_max": cx1, "y_max": cy1},
        "height_source": method,
    })


# ---------------------------------------------------------------------------
# Pipeline (steps 1-6 for one image)
# ---------------------------------------------------------------------------

def run_pipeline(image_path: Path, dpi: float, reader: TextReader,
                 ignore_roman: bool = False) -> dict[str, Any]:
    color = load_color(image_path)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)     # detection/measurement only
    image_height, image_width = gray.shape

    regions: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for detected in detect_text_regions(gray):                          # step 2
        refined, refine_applied = refine_box(gray, detected)            # step 3
        if refined[2] - refined[0] < 1 or refined[3] - refined[1] < 1:
            skipped.append({"reason": "empty_after_refinement", "text": "",
                            "detected_box": detected})
            continue

        vertical = is_vertical(detected)
        region: dict[str, Any] = {
            "object_id": len(regions) + len(skipped) + 1,
            "orientation": "vertical" if vertical else "horizontal",
            "refine_applied": refine_applied,
            "detected_box": {"x_min": detected[0], "y_min": detected[1],
                             "x_max": detected[2], "y_max": detected[3]},
        }
        _set_geometry(region, refined, dpi)

        text, conf = reader.read(crop_for_ocr(color, refined, vertical))  # step 4
        text = text.strip()
        region.update({"text": text, "ocr_conf": round(conf, 3),
                       "low_confidence": conf < OCR_MIN_CONF})
        if not text:
            skipped.append({"reason": "no_text", "text": "", "detected_box": refined})
            continue

        flags, cleaned = split_text(text, ignore_roman)                 # step 5
        region["measured_text"] = cleaned
        region["symbol_strip"] = "none"
        if all(flags):
            skipped.append({"reason": "symbols_only", "text": text, "detected_box": refined})
            continue
        if any(flags):
            new_box, method = strip_symbols(gray, refined, vertical, flags)
            region["symbol_strip"] = method
            if new_box is not None:
                _set_geometry(region, new_box, dpi)

        # step 6: glyphs are taken from the pre-strip box so they line up with flags
        apply_character_height(region, gray, refined, vertical, flags, dpi)
        regions.append(region)

    return {
        "source_image": image_path.name,
        "original_width": int(image_width),
        "original_height": int(image_height),
        "dpi": dpi,
        "points_per_inch": POINTS_PER_INCH,
        "detection_engine": "opencv",
        "text_source": "paddleocr",
        "refinement_engine": "opencv",
        "height_rule": "sequence rules, height of the selected character",
        "regions": regions,
        "skipped": skipped,
    }


# ---------------------------------------------------------------------------
# Step 7a: Excel output
# ---------------------------------------------------------------------------

def _box_text(box: dict[str, int] | None) -> str:
    if not box:
        return ""
    return f"({box['x_min']}, {box['y_min']}) to ({box['x_max']}, {box['y_max']})"


def write_excel(result: dict[str, Any], destination: Path) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Text measurements"

    ws["A1"] = "Text measurements (pixels in original image)"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "Source image"
    ws["A2"].font = TEXT_FONT
    ws["B2"] = result["source_image"]
    ws["B2"].font = INPUT_FONT
    ws["A3"] = "DPI (used for point conversion)"
    ws["A3"].font = TEXT_FONT
    ws["B3"] = result["dpi"]
    ws["B3"].font = INPUT_FONT

    headers = ["ID", "Text (OCR)", "Measured text (no symbols)", "Symbol strip",
               "OCR confidence", "X (px)", "Y (px)", "Width (px)", "Height (px)",
               "Word height (px)", "Text height (px)", "Text height (pt)", "Orientation",
               "Selected character", "Selection rule", "Height source",
               "Character box", "Detected box", "Refined box"]
    widths = [6, 26, 22, 14, 12, 9, 9, 11, 11, 13, 14, 14, 12, 12, 30, 22, 26, 26, 26]
    px_col = headers.index("Text height (px)") + 1
    pt_col = headers.index("Text height (pt)") + 1
    px_letter = get_column_letter(px_col)

    header_row = 5
    for col, name in enumerate(headers, 1):
        cell = ws.cell(row=header_row, column=col, value=name)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[header_row].height = 32

    for index, region in enumerate(result["regions"]):
        r = header_row + 1 + index
        values = [
            region["object_id"], region["text"], region["measured_text"],
            region["symbol_strip"], region["ocr_conf"],
            region["x"], region["y"], region["width"], region["height"],
            region["word_height_px"], region["text_height_px"],
            f"={px_letter}{r}*72/$B$3",                   # live formula: px to pt
            region["orientation"], region["selected_character"],
            region["selection_rule"], region["height_source"],
            _box_text(region["char_box"]),
            _box_text(region["detected_box"]), _box_text(region["refined_box"]),
        ]
        for col, value in enumerate(values, 1):
            cell = ws.cell(row=r, column=col, value=value)
            cell.font = FORMULA_FONT if col == pt_col else INPUT_FONT
        ws.cell(row=r, column=pt_col).number_format = "0.00"

    for index, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(index)].width = width
    ws.freeze_panes = "D6"

    skip_ws = wb.create_sheet("Skipped")
    for col, name in enumerate(["Reason", "OCR text", "Box"], 1):
        cell = skip_ws.cell(row=1, column=col, value=name)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
    for index, item in enumerate(result["skipped"], 2):
        d = item["detected_box"]
        skip_ws.cell(row=index, column=1, value=item["reason"]).font = INPUT_FONT
        skip_ws.cell(row=index, column=2, value=item.get("text", "")).font = INPUT_FONT
        skip_ws.cell(row=index, column=3,
                     value=f"({d[0]}, {d[1]}) to ({d[2]}, {d[3]})").font = INPUT_FONT
    for index, width in enumerate([24, 22, 30], 1):
        skip_ws.column_dimensions[get_column_letter(index)].width = width

    destination.parent.mkdir(parents=True, exist_ok=True)
    wb.save(destination)
    return destination


# ---------------------------------------------------------------------------
# Step 7b: reviewed image (built from the COLOUR original)
# ---------------------------------------------------------------------------

def save_reviewed(image_path: Path, result: dict[str, Any], destination: Path) -> Path:
    annotated = load_color(image_path)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for region in result["regions"]:
        b = region["refined_box"]
        cv2.rectangle(annotated, (b["x_min"], b["y_min"]),
                      (b["x_max"] - 1, b["y_max"] - 1), (0, 200, 0), 1)
        c = region.get("char_box")
        if c:  # the character whose height is reported, in magenta
            cv2.rectangle(annotated, (c["x_min"], c["y_min"]),
                          (c["x_max"] - 1, c["y_max"] - 1), (255, 0, 255), 1)
        name = region["measured_text"] or region["text"] or f"#{region['object_id']}"
        sel = region.get("selected_character") or "?"
        label = f"{name} [{sel}] {region['text_height_px']}px"
        (tw, th), base = cv2.getTextSize(label, font, 0.35, 1)
        ty = b["y_min"] - 3 if b["y_min"] - 3 - th >= 0 else b["y_max"] + th + 3
        cv2.rectangle(annotated, (b["x_min"], ty - th - 2),
                      (min(b["x_min"] + tw, annotated.shape[1] - 1), ty + base), (0, 0, 0), -1)
        cv2.putText(annotated, label, (b["x_min"], ty), font, 0.35,
                    (0, 255, 255), 1, cv2.LINE_AA)

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), annotated):
        raise OSError(f"Could not save reviewed image: {destination}")
    return destination


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def process_one(image: Path, out_dir: Path, dpi: float, reader: TextReader,
                ignore_roman: bool) -> None:
    stem = image.stem
    result = run_pipeline(image, dpi, reader, ignore_roman)
    (out_dir / f"{stem}_measurements.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_excel(result, out_dir / f"{stem}_measurements.xlsx")
    reviewed = save_reviewed(image, result, out_dir / REVIEWED_SUBDIR / f"{stem}_reviewed.png")
    low = sum(1 for r in result["regions"] if r["low_confidence"])
    edge = sum(1 for r in result["regions"] if r["symbol_strip"] == "edge_strip")
    fallback = sum(1 for r in result["regions"]
                   if r["height_source"].startswith("word_fallback")
                   or r["height_source"] == "no_glyphs")
    print(f"{image.name}: {len(result['regions'])} regions, {len(result['skipped'])} skipped, "
          f"{low} low-confidence, {edge} edge_strip, {fallback} word-height fallback "
          f"-> {reviewed.name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detect (OpenCV) and read (OCR) text in charts, ignoring symbols.")
    parser.add_argument("path", type=Path, help="An image or a folder of images (never modified)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--dpi", type=float, default=DEFAULT_DPI)
    parser.add_argument("--ignore-roman-words", action="store_true",
                        help="also ignore words made only of I V X L C D M")
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")

    print(f"ChartXtract {BUILD_TAG} ({Path(__file__).name})")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    images = (sorted(p for p in args.path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
              if args.path.is_dir() else [args.path])
    if not images:
        parser.error(f"no images found in {args.path}")

    reader = TextReader()                       # loaded once for the whole batch
    for image in images:
        try:
            process_one(image, args.output_dir, args.dpi, reader, args.ignore_roman_words)
        except Exception as error:              # keep the batch going
            print(f"{image.name}: FAILED ({error})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())