"""Original-image OCR text measurements and low-level foreground analysis.

The standalone command and pipeline use OCR regions; ``measure_image`` remains
a non-semantic threshold-segmentation helper.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .image_utils import map_box_to_original
from .text_detection import TextRegion, detect_text_regions
from .typographic_rules import (
    RuleStep,
    SequenceGroup,
    TokenRule,
    TYPOGRAPHIC_DPI,
    classify_char,
    compute_typographic_height,
    evaluate_token_rule,
    recalculate_typographic_box,
)

# Global OCR cache with bounded size: key = (image_hash, origin, excluded_boxes_hash), value = OCR results
# Using collections.OrderedDict for LRU-like behavior
from collections import OrderedDict
_OCR_CACHE: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
_OCR_CACHE_MAX_SIZE = 100  # Maximum number of cached OCR results

ThresholdMethod = Literal["otsu", "adaptive"]
SegmentationMethod = Literal["components", "contours"]
Polarity = Literal["auto", "dark", "light"]
Morphology = Literal["none", "open", "close", "open_close"]
Box = tuple[int, int, int, int]
ObjectType = Literal["connected_component", "contour", "provided_region"]
POINTS_PER_INCH = 72.0
DEFAULT_DPI = 300.0
HEIGHT_ADJUSTMENT_PX = 2
_TYPOGRAPHIC_TOKEN_DELIMITERS = frozenset("+-−–—±=×÷/%()[]{}")
_TYPOGRAPHIC_DASH_DELIMITERS = frozenset("-−–—")
_TYPOGRAPHIC_MODIFIER_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉"
_WORD_PATH_TOKEN_RE = re.compile(
    r"\d+(?:\.\d+)?|\.\d+|["
    + re.escape(_TYPOGRAPHIC_MODIFIER_DIGITS)
    + r"]+|[^\s\d"
    + re.escape(_TYPOGRAPHIC_MODIFIER_DIGITS)
    + re.escape("".join(_TYPOGRAPHIC_TOKEN_DELIMITERS))
    + r"]+|["
    + re.escape("".join(_TYPOGRAPHIC_TOKEN_DELIMITERS))
    + "]"
)
_TYPOGRAPHIC_TOKEN_RE = _WORD_PATH_TOKEN_RE
_NUMERIC_PATH_MODIFIER_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉"
_NUMERIC_PATH_TOKEN_DELIMITERS = frozenset("+-−–—±=×÷/%()[]{}")
_NUMERIC_PATH_TOKEN_RE = re.compile(
    r"\d+(?:\.\d+)?|\.\d+|["
    + re.escape(_NUMERIC_PATH_MODIFIER_DIGITS)
    + r"]+|[^\s\d"
    + re.escape(_NUMERIC_PATH_MODIFIER_DIGITS)
    + re.escape("".join(_NUMERIC_PATH_TOKEN_DELIMITERS))
    + r"]+|["
    + re.escape("".join(_NUMERIC_PATH_TOKEN_DELIMITERS))
    + "]"
)
_NUMERIC_PATH_DASHES = frozenset("-−–—")


# OpenCV/manual-label pipeline settings (merged from ChartXtract).
BUILD_TAG = "merged OCR + OpenCV measurement pipeline"
OUTPUT_DIR = Path("output")
REVIEWED_SUBDIR = "reviewed"
# Keep closing deliberately small: larger horizontal kernels merge nearby
# diagonal chart labels (for example, the Transducer labels) into one box.
DETECT_CLOSE_W = 3
DETECT_CLOSE_H = 2
DETECT_MIN_HEIGHT = 6
DETECT_MAX_HEIGHT_RATIO = 0.25
DETECT_MIN_AREA = 40
LABEL_MATCH_PX = 5
CROP_PAD_RATIO = 0.5
VERTICAL_ASPECT_RATIO = 1.5
MIN_GLYPH_HEIGHT_RATIO = 0.05
MAX_GLYPH_HEIGHT_RATIO = 1.5
MAX_GLYPH_WIDTH_RATIO = 2.0
ASCENDERS = frozenset("bdfhklt")
DESCENDERS = frozenset("gjpqy")
FONT = "Arial"
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
INPUT_FONT = Font(name=FONT, color="0000FF")
FORMULA_FONT = Font(name=FONT, color="000000")
TEXT_FONT = Font(name=FONT)
TITLE_FONT = Font(name=FONT, bold=True, size=14)



def _validate_dpi(dpi: float) -> float:
    if isinstance(dpi, bool):
        raise ValueError("dpi must be a finite positive number")
    try:
        numeric_dpi = float(dpi)
    except (TypeError, ValueError) as error:
        raise ValueError("dpi must be a finite positive number") from error
    if not np.isfinite(numeric_dpi) or numeric_dpi <= 0:
        raise ValueError("dpi must be a finite positive number")
    return numeric_dpi


def _points(pixels: int, dpi: float) -> float:
    return round(pixels * POINTS_PER_INCH / dpi, 4)


@dataclass(frozen=True)
class MeasurementConfig:
    """Controls foreground segmentation without changing source resolution."""

    threshold_method: ThresholdMethod = "otsu"
    segmentation_method: SegmentationMethod = "components"
    polarity: Polarity = "auto"
    morphology: Morphology = "none"
    morphology_kernel_size: int = 3
    adaptive_block_size: int = 31
    adaptive_constant: float = 5.0
    connectivity: Literal[4, 8] = 8
    minimum_area: int = 1
    maximum_area: int | None = None
    dpi: float = DEFAULT_DPI

    def __post_init__(self) -> None:
        if self.threshold_method not in ("otsu", "adaptive"):
            raise ValueError(f"Unsupported threshold method: {self.threshold_method}")
        if self.segmentation_method not in ("components", "contours"):
            raise ValueError(
                f"Unsupported segmentation method: {self.segmentation_method}"
            )
        if self.polarity not in ("auto", "dark", "light"):
            raise ValueError(f"Unsupported foreground polarity: {self.polarity}")
        if self.morphology not in ("none", "open", "close", "open_close"):
            raise ValueError(f"Unsupported morphology operation: {self.morphology}")
        if self.morphology_kernel_size < 1 or self.morphology_kernel_size % 2 == 0:
            raise ValueError("morphology_kernel_size must be a positive odd integer")
        if self.adaptive_block_size < 3 or self.adaptive_block_size % 2 == 0:
            raise ValueError("adaptive_block_size must be an odd integer of at least 3")
        if self.connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        if self.minimum_area < 1:
            raise ValueError("minimum_area must be at least 1")
        if self.maximum_area is not None and self.maximum_area < self.minimum_area:
            raise ValueError("maximum_area must be >= minimum_area")
        _validate_dpi(self.dpi)


@dataclass(frozen=True)
class ObjectMeasurement:
    """One measured object's enclosing box in original-image pixels."""

    object_id: int
    x: int
    y: int
    width: int
    height: int
    area: int
    object_type: str
    foreground_area: int | None = None
    original_height_px: int | None = None
    height_adjustment_px: int = 0
    text: str | None = None
    ocr_text: str | None = None
    content_type: str | None = None
    confidence: float | None = None
    ocr_bbox: dict[str, int] | None = None
    refined_bbox: dict[str, int] | None = None
    detection_confidence: float | None = None
    preprocessing: str | None = None
    # Typographic rule engine output (None when no text is available)
    typographic_data: dict[str, Any] | None = None

    def as_dict(self, dpi: float = DEFAULT_DPI) -> dict[str, Any]:
        scale = _validate_dpi(dpi)
        value: dict[str, Any] = {
            "object_id": self.object_id,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "width_px": self.width,
            "height": self.height,
            "adjusted_height_px": self.height,
            "original_height_px": self.original_height_px,
            "height_adjustment_px": self.height_adjustment_px,
            "area": self.area,
            "area_type": "bounding_box",
            "bounding_box": {
                "x_min": self.x,
                "y_min": self.y,
                "x_max": self.x + self.width,
                "y_max": self.y + self.height,
            },
            "original_bounding_box": {
                "x_min": self.x,
                "y_min": self.y,
                "x_max": self.x + self.width,
                "y_max": self.y + (self.original_height_px or self.height),
            },
            "coordinate_system": "original_image_pixels",
            "object_type": self.object_type,
            "x_points": _points(self.x, scale),
            "y_points": _points(self.y, scale),
            "width_points": _points(self.width, scale),
            "height_points": _points(self.height, scale),
            "dpi": scale,
            "area_points_squared": round(
                _points(self.width, scale) * _points(self.height, scale), 4
            ),
        }
        if self.foreground_area is not None:
            value["foreground_area"] = self.foreground_area
        if self.text is not None:
            value["text"] = self.text
        if self.ocr_text is not None:
            value["ocr_text"] = self.ocr_text
        if self.content_type is not None:
            value["content_type"] = self.content_type
        if self.confidence is not None:
            value["text_detection_confidence"] = round(self.confidence, 4)
        if self.ocr_bbox is not None:
            value["ocr_bbox"] = self.ocr_bbox
        if self.refined_bbox is not None:
            value["refined_bbox"] = self.refined_bbox
        if self.detection_confidence is not None:
            value["detection_confidence"] = round(self.detection_confidence, 4)
        if self.preprocessing is not None:
            value["preprocessing"] = self.preprocessing
        if self.typographic_data is not None:
            value["typographic"] = self.typographic_data
        return value


@dataclass(frozen=True)
class MeasurementResult:
    """Measurements and source-image metadata for a single image."""

    source_image: str
    original_width: int
    original_height: int
    measurements: tuple[ObjectMeasurement, ...]
    config: MeasurementConfig | None
    otsu_threshold: float | None
    image_channels: int | None = None
    image_format: str | None = None
    dpi: float = DEFAULT_DPI
    detection_method: str = "opencv_threshold_segmentation"

    def as_dict(self) -> dict[str, Any]:
        if self.config is None:
            method = {
                "threshold": (
                    "opencv_otsu_within_ocr_boxes"
                    if self.detection_method.startswith(("easyocr", "paddleocr"))
                    else None
                ),
                "segmentation": (
                    "ocr_regions"
                    if self.detection_method.startswith(("easyocr", "paddleocr"))
                    else "provided_regions"
                ),
                "polarity": None,
                "morphology": None,
                "otsu_threshold": None,
                "dpi": self.dpi,
                "typographic_dpi": TYPOGRAPHIC_DPI,
                "points_per_inch": POINTS_PER_INCH,
                "height_adjustment_px": HEIGHT_ADJUSTMENT_PX,
            }
        else:
            method = {
                "threshold": self.config.threshold_method,
                "segmentation": self.config.segmentation_method,
                "polarity": self.config.polarity,
                "morphology": self.config.morphology,
                "otsu_threshold": self.otsu_threshold,
                "dpi": self.dpi,
                "typographic_dpi": TYPOGRAPHIC_DPI,
                "points_per_inch": POINTS_PER_INCH,
                "height_adjustment_px": HEIGHT_ADJUSTMENT_PX,
            }
        method["detector"] = self.detection_method
        value: dict[str, Any] = {
            "source_image": self.source_image,
            "original_dimensions": {
                "width": self.original_width,
                "height": self.original_height,
                "channels": self.image_channels,
                "format": self.image_format,
            },
            "measurement_method": method,
            "measurement_units": {
                "coordinates_and_primary_dimensions": "original_image_pixels",
                "converted_dimensions": "typographic_points",
                "dpi": self.dpi,
                "typographic_dpi": TYPOGRAPHIC_DPI,
                "points_per_inch": POINTS_PER_INCH,
                "height_adjustment_px": HEIGHT_ADJUSTMENT_PX,
            },
            "measurements": [item.as_dict(self.dpi) for item in self.measurements],
        }
        return value


def _gray_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("Image must be grayscale, BGR, or BGRA")

    if gray.dtype == np.uint8:
        return gray
    if gray.dtype == np.uint16:
        return np.rint(gray.astype(np.float64) * (255.0 / 65535.0)).astype(np.uint8)
    if np.issubdtype(gray.dtype, np.integer):
        maximum = np.iinfo(gray.dtype).max
        if maximum <= 0:
            raise ValueError(f"Unsupported image dtype: {gray.dtype}")
        return np.rint(gray.astype(np.float64) * (255.0 / maximum)).clip(
            0, 255
        ).astype(np.uint8)
    if np.issubdtype(gray.dtype, np.floating) and np.isfinite(gray).all():
        minimum, maximum = float(gray.min()), float(gray.max())
        if minimum < 0 or maximum > 1:
            raise ValueError("Floating-point images must have values in [0, 1]")
        return np.rint(gray * 255).astype(np.uint8)
    raise ValueError(f"Unsupported or non-finite image dtype: {gray.dtype}")


def _numeric_gray_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("Numeric boxing image must be grayscale, BGR, or BGRA")

    if gray.dtype == np.uint8:
        return gray
    if gray.dtype == np.uint16:
        return np.rint(gray.astype(np.float64) * (255.0 / 65535.0)).astype(
            np.uint8
        )
    if np.issubdtype(gray.dtype, np.integer):
        maximum = np.iinfo(gray.dtype).max
        if maximum <= 0:
            raise ValueError(f"Unsupported numeric boxing image dtype: {gray.dtype}")
        return np.rint(gray.astype(np.float64) * (255.0 / maximum)).clip(
            0, 255
        ).astype(np.uint8)
    if np.issubdtype(gray.dtype, np.floating) and np.isfinite(gray).all():
        minimum, maximum = float(gray.min()), float(gray.max())
        if minimum < 0 or maximum > 1:
            raise ValueError("Numeric boxing float images must have values in [0, 1]")
        return np.rint(gray * 255).astype(np.uint8)
    raise ValueError(
        f"Unsupported or non-finite numeric boxing image dtype: {gray.dtype}"
    )


def _read_original_image(image_path: str | Path) -> tuple[Path, np.ndarray]:
    source = Path(image_path)
    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Could not read image: {source}")
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError(f"Image is empty or has an invalid shape: {source}")
    return source, image


def _border_median(gray: np.ndarray) -> float:
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    return float(np.median(border))


def _foreground_mask(
    gray: np.ndarray, config: MeasurementConfig
) -> tuple[np.ndarray, float | None]:
    polarity = config.polarity
    if polarity == "auto":
        polarity = "dark" if _border_median(gray) >= 127.5 else "light"
    threshold_type = cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
    otsu_threshold: float | None = None

    if config.threshold_method == "otsu":
        otsu_threshold, mask = cv2.threshold(
            gray, 0, 255, threshold_type | cv2.THRESH_OTSU
        )
    else:
        minimum_dimension = min(gray.shape)
        if minimum_dimension < 3:
            raise ValueError(
                "Adaptive thresholding requires an image at least 3x3 pixels"
            )
        block_size = min(
            config.adaptive_block_size,
            minimum_dimension if minimum_dimension % 2 else minimum_dimension - 1,
        )
        mask = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            threshold_type,
            block_size,
            config.adaptive_constant,
        )

    if config.morphology != "none":
        size = config.morphology_kernel_size
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        if config.morphology in ("open", "open_close"):
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if config.morphology in ("close", "open_close"):
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return np.ascontiguousarray(mask), otsu_threshold


def _contrast_foreground_mask(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = float(np.median(border))
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark_fraction = np.count_nonzero(gray <= threshold) / gray.size
    light_fraction = np.count_nonzero(gray > threshold) / gray.size
    if abs(dark_fraction - light_fraction) > 0.05:
        polarity = (
            cv2.THRESH_BINARY_INV
            if dark_fraction < light_fraction
            else cv2.THRESH_BINARY
        )
    else:
        polarity = (
            cv2.THRESH_BINARY_INV
            if background >= threshold
            else cv2.THRESH_BINARY
        )
    _, mask = cv2.threshold(gray, threshold, 255, polarity)

    foreground_fraction = np.count_nonzero(mask) / mask.size
    if (
        polarity == cv2.THRESH_BINARY
        and 45 < background < 200
        and foreground_fraction >= 0.28
    ):
        contrast_threshold = (
            background + (255 - background) * 0.65
            if polarity == cv2.THRESH_BINARY
            else background * 0.35
        )
        _, contrast_mask = cv2.threshold(gray, contrast_threshold, 255, polarity)
        if np.count_nonzero(contrast_mask) > 0:
            mask = contrast_mask

    has_horizontal_rule = False
    if gray.shape[1] >= 12:
        line_width = max(8, int(gray.shape[1] * 0.35))
        line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_width, 1))
        horizontal_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, line_kernel)
        has_horizontal_rule = bool(
            np.any(np.count_nonzero(horizontal_lines, axis=1) >= gray.shape[1] * 0.6)
        )
        mask = cv2.subtract(mask, horizontal_lines)
    return mask, has_horizontal_rule


def _numeric_foreground_mask(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = float(np.median(border))
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark_fraction = np.count_nonzero(gray <= threshold) / gray.size
    light_fraction = np.count_nonzero(gray > threshold) / gray.size
    if abs(dark_fraction - light_fraction) > 0.05:
        polarity = (
            cv2.THRESH_BINARY_INV
            if dark_fraction < light_fraction
            else cv2.THRESH_BINARY
        )
    else:
        polarity = (
            cv2.THRESH_BINARY_INV
            if background >= threshold
            else cv2.THRESH_BINARY
        )
    _, mask = cv2.threshold(gray, threshold, 255, polarity)

    foreground_fraction = np.count_nonzero(mask) / mask.size
    if polarity == cv2.THRESH_BINARY and 45 < background < 200 and foreground_fraction >= 0.28:
        contrast_threshold = background + (255 - background) * 0.65
        _, contrast_mask = cv2.threshold(gray, contrast_threshold, 255, polarity)
        if np.count_nonzero(contrast_mask) > 0:
            mask = contrast_mask

    has_horizontal_rule = False
    if gray.shape[1] >= 12:
        line_width = max(8, int(gray.shape[1] * 0.35))
        line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_width, 1))
        horizontal_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, line_kernel)
        has_horizontal_rule = bool(
            np.any(np.count_nonzero(horizontal_lines, axis=1) >= gray.shape[1] * 0.6)
        )
        mask = cv2.subtract(mask, horizontal_lines)
    return mask, has_horizontal_rule


def _merge_text_glyph_fragments(
    glyphs: list[dict[str, Any]], text: str | None
) -> list[dict[str, Any]]:
    if text is None:
        return glyphs
    compact_text = "".join(character for character in text if not character.isspace())
    if not compact_text.isalpha() and not re.fullmatch(
        r"(?:[A-Z][a-z]?)+(?:[0-9₀₁₂₃₄₅₆₇₈₉]+)?", compact_text
    ):
        return glyphs
    expected_count = len(compact_text)
    if len(glyphs) <= expected_count:
        return glyphs

    groups = [
        {**glyph, "components": list(glyph.get("components", []))}
        for glyph in glyphs
    ]
    while len(groups) > expected_count:
        candidates: list[tuple[float, int]] = []
        for index, (left, right) in enumerate(zip(groups, groups[1:])):
            left_height = float(left["height"])
            right_height = float(right["height"])
            height = max(left_height, right_height)
            gap = right["x_min"] - left["x_max"]
            top_difference = abs(left["y_min"] - right["y_min"])
            bottom_difference = abs(left["y_max"] - right["y_max"])
            union_width = right["x_max"] - left["x_min"]
            if (
                height <= 0
                or gap < -height * 0.1
                or gap > height * 0.35
                or min(left_height, right_height) < height * 0.55
                or top_difference > height * 0.4
                or bottom_difference > height * 0.35
                or union_width > height * 1.5
            ):
                continue
            score = (
                top_difference + bottom_difference + max(0, gap)
            ) / height
            candidates.append((score, index))

        if candidates:
            _, index = min(candidates)
            left, right = groups[index], groups[index + 1]
            merged = {
                "x_min": min(left["x_min"], right["x_min"]),
                "x_max": max(left["x_max"], right["x_max"]),
                "y_min": min(left["y_min"], right["y_min"]),
                "y_max": max(left["y_max"], right["y_max"]),
                "height": max(left["y_max"], right["y_max"])
                - min(left["y_min"], right["y_min"]),
                "area": left.get("area", 0) + right.get("area", 0),
                "components": [
                    *left.get("components", []),
                    *right.get("components", []),
                ],
            }
            groups[index : index + 2] = [merged]
            continue

        contained_fragment = next(
            (
                index
                for index, fragment in enumerate(groups)
                if any(
                    index != other_index
                    and fragment["height"] <= other["height"] * 0.2
                    and other["x_min"] <= fragment["x_min"]
                    and fragment["x_max"] <= other["x_max"]
                    and other["y_min"] <= fragment["y_min"]
                    and fragment["y_max"] <= other["y_max"]
                    for other_index, other in enumerate(groups)
                )
            ),
            None,
        )
        if contained_fragment is None:
            break
        groups.pop(contained_fragment)
    return groups


def _glyph_groups(
    crop: np.ndarray, text: str | None = None
) -> list[dict[str, Any]]:
    gray = _gray_uint8(crop)
    if min(gray.shape) < 3:
        return []
    mask, has_horizontal_rule = _contrast_foreground_mask(gray)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8, ltype=cv2.CV_32S
    )
    components = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if area < 3 or height < 2 or width < 2:
            continue
        if width >= crop.shape[1] * 0.9 and height <= 2:
            continue
        components.append(
            {
                "x_min": x,
                "x_max": x + width,
                "y_min": y,
                "y_max": y + height,
                "height": height,
                "area": area,
            }
        )
    components.sort(key=lambda component: component["x_min"])

    maximum_component_height = max(
        (component["height"] for component in components), default=0
    )
    components = [
        component
        for component in components
        if not (
            (
                component["x_min"] == 0
                or component["x_max"] == crop.shape[1]
            )
            and component["x_max"] - component["x_min"]
            <= max(2, int(crop.shape[0] * 0.15))
            and component["height"] >= crop.shape[0] * 0.8
        )
        and not (
            component["x_max"] - component["x_min"]
            >= max(8, component["height"] * 2)
            and (
                not has_horizontal_rule
                or component["x_max"] - component["x_min"]
                >= crop.shape[1] * 0.6
            )
        )
    ]
    groups: list[dict[str, Any]] = []
    for component in components:
        overlap_width = (
            min(component["x_max"], groups[-1]["x_max"])
            - max(component["x_min"], groups[-1]["x_min"])
            if groups
            else 0
        )
        previous_component = (
            max(
                groups[-1]["components"],
                key=lambda item: (item["area"], item["height"]),
            )
            if groups
            else None
        )
        vertical_gap = (
            max(
                0,
                max(component["y_min"], previous_component["y_min"])
                - min(component["y_max"], previous_component["y_max"]),
            )
            if previous_component is not None
            else 0
        )
        both_detached_parts = (
            previous_component is not None
            and component["height"] < maximum_component_height * 0.55
            and previous_component["height"] < maximum_component_height * 0.55
            and vertical_gap <= maximum_component_height * 0.5
        )
        joins_existing_glyph = (
            previous_component is not None
            and overlap_width > 0
            and overlap_width
            >= min(
                component["x_max"] - component["x_min"],
                groups[-1]["x_max"] - groups[-1]["x_min"],
            )
            * 0.5
            and (
                min(component["height"], previous_component["height"])
                < max(component["height"], previous_component["height"]) * 0.7
                or both_detached_parts
            )
        )
        if joins_existing_glyph:
            group = groups[-1]
            group["x_max"] = max(group["x_max"], component["x_max"])
            group["components"].append(component)
        else:
            groups.append(
                {
                    "x_min": component["x_min"],
                    "x_max": component["x_max"],
                    "components": [component],
                }
            )

    for group in groups:
        dominant = max(
            group["components"],
            key=lambda component: (component["area"], component["height"]),
        )
        if dominant["height"] < maximum_component_height * 0.55:
            group["y_min"] = min(
                component["y_min"] for component in group["components"]
            )
            group["y_max"] = max(
                component["y_max"] for component in group["components"]
            )
            group["height"] = group["y_max"] - group["y_min"]
        else:
            group["y_min"] = dominant["y_min"]
            group["y_max"] = dominant["y_max"]
            group["height"] = dominant["height"]
    return _merge_text_glyph_fragments(groups, text)


def _numeric_glyph_groups(
    crop: np.ndarray, text: str | None = None
) -> list[dict[str, Any]]:
    gray = _numeric_gray_uint8(crop)
    if min(gray.shape) < 3:
        return []
    mask, has_horizontal_rule = _numeric_foreground_mask(gray)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8, ltype=cv2.CV_32S
    )
    components = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if area < 3 or height < 2 or width < 2:
            continue
        if width >= crop.shape[1] * 0.9 and height <= 2:
            continue
        if width >= max(8, height * 2):
            is_short_dash = height <= 2 and width < crop.shape[1] * 0.2
            is_long_rule = has_horizontal_rule and width >= crop.shape[1] * 0.6
            if not is_short_dash or is_long_rule:
                continue
        components.append(
            {
                "x_min": x,
                "x_max": x + width,
                "y_min": y,
                "y_max": y + height,
                "height": height,
                "area": area,
            }
        )
    components.sort(key=lambda component: component["x_min"])
    maximum_component_height = max(
        (component["height"] for component in components), default=0
    )
    groups: list[dict[str, Any]] = []
    for component in components:
        overlap_width = (
            min(component["x_max"], groups[-1]["x_max"])
            - max(component["x_min"], groups[-1]["x_min"])
            if groups
            else 0
        )
        previous_component = (
            max(
                groups[-1]["components"],
                key=lambda item: (item["area"], item["height"]),
            )
            if groups
            else None
        )
        vertical_gap = (
            max(
                0,
                max(component["y_min"], previous_component["y_min"])
                - min(component["y_max"], previous_component["y_max"]),
            )
            if previous_component is not None
            else 0
        )
        both_detached_parts = (
            previous_component is not None
            and component["height"] < maximum_component_height * 0.55
            and previous_component["height"] < maximum_component_height * 0.55
            and vertical_gap <= maximum_component_height * 0.5
        )
        joins_existing_glyph = (
            previous_component is not None
            and overlap_width > 0
            and overlap_width
            >= min(
                component["x_max"] - component["x_min"],
                groups[-1]["x_max"] - groups[-1]["x_min"],
            )
            * 0.5
            and (
                min(component["height"], previous_component["height"])
                < max(component["height"], previous_component["height"]) * 0.7
                or both_detached_parts
            )
        )
        if joins_existing_glyph:
            group = groups[-1]
            group["x_min"] = min(group["x_min"], component["x_min"])
            group["x_max"] = max(group["x_max"], component["x_max"])
            group["components"].append(component)
        else:
            groups.append(
                {
                    "x_min": component["x_min"],
                    "x_max": component["x_max"],
                    "components": [component],
                }
            )

    for group in groups:
        dominant = max(
            group["components"],
            key=lambda component: (component["area"], component["height"]),
        )
        if dominant["height"] < maximum_component_height * 0.55:
            group["y_min"] = min(
                component["y_min"] for component in group["components"]
            )
            group["y_max"] = max(
                component["y_max"] for component in group["components"]
            )
            group["height"] = group["y_max"] - group["y_min"]
        else:
            group["y_min"] = dominant["y_min"]
            group["y_max"] = dominant["y_max"]
            group["height"] = dominant["height"]
        group["area"] = sum(
            component["area"] for component in group["components"]
        )

    return _merge_numeric_glyph_fragments(groups, text)


def _merge_numeric_glyph_fragments(
    glyphs: list[dict[str, Any]], text: str | None
) -> list[dict[str, Any]]:
    expected_count = (
        len("".join(character for character in text if not character.isspace()))
        if text is not None
        else len(glyphs)
    )
    if len(glyphs) <= expected_count:
        return glyphs

    groups = list(glyphs)
    if expected_count == 1:
        return [
            {
                "x_min": min(group["x_min"] for group in groups),
                "x_max": max(group["x_max"] for group in groups),
                "y_min": min(group["y_min"] for group in groups),
                "y_max": max(group["y_max"] for group in groups),
                "height": max(group["y_max"] for group in groups)
                - min(group["y_min"] for group in groups),
                "area": sum(group.get("area", 0) for group in groups),
                "components": [
                    component
                    for group in groups
                    for component in group.get("components", [])
                ],
            }
        ]
    while len(groups) > expected_count:
        candidates: list[tuple[float, int]] = []
        for index, (left, right) in enumerate(zip(groups, groups[1:])):
            left_height = float(left["height"])
            right_height = float(right["height"])
            height = max(left_height, right_height)
            gap = right["x_min"] - left["x_max"]
            top_difference = abs(left["y_min"] - right["y_min"])
            bottom_difference = abs(left["y_max"] - right["y_max"])
            union_width = right["x_max"] - left["x_min"]
            if (
                height <= 0
                or gap < -height * 0.1
                or gap > height * 0.35
                or min(left_height, right_height) < height * 0.55
                or top_difference > height * 0.4
                or bottom_difference > height * 0.35
                or union_width > height * 1.5
            ):
                continue
            score = (
                top_difference + bottom_difference + max(0, gap)
            ) / height
            candidates.append((score, index))

        if candidates:
            _, index = min(candidates)
            left, right = groups[index], groups[index + 1]
            groups[index : index + 2] = [
                {
                    "x_min": left["x_min"],
                    "x_max": right["x_max"],
                    "y_min": min(left["y_min"], right["y_min"]),
                    "y_max": max(left["y_max"], right["y_max"]),
                    "height": max(left["y_max"], right["y_max"])
                    - min(left["y_min"], right["y_min"]),
                    "area": left.get("area", 0) + right.get("area", 0),
                    "components": [
                        *left.get("components", []),
                        *right.get("components", []),
                    ],
                }
            ]
            continue

        contained_fragment = next(
            (
                index
                for index, fragment in enumerate(groups)
                if any(
                    index != other_index
                    and fragment["height"] <= other["height"] * 0.2
                    and other["x_min"] <= fragment["x_min"]
                    and fragment["x_max"] <= other["x_max"]
                    and other["y_min"] <= fragment["y_min"]
                    and fragment["y_max"] <= other["y_max"]
                    for other_index, other in enumerate(groups)
                )
            ),
            None,
        )
        if contained_fragment is None:
            break
        groups.pop(contained_fragment)
    return groups


def _numeric_geometry_baseline(
    glyphs: list[dict[str, Any]],
) -> tuple[int | None, int]:
    if not glyphs:
        return None, 0
    maximum_height = max(glyph["height"] for glyph in glyphs)
    body_glyphs = [
        glyph for glyph in glyphs if glyph["height"] >= maximum_height * 0.55
    ]
    if not body_glyphs:
        return None, maximum_height
    return _modal_glyph_bottom(body_glyphs), maximum_height


def _numeric_annotation_roles(characters: list[str]) -> dict[int, str]:
    roles: dict[int, str] = {}
    for index, character in enumerate(characters):
        if character not in ("_", "^"):
            continue
        role = "subscript" if character == "_" else "superscript"
        roles[index] = "special"
        next_index = index + 1
        if next_index < len(characters) and characters[next_index] == "{":
            roles[next_index] = "special"
            next_index += 1
        while next_index < len(characters) and characters[next_index].isalnum():
            roles[next_index] = role
            next_index += 1
        if next_index < len(characters) and characters[next_index] == "}":
            roles[next_index] = "special"
    return roles


def _numeric_glyph_annotation(
    character: str,
    glyph: dict[str, Any],
    baseline: int | None,
    body_height: int,
    body_top: int | None,
) -> str | None:
    if character == ".":
        return None
    if character in "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾":
        return "superscript"
    if character in "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎":
        return "subscript"
    if baseline is None or body_top is None or not body_height:
        return None
    if glyph["height"] >= body_height * 0.75:
        return None
    if (
        glyph["y_max"] <= baseline - body_height * 0.25
        and glyph["y_min"] < body_top - max(1, body_height * 0.1)
    ):
        return "superscript"
    if (
        glyph["y_min"] >= baseline - body_height * 0.45
        and glyph["y_max"] >= baseline - max(1, body_height * 0.05)
    ):
        return "subscript"
    return None


def _align_numeric_text_glyphs(
    text: str, glyphs: list[dict[str, Any]]
) -> tuple[list[int | None], list[str | None]]:
    characters = [character for character in text if not character.isspace()]
    if not characters or not glyphs:
        return [None] * len(characters), [None] * len(characters)

    if len(glyphs) < len(characters):
        unmapped_count = len(characters) - len(glyphs)
        missing_indices = [
            index for index, character in enumerate(characters) if character == "."
        ][:unmapped_count]
        if len(missing_indices) < unmapped_count:
            missing_indices.extend(
                index
                for index, character in enumerate(characters)
                if character in ("_", "^", "{", "}")
                and index not in missing_indices
            )
            missing_indices = missing_indices[:unmapped_count]
        if len(missing_indices) < unmapped_count:
            missing_indices.extend(
                index
                for index in range(len(characters) - 1, -1, -1)
                if index not in missing_indices
            )
            missing_indices = missing_indices[:unmapped_count]
        retained_indices = [
            index for index in range(len(characters)) if index not in missing_indices
        ]
        mapping: list[int | None] = [None] * len(characters)
        for glyph_index, character_index in enumerate(retained_indices):
            mapping[character_index] = glyph_index
    elif len(characters) == 1:
        mapping = [max(range(len(glyphs)), key=lambda index: glyphs[index]["area"])]
    else:
        mapping = [
            round(index * (len(glyphs) - 1) / (len(characters) - 1))
            for index in range(len(characters))
        ]
    baseline, body_height = _numeric_geometry_baseline(glyphs)
    body_glyphs = [
        glyph for glyph in glyphs if glyph["height"] >= body_height * 0.75
    ]
    body_top = (
        min(glyph["y_min"] for glyph in body_glyphs) if body_glyphs else None
    )
    annotations = [
        _numeric_glyph_annotation(
            character,
            glyphs[glyph_index],
            baseline,
            body_height,
            body_top,
        )
        if glyph_index is not None
        else None
        for character, glyph_index in zip(characters, mapping)
    ]
    text_positions = [
        index for index, character in enumerate(text) if not character.isspace()
    ]
    for index in range(1, len(characters)):
        if (
            annotations[index] is not None
            or not characters[index].isdigit()
            or not characters[index - 1].isdigit()
            or text_positions[index] != text_positions[index - 1] + 1
        ):
            continue
        glyph_index = mapping[index]
        previous_glyph_index = mapping[index - 1]
        if (
            glyph_index is None
            or previous_glyph_index is None
            or glyph_index == previous_glyph_index
        ):
            continue
        glyph = glyphs[glyph_index]
        previous_glyph = glyphs[previous_glyph_index]
        if (
            glyph["height"] < previous_glyph["height"] * 0.9
            and glyph["y_max"]
            <= previous_glyph["y_max"]
            - max(1, previous_glyph["height"] * 0.15)
        ):
            annotations[index] = "superscript"
    return mapping, annotations


def _glyph_ink_vertical_bounds(glyph: dict[str, Any]) -> tuple[int, int]:
    components = glyph.get("components", [])
    if not components:
        return glyph["y_min"], glyph["y_max"]
    return (
        min(component["y_min"] for component in components),
        max(component["y_max"] for component in components),
    )


def _typographic_token_baseline(
    selected: list[tuple[str, dict[str, Any]]],
    governing_character: str | None = None,
) -> tuple[int, str]:
    if governing_character == "Q":
        q_glyph = next(
            (glyph for character, glyph in selected if character == "Q"), None
        )
        if q_glyph is not None:
            return _glyph_ink_vertical_bounds(q_glyph)[1], "character_geometry"

    maximum_height = max(glyph["height"] for _, glyph in selected)
    body = [
        (character, glyph)
        for character, glyph in selected
        if glyph["height"] >= maximum_height * 0.55
        and classify_char(character) != SequenceGroup.SEQ_5
        and character != "Q"
    ]
    if body:
        bottoms = [_glyph_ink_vertical_bounds(glyph)[1] for _, glyph in body]
        values, counts = np.unique(bottoms, return_counts=True)
        common = counts.max()
        return int(values[counts == common].max()), "character_geometry"

    glyphs = [
        glyph
        for _, glyph in selected
        if glyph["height"] >= maximum_height * 0.55
    ] or [glyph for _, glyph in selected]
    top = min(_glyph_ink_vertical_bounds(glyph)[0] for glyph in glyphs)
    bottom = max(_glyph_ink_vertical_bounds(glyph)[1] for glyph in glyphs)
    return int(round(top + 0.72 * (bottom - top))), "estimated"


def _measured_x_height_top(
    selected: list[tuple[str, dict[str, Any]]], rule: TokenRule
) -> int | None:
    if rule.step == RuleStep.STEP_3:
        x_height_glyphs = [
            glyph
            for character, glyph in selected
            if classify_char(character) == SequenceGroup.SEQ_3
        ]
        return (
            min(glyph["y_min"] for glyph in x_height_glyphs)
            if x_height_glyphs
            else None
        )
    if rule.step not in (RuleStep.STEP_5, RuleStep.STEP_6) or (
        rule.governing_group != SequenceGroup.SEQ_5
    ):
        return None
    x_height_glyphs = [
        glyph
        for character, glyph in selected
        if classify_char(character) == SequenceGroup.SEQ_3
    ]
    if x_height_glyphs:
        return min(glyph["y_min"] for glyph in x_height_glyphs)
    if rule.governing_group == SequenceGroup.SEQ_5:
        governing_glyph = next(
            (
                glyph
                for character, glyph in selected
                if character == rule.governing_char
            ),
            None,
        )
        if governing_glyph is not None:
            return governing_glyph["y_min"]
    return None


def _modal_glyph_bottom(groups: list[dict[str, Any]]) -> int:
    bottoms, counts = np.unique(
        [group["y_max"] for group in groups], return_counts=True
    )
    most_common = counts.max()
    common_bottoms = bottoms[counts == most_common]
    return int(
        max(
            common_bottoms,
            key=lambda bottom: (
                max(
                    group["height"]
                    for group in groups
                    if group["y_max"] == bottom
                ),
                -bottom,
            ),
        )
    )


def _geometry_baseline(groups: list[dict[str, Any]]) -> tuple[int | None, int]:
    if not groups:
        return None, 0
    maximum_height = max(group["height"] for group in groups)
    body_groups = [
        group for group in groups if group["height"] >= maximum_height * 0.55
    ]
    if not body_groups:
        return None, maximum_height
    return _modal_glyph_bottom(body_groups), maximum_height


def _estimate_text_baseline(crop: np.ndarray) -> int | None:
    """Find the modal glyph bottom, excluding isolated descender tails."""
    baseline, _ = _geometry_baseline(_glyph_groups(crop))
    return baseline


def _text_space_boundaries(text: str) -> set[int]:
    boundaries = set()
    character_index = 0
    for character in text:
        if character.isspace():
            boundaries.add(character_index)
        else:
            character_index += 1
    return boundaries


def _format_annotation_roles(
    characters: list[str],
    *,
    boundaries: set[int] | None = None,
) -> dict[int, str]:
    boundaries = boundaries or set()
    roles: dict[int, str] = {}
    for index, character in enumerate(characters):
        if character not in ("_", "^"):
            continue
        role = "subscript" if character == "_" else "superscript"
        roles[index] = "special"
        next_index = index + 1
        if next_index < len(characters) and characters[next_index] == "{":
            roles[next_index] = "special"
            next_index += 1
        while (
            next_index < len(characters)
            and next_index not in boundaries
            and characters[next_index].isalnum()
        ):
            roles[next_index] = role
            next_index += 1
        if next_index < len(characters) and characters[next_index] == "}":
            roles[next_index] = "special"

    for index, character in enumerate(characters):
        if classify_char(character) != SequenceGroup.SEQ_7:
            continue
        for direction in (-1, 1):
            neighbor = index + direction
            while (
                0 <= neighbor < len(characters)
                and max(index, neighbor) not in boundaries
                and characters[neighbor].isalpha()
                and classify_char(characters[neighbor]) != SequenceGroup.SEQ_7
            ):
                roles.setdefault(neighbor, "greek_compound")
                neighbor += direction
    return roles


def _trim_excluded_edge_bounds(crop: np.ndarray, text: str) -> tuple[int, int]:
    """Trim isolated leading/trailing non-measurement glyphs from the text width."""
    excluded_groups = {
        SequenceGroup.SEQ_7,
        SequenceGroup.SUPER,
        SequenceGroup.SUB,
        SequenceGroup.OTHER,
    }
    leading = 0
    while leading < len(text) and classify_char(text[leading]) in excluded_groups:
        leading += 1
    trailing = 0
    while trailing < len(text) - leading and classify_char(
        text[len(text) - trailing - 1]
    ) in excluded_groups:
        trailing += 1
    if not leading and not trailing:
        return 0, crop.shape[1]

    glyph_groups = _glyph_groups(crop)
    if not glyph_groups:
        return 0, crop.shape[1]
    glyph_intervals = [
        [group["x_min"], group["x_max"]] for group in glyph_groups
    ]

    if leading + trailing >= len(glyph_intervals):
        return 0, crop.shape[1]
    left_bound = glyph_intervals[leading][0] if leading else 0
    right_bound = (
        glyph_intervals[len(glyph_intervals) - trailing - 1][1]
        if trailing
        else crop.shape[1]
    )
    if left_bound >= right_bound:
        return 0, crop.shape[1]
    return left_bound, right_bound


def _align_text_glyphs(
    text: str, glyphs: list[dict[str, Any]]
) -> tuple[list[int | None], list[str | None]]:
    characters = [character for character in text if not character.isspace()]
    format_roles = _format_annotation_roles(
        characters, boundaries=_text_space_boundaries(text)
    )
    baseline, body_height = _geometry_baseline(glyphs)
    if baseline is not None and body_height:
        body_top = min(
            glyph["y_min"]
            for glyph in glyphs
            if glyph["height"] >= body_height * 0.75
        )
        for glyph in glyphs:
            is_small = glyph["height"] < body_height * 0.75
            glyph["annotation"] = None
            if not is_small:
                continue
            if (
                glyph["y_max"] <= baseline - body_height * 0.25
                and glyph["y_min"] < body_top - max(1, body_height * 0.1)
            ):
                glyph["annotation"] = "superscript"
            elif (
                glyph["y_min"] >= baseline - body_height * 0.45
                and glyph["y_max"] >= baseline - max(1, body_height * 0.05)
            ):
                glyph["annotation"] = "subscript"
    else:
        for glyph in glyphs:
            glyph["annotation"] = None

    char_count, glyph_count = len(characters), len(glyphs)
    median_glyph_height = float(
        np.median([glyph["height"] for glyph in glyphs])
    )
    costs = np.full((char_count + 1, glyph_count + 1), np.inf)
    actions: list[list[tuple[int, int, str] | None]] = [
        [None] * (glyph_count + 1) for _ in range(char_count + 1)
    ]
    costs[0, 0] = 0.0
    for char_index in range(char_count + 1):
        for glyph_index in range(glyph_count + 1):
            current = costs[char_index, glyph_index]
            if not np.isfinite(current):
                continue
            if (
                char_index < char_count
                and glyph_index < glyph_count
                and format_roles.get(char_index) != "special"
            ):
                annotation = glyphs[glyph_index]["annotation"]
                height_ratio = (
                    glyphs[glyph_index]["height"] / median_glyph_height
                    if median_glyph_height
                    else 1.0
                )
                match_cost = (
                    0.05 if annotation is not None else 0.0
                ) + max(0.0, height_ratio - 1.75) * 4.0
                new_cost = current + match_cost
                if new_cost < costs[char_index + 1, glyph_index + 1]:
                    costs[char_index + 1, glyph_index + 1] = new_cost
                    actions[char_index + 1][glyph_index + 1] = (
                        char_index,
                        glyph_index,
                        "match",
                    )
            if glyph_index < glyph_count:
                skip_cost = (
                    0.1
                    if glyphs[glyph_index]["annotation"] is not None
                    else 2.0
                ) + (glyph_count - glyph_index) * 0.001
                new_cost = current + skip_cost
                if new_cost < costs[char_index, glyph_index + 1]:
                    costs[char_index, glyph_index + 1] = new_cost
                    actions[char_index][glyph_index + 1] = (
                        char_index,
                        glyph_index,
                        "skip_glyph",
                    )
            if char_index < char_count:
                character = characters[char_index]
                if character in _TYPOGRAPHIC_TOKEN_DELIMITERS:
                    skip_cost = 2.5
                elif character in ("_", "^", "{", "}"):
                    skip_cost = 0.05
                elif format_roles.get(char_index) in (
                    "subscript",
                    "superscript",
                    "greek_compound",
                ):
                    skip_cost = 0.05
                elif classify_char(character) in (
                    SequenceGroup.SEQ_7,
                    SequenceGroup.SUPER,
                    SequenceGroup.SUB,
                    SequenceGroup.OTHER,
                ):
                    skip_cost = 0.1
                else:
                    # Prefer retaining leading letters when glyph and text counts differ.
                    skip_cost = 2.0 + (char_count - char_index) * 0.001
                new_cost = current + skip_cost
                if new_cost < costs[char_index + 1, glyph_index]:
                    costs[char_index + 1, glyph_index] = new_cost
                    actions[char_index + 1][glyph_index] = (
                        char_index,
                        glyph_index,
                        "skip_character",
                    )

    mapping: list[int | None] = [None] * char_count
    annotations: list[str | None] = [None] * char_count
    char_index, glyph_index = char_count, glyph_count
    while char_index or glyph_index:
        action = actions[char_index][glyph_index]
        if action is None:
            return [None] * char_count, [None] * char_count
        previous_char, previous_glyph, operation = action
        if operation == "match":
            mapping[previous_char] = previous_glyph
            annotations[previous_char] = glyphs[previous_glyph]["annotation"]
        char_index, glyph_index = previous_char, previous_glyph

    text_glyphs = [
        glyphs[index]
        for char_index, index in enumerate(mapping)
        if index is not None
        and format_roles.get(char_index) is None
        and classify_char(characters[char_index])
        not in (
            SequenceGroup.SEQ_7,
            SequenceGroup.SUPER,
            SequenceGroup.SUB,
            SequenceGroup.OTHER,
        )
    ]
    text_baseline, text_body_height = _geometry_baseline(text_glyphs)
    if text_baseline is not None and text_body_height:
        baseline, body_height = text_baseline, text_body_height
        text_body_top = min(
            glyph["y_min"]
            for glyph in text_glyphs
            if glyph["height"] >= text_body_height * 0.75
        )
        for glyph in glyphs:
            glyph["annotation"] = None
        for character_index, glyph_index in enumerate(mapping):
            if (
                glyph_index is None
                or format_roles.get(character_index) is not None
                or characters[character_index] == "."
                or classify_char(characters[character_index])
                in (
                    SequenceGroup.SEQ_7,
                    SequenceGroup.SUPER,
                    SequenceGroup.SUB,
                    SequenceGroup.OTHER,
                )
            ):
                continue
            glyph = glyphs[glyph_index]
            if glyph["height"] >= body_height * 0.75:
                continue
            if (
                glyph["y_max"] <= baseline - body_height * 0.25
                and glyph["y_min"] < text_body_top - max(1, body_height * 0.1)
            ):
                glyph["annotation"] = "superscript"
            elif (
                glyph["y_min"] >= baseline - body_height * 0.45
                and glyph["y_max"] >= baseline - max(1, body_height * 0.05)
            ):
                glyph["annotation"] = "subscript"
        annotations = [
            glyphs[index]["annotation"] if index is not None else None
            for index in mapping
        ]

    if baseline is not None and body_height:
        for index, character in enumerate(characters):
            glyph_index = mapping[index]
            if (
                glyph_index is not None
                and classify_char(character) == SequenceGroup.NUMERIC
                and glyphs[glyph_index]["y_max"]
                > baseline + body_height * 0.15
            ):
                annotations[index] = "subscript"
            # Never promote a SEQ_1 or SEQ_2 capital to a subscript: a capital
            # letter cannot be a stoichiometric subscript.  This prevents
            # second-token capitals in hyphenated formulas (e.g. CH2-CH-NH3)
            # from being wrongly labelled subscript when their glyph is in the
            # right portion of the crop and appears shorter than the body.
            elif (
                glyph_index is not None
                and classify_char(character) in (SequenceGroup.SEQ_1, SequenceGroup.SEQ_2)
                and annotations[index] == "subscript"
            ):
                annotations[index] = None
        index = 0
        while index < char_count:
            if not characters[index].isdigit():
                index += 1
                continue
            end = index + 1
            while (
                end < char_count
                and characters[end].isdigit()
            ):
                end += 1
            if any(
                annotations[position] == "subscript"
                for position in range(index, end)
            ):
                for position in range(index, end):
                    annotations[position] = "subscript"
            index = end
    return mapping, annotations


def _split_glyph_groups_by_tokens(
    glyphs: list[dict[str, Any]], token_lengths: list[int]
) -> list[list[dict[str, Any]]] | None:
    token_count = len(token_lengths)
    if token_count == 1:
        return [glyphs]
    if len(glyphs) < token_count:
        return None
    total_characters = sum(token_lengths)
    if total_characters == 0:
        return None

    boundaries = [0]
    consumed_characters = 0
    for token_index, token_length in enumerate(token_lengths[:-1]):
        consumed_characters += token_length
        expected = round(len(glyphs) * consumed_characters / total_characters)
        minimum = boundaries[-1] + 1
        maximum = len(glyphs) - (token_count - token_index - 1)
        target = min(max(expected, minimum), maximum)
        window = max(1, round(len(glyphs) * 0.05))
        candidate_start = max(minimum, target - window)
        candidate_end = min(maximum, target + window)
        candidates = list(range(candidate_start, candidate_end + 1))
        gaps = {
            index: glyphs[index]["x_min"] - glyphs[index - 1]["x_max"]
            for index in candidates
        }
        typical_height = float(np.median([glyph["height"] for glyph in glyphs]))
        largest_gap_index = max(candidates, key=lambda index: gaps[index])
        if gaps[largest_gap_index] > np.median(list(gaps.values())) + typical_height * 0.2:
            cut = max(
                candidates,
                key=lambda index: (
                    gaps[index] - abs(index - target) * typical_height * 0.25
                ),
            )
        else:
            cut = min(candidates, key=lambda index: abs(index - target))
        boundaries.append(cut)
    boundaries.append(len(glyphs))
    return [
        glyphs[start:end]
        for start, end in zip(boundaries, boundaries[1:])
    ]


def _split_numeric_glyph_groups_by_tokens(
    glyphs: list[dict[str, Any]], token_lengths: list[int]
) -> list[list[dict[str, Any]]] | None:
    if not token_lengths or sum(token_lengths) == 0:
        return None
    if len(token_lengths) == 1:
        return [glyphs]
    if not glyphs:
        return [[] for _ in token_lengths]

    widths = [max(1, glyph["x_max"] - glyph["x_min"]) for glyph in glyphs]
    median_width = float(np.median(widths))
    glyph_weights = [
        max(1, round(width / median_width)) for width in widths
    ]
    cumulative_weights = [0]
    for weight in glyph_weights:
        cumulative_weights.append(cumulative_weights[-1] + weight)
    total_characters = sum(token_lengths)
    cuts = [0]
    consumed_characters = 0
    median_height = float(np.median([glyph["height"] for glyph in glyphs]))

    for token_length in token_lengths[:-1]:
        consumed_characters += token_length
        candidates = range(cuts[-1], len(glyphs) + 1)
        cut = min(
            candidates,
            key=lambda index: (
                abs(
                    cumulative_weights[index]
                    - consumed_characters * cumulative_weights[-1]
                    / total_characters
                )
                * median_height
                - (
                    glyphs[index]["x_min"] - glyphs[index - 1]["x_max"]
                    if 0 < index < len(glyphs)
                    else 0
                )
            ),
        )
        cuts.append(cut)
    cuts.append(len(glyphs))
    return [glyphs[start:end] for start, end in zip(cuts, cuts[1:])]


def _fallback_segment_from_geometry(
    token: str,
    char_indices: list[int],
    characters: list[str],
    text_annotation_roles: dict[int, str],
    mapping: list[int | None],
    spatial_annotations: list[str | None],
    glyphs: list[dict[str, Any]],
    origin: tuple[int, int],
    dpi: float,
) -> dict[str, Any] | None:
    excluded_groups = {
        SequenceGroup.SEQ_7,
        SequenceGroup.SUPER,
        SequenceGroup.SUB,
        SequenceGroup.OTHER,
    }
    primary_characters = []
    excluded = []
    for char_index in char_indices:
        character = characters[char_index]
        group = classify_char(character)
        text_annotation = text_annotation_roles.get(char_index)
        spatial_annotation = spatial_annotations[char_index]
        if group in excluded_groups or text_annotation or spatial_annotation:
            reason = (
                "greek"
                if text_annotation == "greek_compound"
                else text_annotation
            ) or spatial_annotation or (
                "greek"
                if group == SequenceGroup.SEQ_7
                else "superscript"
                if group == SequenceGroup.SUPER
                else "subscript"
                if group == SequenceGroup.SUB
                else "special"
            )
            excluded.append({"character": character, "reason": reason})
        else:
            primary_characters.append(character)

    primary_text = "".join(primary_characters)
    if not primary_text:
        return None
    rule = evaluate_token_rule(primary_text)
    if rule.governing_char is None:
        return None

    eligible_glyphs = [
        glyphs[mapping[index]]
        for index in char_indices
        if mapping[index] is not None
        and classify_char(characters[index]) not in excluded_groups
        and not text_annotation_roles.get(index)
        and not spatial_annotations[index]
    ]
    if not eligible_glyphs:
        return None
    eligible_pairs = [
        (characters[index], glyphs[mapping[index]])
        for index in char_indices
        if mapping[index] is not None
        and classify_char(characters[index]) not in excluded_groups
        and not text_annotation_roles.get(index)
        and not spatial_annotations[index]
    ]
    baseline, baseline_source = _typographic_token_baseline(
        eligible_pairs, rule.governing_char
    )
    body_height = max(glyph["height"] for _, glyph in eligible_pairs)
    body_glyphs = [
        glyph
        for _, glyph in eligible_pairs
        if glyph["height"] >= body_height * 0.55
    ] or eligible_glyphs
    body_ink_bounds = [_glyph_ink_vertical_bounds(glyph) for glyph in body_glyphs]

    governing_index = next(
        (
            index
            for index in char_indices
            if characters[index] == rule.governing_char
            and classify_char(characters[index]) == rule.governing_group
            and mapping[index] is not None
            and spatial_annotations[index] is None
            and text_annotation_roles.get(index) is None
        ),
        None,
    )
    governing_glyph = (
        glyphs[mapping[governing_index]] if governing_index is not None else None
    )
    top_offset = (
        governing_glyph["y_min"]
        if governing_glyph is not None
        else min(glyph["y_min"] for glyph in body_glyphs)
    )
    if governing_glyph is not None and rule.governing_char in ("i", "j"):
        component_tops = [
            component["y_min"]
            for component in governing_glyph["components"]
            if component["y_min"] < top_offset
        ]
        if component_tops:
            top_offset = min(top_offset, *component_tops)
    top_offset = min(top_offset, *(top for top, _ in body_ink_bounds))

    left = min(glyph["x_min"] for glyph in body_glyphs)
    right = max(glyph["x_max"] for glyph in body_glyphs)
    top = origin[1] + top_offset
    raw_bottom = origin[1] + max(
        baseline,
        *(bottom for _, bottom in body_ink_bounds),
    )
    if right <= left or raw_bottom <= top or baseline + origin[1] <= top:
        return None
    rule_box = recalculate_typographic_box(
        float(top),
        float(raw_bottom - top),
        rule,
        dpi,
        baseline_y=float(origin[1] + baseline),
    )
    top = rule_box.box_top
    measured_x_height_top = _measured_x_height_top(eligible_pairs, rule)
    if measured_x_height_top is not None:
        top = float(origin[1] + measured_x_height_top)
    bottom = rule_box.box_bottom
    if bottom <= top:
        return None
    width = right - left
    height = bottom - top
    return {
        "segment_text": token,
        "primary_text": primary_text,
        "typographic_rule": rule.step.value,
        "governing_char": rule.governing_char,
        "governing_group": rule.governing_group.value,
        "has_descender": rule.has_descender,
        "typographic_box_top": float(top),
        "typographic_box_bottom": float(bottom),
        "typographic_height_px": float(height),
        "typographic_height_pt": _points(height, dpi),
        "typographic_height_mm": round(height * 25.4 / dpi, 4),
        "typographic_dpi": dpi,
        "baseline_source": baseline_source,
        "measurement_width_px": float(width),
        "measurement_width_pt": _points(width, dpi),
        "measurement_width_mm": round(width * 25.4 / dpi, 4),
        "measurement_bbox": {
            "x_min": origin[0] + left,
            "y_min": float(top),
            "x_max": origin[0] + right,
            "y_max": float(bottom),
        },
        "excluded_characters": excluded,
    }


def _visual_only_greek_segment(
    token: str,
    glyphs: list[dict[str, Any]],
    origin: tuple[int, int],
    dpi: float,
) -> dict[str, Any] | None:
    if not glyphs:
        return None
    left = min(glyph["x_min"] for glyph in glyphs)
    right = max(glyph["x_max"] for glyph in glyphs)
    top = min(glyph["y_min"] for glyph in glyphs)
    bottom = max(glyph["y_max"] for glyph in glyphs)
    if right <= left or bottom <= top:
        return None
    width = right - left
    return {
        "segment_text": token,
        "primary_text": "",
        "typographic_rule": "excluded",
        "governing_char": None,
        "governing_group": SequenceGroup.SEQ_7.value,
        "has_descender": False,
        "typographic_dpi": dpi,
        "measurement_width_px": float(width),
        "measurement_width_pt": _points(width, dpi),
        "measurement_width_mm": round(width * 25.4 / dpi, 4),
        "measurement_bbox": {
            "x_min": origin[0] + left,
            "y_min": origin[1] + top,
            "x_max": origin[0] + right,
            "y_max": origin[1] + bottom,
        },
        "excluded_characters": [
            {"character": character, "reason": "greek"} for character in token
        ],
        "visual_only": True,
    }


def _is_numeric_token(token: str) -> bool:
    return bool(token) and all(
        character.isdigit() or character == "." for character in token
    )


def _is_word_path_numeric_token(token: str) -> bool:
    return bool(token) and all(
        character.isdigit() or character == "." for character in token
    )


def _is_number_path_token(token: str) -> bool:
    return bool(token) and all(
        character.isdigit() or character == "." for character in token
    )


def _align_word_token(
    token: str, glyphs: list[dict[str, Any]]
) -> tuple[list[int | None], list[str | None]]:
    if not glyphs:
        return [None] * len(token), [None] * len(token)
    return _align_text_glyphs(token, glyphs)


def _align_numeric_token(
    token: str,
    char_indices: list[int],
    glyphs: list[dict[str, Any]],
    global_mapping: list[int | None],
    global_annotations: list[str | None],
    global_alignment_is_complete: bool,
) -> tuple[list[int | None], list[str | None], bool]:
    global_token_mapping = [global_mapping[index] for index in char_indices]
    if (
        global_alignment_is_complete
        and all(glyph_index is not None for glyph_index in global_token_mapping)
        and all(
            left < right
            for left, right in zip(
                global_token_mapping, global_token_mapping[1:]
            )
        )
    ):
        return (
            global_token_mapping,
            [global_annotations[index] for index in char_indices],
            True,
        )
    if not glyphs:
        return [None] * len(token), [None] * len(token), False
    mapping, annotations = _align_numeric_text_glyphs(token, glyphs)
    return mapping, annotations, False


def _word_token_needs_region_fallback(
    characters: list[str],
    text_annotation_roles: dict[int, str],
    mapping: list[int | None],
    spatial_annotations: list[str | None],
    glyphs: list[dict[str, Any]],
    raw_glyphs: list[dict[str, Any]],
) -> bool:
    excluded_groups = {
        SequenceGroup.SEQ_7,
        SequenceGroup.SUPER,
        SequenceGroup.SUB,
        SequenceGroup.OTHER,
    }
    measurable_indices = [
        index
        for index in range(len(characters))
        if classify_char(characters[index]) not in excluded_groups
        and text_annotation_roles.get(index) is None
    ]
    if not measurable_indices:
        return False
    if any(mapping[index] is None for index in measurable_indices):
        return True

    selected_indices = {
        mapping[index]
        for index in measurable_indices
        if mapping[index] is not None
    }
    selected_glyphs = [glyphs[index] for index in selected_indices]
    if not selected_glyphs:
        return True
    selected_left = min(glyph["x_min"] for glyph in selected_glyphs)
    selected_right = max(glyph["x_max"] for glyph in selected_glyphs)
    selected_width = selected_right - selected_left
    selected_height = max(glyph["height"] for glyph in selected_glyphs)
    mapped_glyph_indices = {
        glyph_index for glyph_index in mapping if glyph_index is not None
    }
    if any(
        glyph["height"] >= selected_height * 0.45
        and (glyph["x_min"] < selected_left or glyph["x_max"] > selected_right)
        for glyph_index, glyph in enumerate(glyphs)
        if glyph_index not in mapped_glyph_indices
    ):
        return True
    glyph_vertical_span = (
        max(glyph["y_max"] for glyph in glyphs)
        - min(glyph["y_min"] for glyph in glyphs)
    )
    if (
        glyph_vertical_span > 0
        and selected_height < glyph_vertical_span * 0.45
    ):
        return True
    raw_span = (
        max(glyph["x_max"] for glyph in raw_glyphs)
        - min(glyph["x_min"] for glyph in raw_glyphs)
        if raw_glyphs
        else 0
    )
    return (
        len(raw_glyphs) > len(characters)
        and raw_span > 0
        and selected_width / raw_span < 0.88
    )


def _region_geometry_word_segment(
    crop: np.ndarray,
    text: str,
    token: re.Match[str],
    characters: list[str],
    char_indices: list[int],
    text_annotation_roles: dict[int, str],
    spatial_annotations: list[str | None],
    mapping: list[int | None],
    glyphs: list[dict[str, Any]],
    token_glyphs: list[dict[str, Any]],
    origin: tuple[int, int],
    dpi: float,
) -> dict[str, Any] | None:
    excluded_groups = {
        SequenceGroup.SEQ_7,
        SequenceGroup.SUPER,
        SequenceGroup.SUB,
        SequenceGroup.OTHER,
    }
    primary_indices = [
        index
        for index in char_indices
        if classify_char(characters[index]) not in excluded_groups
        and text_annotation_roles.get(index) is None
        and (
            spatial_annotations[index] is None
            or characters[index].isalpha()
        )
    ]
    primary_text = "".join(characters[index] for index in primary_indices)
    rule = evaluate_token_rule(primary_text)
    if not primary_text or rule.governing_char is None:
        return None

    crop_height, crop_width = crop.shape[:2]
    origin_x, origin_y = origin
    descender_text = any(
        classify_char(character) == SequenceGroup.SEQ_5
        for character in characters
    )
    mapped_body_bottoms = [
        _glyph_ink_vertical_bounds(glyphs[mapping[index]])[1]
        for index in range(len(characters))
        if mapping[index] is not None
        and classify_char(characters[index]) != SequenceGroup.SEQ_5
        and classify_char(characters[index]) not in excluded_groups
        and text_annotation_roles.get(index) is None
        and glyphs[mapping[index]]["height"] >= crop_height * 0.3
    ]
    if not descender_text and mapped_body_bottoms:
        baseline_offset = int(round(float(np.median(mapped_body_bottoms))))
        if not crop_height * 0.45 <= baseline_offset <= crop_height:
            baseline_offset = crop_height
    elif not descender_text:
        baseline_offset = crop_height
    elif mapped_body_bottoms:
        baseline_offset = int(round(float(np.median(mapped_body_bottoms))))
        if not crop_height * 0.45 <= baseline_offset <= crop_height:
            baseline_offset = int(round(crop_height * 0.72))
    else:
        baseline_offset = int(round(crop_height * 0.72))

    weights = []
    for character in text:
        if character.isspace():
            weight = 0.42
        elif character in _TYPOGRAPHIC_TOKEN_DELIMITERS:
            weight = 0.35
        elif character in "ilI.,'":
            weight = 0.3
        elif character in "mwMW":
            weight = 0.85
        elif character.isupper():
            weight = 0.68
        else:
            weight = 0.54
        weights.append(weight)
    total_weight = sum(weights)
    if total_weight <= 0:
        return None

    glyph_vertical_span = (
        max(glyph["y_max"] for glyph in token_glyphs)
        - min(glyph["y_min"] for glyph in token_glyphs)
        if token_glyphs
        else 0
    )
    use_token_glyph_bounds = (
        bool(token_glyphs)
        and len(token_glyphs) >= len(token.group()) * 0.7
        and max(glyph["height"] for glyph in token_glyphs)
        >= glyph_vertical_span * 0.45
    )
    if use_token_glyph_bounds:
        left = min(glyph["x_min"] for glyph in token_glyphs)
        right = max(glyph["x_max"] for glyph in token_glyphs)
    else:
        raw_positions = [
            index
            for index, character in enumerate(text)
            if not character.isspace()
        ]
        selected_positions = [raw_positions[index] for index in primary_indices]
        left_weight = sum(weights[: min(selected_positions)])
        right_weight = sum(weights[: max(selected_positions) + 1])
        left = max(
            0,
            min(crop_width - 1, int(crop_width * left_weight / total_weight)),
        )
        right = max(
            left + 1,
            min(
                crop_width,
                int(np.ceil(crop_width * right_weight / total_weight)),
            ),
        )
    box = recalculate_typographic_box(
        float(origin_y),
        float(max(1, baseline_offset)),
        rule,
        dpi,
        baseline_y=float(origin_y + baseline_offset),
    )
    top, bottom = box.box_top, box.box_bottom
    mapped_pairs = [
        (characters[index], glyphs[mapping[index]])
        for index in char_indices
        if mapping[index] is not None
        and classify_char(characters[index]) not in excluded_groups
        and text_annotation_roles.get(index) is None
    ]
    measured_x_height_top = _measured_x_height_top(mapped_pairs, rule)
    if measured_x_height_top is not None:
        top = float(origin_y + measured_x_height_top)
    if bottom <= top or right <= left:
        return None
    width = right - left
    height = bottom - top
    excluded = []
    for index in char_indices:
        character = characters[index]
        group = classify_char(character)
        if (
            group in excluded_groups
            or text_annotation_roles.get(index) is not None
            or (
                spatial_annotations[index] is not None
                and not character.isalpha()
            )
        ):
            reason = text_annotation_roles.get(index) or (
                spatial_annotations[index]
                if not character.isalpha()
                else None
            ) or (
                "greek"
                if group == SequenceGroup.SEQ_7
                else "superscript"
                if group == SequenceGroup.SUPER
                else "subscript"
                if group == SequenceGroup.SUB
                else "special"
            )
            excluded.append({"character": character, "reason": reason})

    return {
        "_token_start": token.start(),
        "segment_text": token.group(),
        "primary_text": primary_text,
        "typographic_rule": rule.step.value,
        "governing_char": rule.governing_char,
        "governing_group": rule.governing_group.value,
        "has_descender": rule.has_descender,
        "typographic_box_top": float(top),
        "typographic_box_bottom": float(bottom),
        "typographic_height_px": float(height),
        "typographic_height_pt": _points(height, dpi),
        "typographic_height_mm": round(height * 25.4 / dpi, 4),
        "typographic_dpi": dpi,
        "baseline_source": "ocr_region_geometry",
        "measurement_width_px": float(width),
        "measurement_width_pt": _points(width, dpi),
        "measurement_width_mm": round(width * 25.4 / dpi, 4),
        "measurement_bbox": {
            "x_min": origin_x + left,
            "y_min": float(top),
            "x_max": origin_x + right,
            "y_max": float(bottom),
        },
        "excluded_characters": excluded,
    }


def _word_typographic_segments(
    crop: np.ndarray,
    text: str,
    origin: tuple[int, int],
    dpi: float,
) -> list[dict[str, Any]] | None:
    tokens = list(_WORD_PATH_TOKEN_RE.finditer(text))
    if not tokens:
        return []
    characters = [character for character in text if not character.isspace()]
    text_annotation_roles = _format_annotation_roles(
        characters, boundaries=_text_space_boundaries(text)
    )
    token_characters: list[list[int]] = []
    character_offset = 0
    for token in tokens:
        token_length = len(token.group())
        token_characters.append(
            list(range(character_offset, character_offset + token_length))
        )
        character_offset += token_length
    all_token_characters = list(zip(tokens, token_characters))
    glyph_alignment_token_indices = [
        token_index
        for token_index, (token, _) in enumerate(all_token_characters)
        if token.group() not in _TYPOGRAPHIC_DASH_DELIMITERS
    ]
    glyph_alignment_tokens = [
        all_token_characters[token_index]
        for token_index in glyph_alignment_token_indices
    ]
    word_alignment_tokens = [
        (token_index, token, char_indices)
        for token_index, (token, char_indices) in enumerate(all_token_characters)
        if not _is_word_path_numeric_token(token.group())
    ]
    word_glyphs = _glyph_groups(crop, text) if word_alignment_tokens else []
    typical_height = (
        float(np.median([glyph["height"] for glyph in word_glyphs]))
        if word_glyphs
        else 0.0
    )
    filtered_word_glyphs = [
        index
        for index, glyph in enumerate(word_glyphs)
        if not (
            glyph["height"] <= max(1.0, typical_height * 0.35)
            and glyph["x_max"] - glyph["x_min"] >= glyph["height"] * 1.5
        )
    ]
    filtered_word_glyphs = [
        word_glyphs[index] for index in filtered_word_glyphs
    ]
    word_global_annotations = [None] * len(characters)
    if filtered_word_glyphs:
        _, word_global_annotations = _align_text_glyphs(
            text, filtered_word_glyphs
        )
    word_token_glyph_groups: dict[int, list[dict[str, Any]]] | None = None
    if glyph_alignment_tokens and filtered_word_glyphs:
        chunks = list(re.finditer(r"\S+", text))
        token_indices_by_chunk = [
            [
                token_index
                for token_index in glyph_alignment_token_indices
                if chunks[chunk_index].start() <= tokens[token_index].start()
                and tokens[token_index].end() <= chunks[chunk_index].end()
            ]
            for chunk_index in range(len(chunks))
        ]
        if all(token_indices_by_chunk):
            chunk_groups = _split_glyph_groups_by_tokens(
                filtered_word_glyphs,
                [
                    sum(len(tokens[token_index].group()) for token_index in indices)
                    for indices in token_indices_by_chunk
                ],
            )
            if chunk_groups is not None:
                word_token_glyph_groups = {}
                for token_indices, chunk_glyphs in zip(
                    token_indices_by_chunk, chunk_groups
                ):
                    token_groups = _split_glyph_groups_by_tokens(
                        chunk_glyphs,
                        [
                            len(tokens[token_index].group())
                            for token_index in token_indices
                        ],
                    )
                    if token_groups is None:
                        word_token_glyph_groups = None
                        break
                    word_token_glyph_groups.update(
                        zip(token_indices, token_groups)
                    )

        if word_token_glyph_groups is None:
            legacy_groups = _split_glyph_groups_by_tokens(
                filtered_word_glyphs,
                [len(token.group()) for token, _ in glyph_alignment_tokens],
            )
            if legacy_groups is not None:
                word_token_glyph_groups = dict(
                    zip(glyph_alignment_token_indices, legacy_groups)
                )
    word_mapping: list[int | None] = [None] * len(characters)
    word_annotations: list[str | None] = [None] * len(characters)
    word_token_mappings: dict[
        int, tuple[list[int | None], list[str | None]]
    ] = {}
    word_groups_by_token_index: dict[int, list[dict[str, Any]]] = {}
    raw_word_groups_by_token_index: dict[
        int, list[dict[str, Any]]
    ] = {}
    word_glyph_indices = {
        id(glyph): index for index, glyph in enumerate(word_glyphs)
    }

    if word_token_glyph_groups is not None:
        word_groups_by_token_index = word_token_glyph_groups
        raw_word_groups_by_token_index = {
            token_index: list(glyphs)
            for token_index, glyphs in word_groups_by_token_index.items()
        }
        for token_index, token, char_indices in word_alignment_tokens:
            token_glyphs = word_groups_by_token_index.get(token_index, [])
            if token.group() in _TYPOGRAPHIC_TOKEN_DELIMITERS:
                continue
            token_glyphs = _merge_text_glyph_fragments(
                token_glyphs, token.group()
            )
            word_groups_by_token_index[token_index] = token_glyphs
            for glyph in token_glyphs:
                if id(glyph) not in word_glyph_indices:
                    word_glyph_indices[id(glyph)] = len(word_glyphs)
                    word_glyphs.append(glyph)
            token_mapping, token_annotations = _align_word_token(
                token.group(), token_glyphs
            )
            word_token_mappings[token_index] = (
                token_mapping,
                token_annotations,
            )
            for local_index, char_index in enumerate(char_indices):
                local_glyph_index = token_mapping[local_index]
                word_mapping[char_index] = (
                    word_glyph_indices[id(token_glyphs[local_glyph_index])]
                    if local_glyph_index is not None
                    else None
                )
                word_annotations[char_index] = token_annotations[local_index]

    excluded_groups = {
        SequenceGroup.SEQ_7,
        SequenceGroup.SUPER,
        SequenceGroup.SUB,
        SequenceGroup.OTHER,
    }
    results: list[dict[str, Any]] = []
    result_token_indices: list[int] = []
    origin_x, origin_y = origin
    for token_index, (token, char_indices) in enumerate(
        zip(tokens, token_characters)
    ):
        if _is_word_path_numeric_token(token.group()):
            continue
        mapping = word_mapping
        spatial_annotations = word_annotations
        token_characters_local = list(token.group())
        local_text_roles = {
            local_index: text_annotation_roles[char_index]
            for local_index, char_index in enumerate(char_indices)
            if char_index in text_annotation_roles
        }
        local_mapping, local_annotations = word_token_mappings.get(
            token_index,
            ([None] * len(char_indices), [None] * len(char_indices)),
        )
        token_glyphs = word_groups_by_token_index.get(token_index, [])
        raw_token_glyphs = raw_word_groups_by_token_index.get(token_index, [])
        if _word_token_needs_region_fallback(
            token_characters_local,
            local_text_roles,
            local_mapping,
            local_annotations,
            token_glyphs,
            raw_token_glyphs,
        ):
            fallback = _region_geometry_word_segment(
                crop,
                text,
                token,
                characters,
                char_indices,
                text_annotation_roles,
                spatial_annotations,
                mapping,
                word_glyphs,
                raw_token_glyphs,
                origin,
                dpi,
            )
            if fallback is not None:
                results.append(fallback)
                result_token_indices.append(token_index)
            continue
        selected: list[tuple[str, dict[str, Any], int]] = []
        excluded: list[dict[str, str]] = []
        alignment_failed = False
        for char_index in char_indices:
            character = characters[char_index]
            group = classify_char(character)
            glyph_index = mapping[char_index]
            spatial_annotation = spatial_annotations[char_index]
            text_annotation = text_annotation_roles.get(char_index)
            if (
                char_index == char_indices[0]
                and group in (SequenceGroup.SEQ_1, SequenceGroup.SEQ_2)
                and text_annotation is None
            ):
                spatial_annotation = None
            # Also clear spatial subscript labels from capitals anywhere in the
            # token: a SEQ_1/SEQ_2 character cannot be a stoichiometric
            # subscript, so drop any geometry-derived subscript tag on them.
            if (
                group in (SequenceGroup.SEQ_1, SequenceGroup.SEQ_2)
                and spatial_annotation == "subscript"
                and text_annotation is None
            ):
                spatial_annotation = None
            if (
                group in excluded_groups
                or spatial_annotation is not None
                or text_annotation is not None
            ):
                annotation_type = (
                    "greek"
                    if text_annotation == "greek_compound"
                    else text_annotation
                ) or spatial_annotation or (
                    "greek"
                    if group == SequenceGroup.SEQ_7
                    else "superscript"
                    if group == SequenceGroup.SUPER
                    else "subscript"
                    if group == SequenceGroup.SUB
                    else "special"
                )
                excluded.append(
                    {"character": character, "reason": annotation_type}
                )
                continue
            if glyph_index is None:
                alignment_failed = True
                break
            selected.append((character, word_glyphs[glyph_index], char_index))

        if alignment_failed:
            token_characters_local = [
                character for character in token.group() if not character.isspace()
            ]
            fallback = _fallback_segment_from_geometry(
                token.group(),
                list(range(len(token_characters_local))),
                token_characters_local,
                _format_annotation_roles(token_characters_local),
                [mapping[index] for index in char_indices],
                [spatial_annotations[index] for index in char_indices],
                word_glyphs,
                origin,
                dpi,
            )
            if fallback is not None:
                fallback["_token_start"] = token.start()
                results.append(fallback)
                result_token_indices.append(token_index)
            continue

        primary_text = "".join(character for character, _, _ in selected)
        if not primary_text:
            if excluded and (
                token.group() in ("_", "^", "{", "}")
            ) and result_token_indices:
                previous_result_token = result_token_indices[-1]
                is_contiguous_annotation = all(
                    tokens[index].end() == tokens[index + 1].start()
                    for index in range(previous_result_token, token_index)
                ) and all(
                    tokens[index].group() in ("_", "^", "{", "}")
                    for index in range(previous_result_token + 1, token_index)
                )
                if is_contiguous_annotation:
                    results[-1]["excluded_characters"].extend(excluded)
            is_hyphen_adjacent_greek = (
                bool(token.group())
                and all(
                    classify_char(character) == SequenceGroup.SEQ_7
                    for character in token.group()
                )
                and (
                    (token.start() > 0 and text[token.start() - 1] == "-")
                    or (token.end() < len(text) and text[token.end()] == "-")
                )
            )
            if is_hyphen_adjacent_greek:
                visual_segment = _visual_only_greek_segment(
                    token.group(), token_glyphs, origin, dpi
                )
                if visual_segment is not None:
                    visual_segment["_token_start"] = token.start()
                    results.append(visual_segment)
                    result_token_indices.append(token_index)
                    result_token_indices.append(token_index)
            continue
        rule = evaluate_token_rule(primary_text)
        if rule.governing_char is None:
            continue
        governing = next(
            (
                glyph
                for character, glyph, _ in selected
                if character == rule.governing_char
                and classify_char(character) == rule.governing_group
            ),
            None,
        )
        if governing is None:
            return None

        baseline_offset, baseline_source = _typographic_token_baseline(
            [(character, glyph) for character, glyph, _ in selected],
            rule.governing_char,
        )

        governing_character = next(
            character
            for character, glyph, _ in selected
            if glyph is governing
        )
        selected_ink_bounds = [
            _glyph_ink_vertical_bounds(glyph)
            for _, glyph, _ in selected
        ]
        top_offset = governing["y_min"]
        if (
            governing_character in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            and governing["height"]
            < max(glyph["height"] for _, glyph, _ in selected) * 0.75
        ):
            capital_groups = [
                glyph
                for _, glyph, _ in selected
                if glyph["height"]
                >= max(item[1]["height"] for item in selected) * 0.75
            ]
            if capital_groups:
                top_offset = min(glyph["y_min"] for glyph in capital_groups)
        if governing_character in ("i", "j"):
            top_offset = min(
                [
                    top_offset,
                    *(
                        component["y_min"]
                        for component in governing["components"]
                        if component["y_min"] < top_offset
                    ),
                ]
            )
        top_offset = min(top_offset, *(top for top, _ in selected_ink_bounds))
        left = min(glyph["x_min"] for _, glyph, _ in selected)
        right = max(glyph["x_max"] for _, glyph, _ in selected)
        raw_bottom_offset = max(
            baseline_offset,
            *(bottom for _, bottom in selected_ink_bounds),
        )
        rule_box = recalculate_typographic_box(
            origin_y + top_offset,
            float(raw_bottom_offset - top_offset),
            rule,
            dpi,
            baseline_y=origin_y + baseline_offset,
        )
        top = rule_box.box_top
        measured_x_height_top = _measured_x_height_top(
            [(character, glyph) for character, glyph, _ in selected],
            rule,
        )
        if measured_x_height_top is not None:
            top = float(origin_y + measured_x_height_top)
        bottom = rule_box.box_bottom
        if bottom <= top or right <= left:
            return None
        width = right - left
        height = bottom - top
        results.append(
            {
                "_token_start": token.start(),
                "segment_text": token.group(),
                "primary_text": primary_text,
                "typographic_rule": rule.step.value,
                "governing_char": rule.governing_char,
                "governing_group": rule.governing_group.value,
                "has_descender": rule.has_descender,
                "typographic_box_top": float(top),
                "typographic_box_bottom": float(bottom),
                "typographic_height_px": float(height),
                "typographic_height_pt": _points(height, dpi),
                "typographic_height_mm": round(height * 25.4 / dpi, 4),
                "typographic_dpi": dpi,
                "baseline_source": baseline_source,
                "measurement_width_px": float(width),
                "measurement_width_pt": _points(width, dpi),
                "measurement_width_mm": round(width * 25.4 / dpi, 4),
                "measurement_bbox": {
                    "x_min": origin_x + left,
                    "y_min": float(top),
                    "x_max": origin_x + right,
                    "y_max": float(
                        max(
                            bottom,
                            *(
                                origin_y + ink_bottom
                                for _, ink_bottom in selected_ink_bounds
                            ),
                        )
                    ),
                },
                "excluded_characters": excluded,
            }
        )
        result_token_indices.append(token_index)

    for result, token_index in zip(results, result_token_indices):
        previous_token_index = token_index
        next_token_index = token_index + 1
        while next_token_index < len(tokens):
            previous_token = tokens[previous_token_index]
            next_token = tokens[next_token_index]
            if previous_token.end() != next_token.start():
                break
            if next_token.group() in ("_", "^", "{", "}"):
                previous_token_index = next_token_index
                next_token_index += 1
                continue
            if next_token.group() in (")", "]", "}"):
                previous_token_index = next_token_index
                next_token_index += 1
                continue
            if next_token.group() and all(
                classify_char(character) == SequenceGroup.SUB
                for character in next_token.group()
            ):
                result["excluded_characters"].extend(
                    {
                        "character": character,
                        "reason": "subscript",
                    }
                    for character in next_token.group()
                )
                break
            if _is_word_path_numeric_token(next_token.group()):
                for character_index in token_characters[next_token_index]:
                    if (
                        characters[character_index].isdigit()
                        and (
                            text_annotation_roles.get(character_index)
                            == "subscript"
                            or word_global_annotations[character_index]
                            == "subscript"
                        )
                    ):
                        result["excluded_characters"].append(
                            {
                                "character": characters[character_index],
                                "reason": "subscript",
                            }
                        )
                break
            break

    previous_box_right: float | None = None
    for result, token_index in zip(results, result_token_indices):
        box = result["measurement_bbox"]
        if box is None:
            continue
        token = tokens[token_index]
        left_padding = max(
            2,
            int(np.ceil((box["y_max"] - box["y_min"]) * 0.08)),
        )
        right_padding = (
            0
            if token.end() < len(text) and text[token.end()].isspace()
            else 1
        )
        if token.start() and text[token.start() - 1] in _TYPOGRAPHIC_TOKEN_DELIMITERS:
            left_padding = 0
        if token.end() < len(text) and text[token.end()] in _TYPOGRAPHIC_TOKEN_DELIMITERS:
            right_padding = 0
        if token_index > 0 and tokens[token_index - 1].end() == token.start():
            left_padding = 0
        if (
            token_index + 1 < len(tokens)
            and token.end() == tokens[token_index + 1].start()
        ):
            right_padding = 0
        if previous_box_right is not None and left_padding:
            left_gap = box["x_min"] - previous_box_right
            left_padding = min(left_padding, max(0, (left_gap - 1) // 2))
        box["x_min"] = max(origin_x, box["x_min"] - left_padding)
        box["x_max"] = min(
            origin_x + crop.shape[1], box["x_max"] + right_padding
        )
        previous_box_right = box["x_max"]
        width = box["x_max"] - box["x_min"]
        result["measurement_width_px"] = float(width)
        result["measurement_width_pt"] = _points(width, dpi)
        result["measurement_width_mm"] = round(width * 25.4 / dpi, 4)
    return results


def _numeric_box_segment(
    token: str,
    primary_text: str,
    selected: list[tuple[str, dict[str, Any], int]],
    excluded: list[dict[str, str]],
    origin: tuple[int, int],
    dpi: float,
) -> dict[str, Any] | None:
    if not selected:
        return None
    glyphs = [glyph for _, glyph, _ in selected]
    top = min(glyph["y_min"] for glyph in glyphs)
    maximum_height = max(glyph["height"] for glyph in glyphs)
    body_glyphs = [
        glyph for glyph in glyphs if glyph["height"] >= maximum_height * 0.75
    ]
    baseline_source = "character_geometry"
    if body_glyphs:
        bottoms, counts = np.unique(
            [glyph["y_max"] for glyph in body_glyphs], return_counts=True
        )
        baseline = int(bottoms[counts == counts.max()].max())
    else:
        baseline = int(round(top + maximum_height * 0.72))
        baseline_source = "estimated"
    bottom = max(
        baseline,
        *(component["y_max"] for glyph in glyphs for component in glyph["components"]),
    )
    left = min(glyph["x_min"] for glyph in glyphs)
    right = max(glyph["x_max"] for glyph in glyphs)
    if bottom <= top or right <= left:
        return None

    width = right - left
    height = bottom - top
    origin_x, origin_y = origin
    return {
        "segment_text": token,
        "primary_text": primary_text,
        "typographic_rule": "numeric",
        "governing_char": primary_text[0],
        "governing_group": "NUMERIC",
        "has_descender": False,
        "typographic_box_top": float(origin_y + top),
        "typographic_box_bottom": float(origin_y + bottom),
        "typographic_height_px": float(height),
        "typographic_height_pt": _points(height, dpi),
        "typographic_height_mm": round(height * 25.4 / dpi, 4),
        "typographic_dpi": dpi,
        "baseline_source": baseline_source,
        "measurement_width_px": float(width),
        "measurement_width_pt": _points(width, dpi),
        "measurement_width_mm": round(width * 25.4 / dpi, 4),
        "measurement_bbox": {
            "x_min": origin_x + left,
            "y_min": float(origin_y + top),
            "x_max": origin_x + right,
            "y_max": float(origin_y + bottom),
        },
        "excluded_characters": excluded,
    }


def _numeric_typographic_segments(
    crop: np.ndarray,
    text: str,
    origin: tuple[int, int],
    dpi: float,
) -> list[dict[str, Any]]:
    tokens = list(_NUMERIC_PATH_TOKEN_RE.finditer(text))
    if not tokens:
        return []
    characters = [character for character in text if not character.isspace()]
    token_characters: list[list[int]] = []
    character_offset = 0
    for token in tokens:
        token_characters.append(
            list(range(character_offset, character_offset + len(token.group())))
        )
        character_offset += len(token.group())
    alignment_indices = [
        index
        for index, token in enumerate(tokens)
        if token.group() not in _NUMERIC_PATH_DASHES
    ]
    glyphs = _numeric_glyph_groups(crop, text)
    if not glyphs:
        return []

    token_groups = _split_numeric_glyph_groups_by_tokens(
        glyphs,
        [len(tokens[index].group()) for index in alignment_indices],
    )
    if token_groups is None:
        return []
    groups_by_token_index = dict(zip(alignment_indices, token_groups))
    global_mapping, global_annotations = _align_numeric_text_glyphs(text, glyphs)
    global_alignment_is_usable = all(
        global_mapping[index] is not None
        for token_index, token in enumerate(tokens)
        if _is_number_path_token(token.group())
        for index in token_characters[token_index]
    )
    annotations_by_character = _numeric_annotation_roles(characters)
    mapping: list[int | None] = [None] * len(characters)
    annotations: list[str | None] = [None] * len(characters)
    glyph_indices = {id(glyph): index for index, glyph in enumerate(glyphs)}

    for token_index, (token, char_indices) in enumerate(
        zip(tokens, token_characters)
    ):
        if not _is_number_path_token(token.group()):
            continue
        token_glyphs = groups_by_token_index.get(token_index, [])
        if global_alignment_is_usable:
            local_mapping = [global_mapping[index] for index in char_indices]
            local_annotations = [
                global_annotations[index] for index in char_indices
            ]
            mapping_is_global = True
        else:
            local_mapping, local_annotations = _align_numeric_text_glyphs(
                token.group(), token_glyphs
            )
            mapping_is_global = False
        for local_index, character_index in enumerate(char_indices):
            local_glyph_index = local_mapping[local_index]
            mapping[character_index] = (
                local_glyph_index
                if mapping_is_global
                else glyph_indices[id(token_glyphs[local_glyph_index])]
                if local_glyph_index is not None
                else None
            )
            annotations[character_index] = local_annotations[local_index]

    results: list[dict[str, Any]] = []
    result_token_indices: list[int] = []
    for token_index, (token, char_indices) in enumerate(
        zip(tokens, token_characters)
    ):
        if not _is_number_path_token(token.group()):
            continue
        spatial_annotations = [annotations[index] for index in char_indices]
        exponent_indices: set[int] = set()
        if "." not in token.group():
            suffix_start = len(char_indices)
            while suffix_start > 0 and spatial_annotations[suffix_start - 1] == "superscript":
                suffix_start -= 1
            if 0 < suffix_start < len(char_indices):
                exponent_indices = set(char_indices[suffix_start:])

        subscript_indices: set[int] = set()
        if token_index > 0 and tokens[token_index - 1].end() == token.start():
            previous_text = tokens[token_index - 1].group()
            if (
                previous_text not in _NUMERIC_PATH_TOKEN_DELIMITERS
                and not _is_number_path_token(previous_text)
            ):
                previous_glyphs = groups_by_token_index.get(token_index - 1, [])
                number_glyphs = [
                    glyphs[mapping[index]]
                    for index in char_indices
                    if characters[index].isdigit() and mapping[index] is not None
                ]
                if previous_glyphs and number_glyphs:
                    previous_height = float(
                        np.median([glyph["height"] for glyph in previous_glyphs])
                    )
                    previous_baseline = float(
                        np.median([glyph["y_max"] for glyph in previous_glyphs])
                    )
                    number_height = float(
                        np.median([glyph["height"] for glyph in number_glyphs])
                    )
                    number_top = min(glyph["y_min"] for glyph in number_glyphs)
                    number_bottom = max(glyph["y_max"] for glyph in number_glyphs)
                    if (
                        number_height < previous_height * 0.9
                        and number_top >= previous_baseline - previous_height * 0.45
                        and number_bottom >= previous_baseline - previous_height * 0.05
                    ):
                        subscript_indices = {
                            index
                            for index in char_indices
                            if characters[index].isdigit()
                        }

        selected: list[tuple[str, dict[str, Any], int]] = []
        annotation_selected: list[
            tuple[str, str, dict[str, Any], int]
        ] = []
        primary_characters: list[str] = []
        excluded: list[dict[str, str]] = []
        for local_index, character_index in enumerate(char_indices):
            character = characters[character_index]
            role = annotations_by_character.get(character_index)
            spatial_role = annotations[character_index]
            if character in "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾":
                role = role or "superscript"
            elif character in "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎":
                role = role or "subscript"
            if character_index in subscript_indices:
                spatial_role = "subscript"
            if (
                character_index not in exponent_indices
                and character_index not in subscript_indices
                and spatial_role == "superscript"
            ):
                spatial_role = None
            reason = role if role not in (None, "special") else spatial_role
            if reason is not None:
                excluded.append({"character": character, "reason": reason})
                glyph_index = mapping[character_index]
                if reason == "superscript" and glyph_index is not None:
                    annotation_selected.append(
                        (
                            character,
                            reason,
                            glyphs[glyph_index],
                            character_index,
                        )
                    )
                continue
            glyph_index = mapping[character_index]
            if glyph_index is None:
                if character == ".":
                    primary_characters.append(character)
                continue
            selected.append((character, glyphs[glyph_index], character_index))
            primary_characters.append(character)

        primary_text = "".join(primary_characters)
        if not primary_text:
            if excluded and result_token_indices:
                previous_index = result_token_indices[-1]
                if (
                    tokens[previous_index].end() == token.start()
                    and _is_number_path_token(tokens[previous_index].group())
                ):
                    results[-1]["excluded_characters"].extend(excluded)
        else:
            segment = _numeric_box_segment(
                primary_text if annotation_selected else token.group(),
                primary_text,
                selected,
                excluded,
                origin,
                dpi,
            )
            if segment is not None:
                segment["_token_start"] = token.start()
                if annotation_selected:
                    segment["_has_inline_annotation"] = True
                results.append(segment)
                result_token_indices.append(token_index)

        annotation_groups: list[
            tuple[str, list[tuple[str, dict[str, Any], int]]]
        ] = []
        for character, role, glyph, character_index in annotation_selected:
            if (
                annotation_groups
                and annotation_groups[-1][0] == role
                and annotation_groups[-1][1][-1][2] + 1 == character_index
            ):
                annotation_groups[-1][1].append(
                    (character, glyph, character_index)
                )
            else:
                annotation_groups.append(
                    (role, [(character, glyph, character_index)])
                )
        for role, annotation_glyphs in annotation_groups:
            annotation_text = "".join(
                character for character, _, _ in annotation_glyphs
            )
            segment = _numeric_box_segment(
                annotation_text,
                annotation_text,
                [
                    (character, glyph, character_index)
                    for character, glyph, character_index in annotation_glyphs
                ],
                [],
                origin,
                dpi,
            )
            if segment is not None:
                segment["annotation_role"] = role
                segment["_token_start"] = token.start()
                results.append(segment)
                result_token_indices.append(token_index)

    for result, token_index in zip(results, result_token_indices):
        box = result["measurement_bbox"]
        token = tokens[token_index]
        box_height = max(1.0, box["y_max"] - box["y_min"])
        horizontal_margin = max(1, int(np.ceil(box_height * 0.08)))
        vertical_margin = max(1, int(np.ceil(box_height * 0.05)))
        has_inline_annotation = result.pop("_has_inline_annotation", False)
        if result.get("annotation_role") is not None:
            left_padding = right_padding = 0
        else:
            left_padding = right_padding = horizontal_margin
        if has_inline_annotation:
            right_padding = 0
        if token.start() and text[token.start() - 1] in _NUMERIC_PATH_TOKEN_DELIMITERS:
            left_padding = 0
        if token.end() < len(text) and text[token.end()] in _NUMERIC_PATH_TOKEN_DELIMITERS:
            right_padding = 0
        if token_index > 0 and tokens[token_index - 1].end() == token.start():
            left_padding = 0
        if token_index + 1 < len(tokens) and token.end() == tokens[token_index + 1].start():
            right_padding = 0
        left_neighbors = [
            origin[0] + glyph["x_max"]
            for glyph in glyphs
            if origin[0] + glyph["x_max"] <= box["x_min"]
        ]
        right_neighbors = [
            origin[0] + glyph["x_min"]
            for glyph in glyphs
            if origin[0] + glyph["x_min"] >= box["x_max"]
        ]
        if left_neighbors:
            left_gap = box["x_min"] - max(left_neighbors)
            left_padding = min(left_padding, max(0, (left_gap - 1) // 2))
        else:
            left_padding = min(left_padding, max(0, box["x_min"] - origin[0]))
        if right_neighbors:
            right_gap = min(right_neighbors) - box["x_max"]
            right_padding = min(right_padding, max(0, (right_gap - 1) // 2))
        else:
            right_padding = min(
                right_padding,
                max(0, origin[0] + crop.shape[1] - box["x_max"]),
            )
        box["x_min"] = max(origin[0], box["x_min"] - left_padding)
        box["x_max"] = min(origin[0] + crop.shape[1], box["x_max"] + right_padding)
        box["y_min"] = max(origin[1], box["y_min"] - vertical_margin)
        box["y_max"] = min(
            origin[1] + crop.shape[0], box["y_max"] + vertical_margin
        )
        width = box["x_max"] - box["x_min"]
        result["measurement_width_px"] = float(width)
        result["measurement_width_pt"] = _points(width, dpi)
        result["measurement_width_mm"] = round(width * 25.4 / dpi, 4)
    return results


def _numeric_footnote_segments(
    crop: np.ndarray,
    text: str,
    origin: tuple[int, int],
    dpi: float,
) -> list[dict[str, Any]] | None:
    compact_text = "".join(character for character in text if not character.isspace())
    match = re.fullmatch(r"([0-9])([a-z])", compact_text)
    if match is None:
        return None

    glyphs = _numeric_glyph_groups(crop)
    if len(glyphs) < 2:
        return None

    base_groups = glyphs[:-1]
    marker = glyphs[-1]

    base_glyph = {
        "x_min": min(group["x_min"] for group in base_groups),
        "x_max": max(group["x_max"] for group in base_groups),
        "y_min": min(group["y_min"] for group in base_groups),
        "y_max": max(group["y_max"] for group in base_groups),
        "height": max(group["y_max"] for group in base_groups)
        - min(group["y_min"] for group in base_groups),
        "area": sum(group.get("area", 0) for group in base_groups),
        "components": [
            component
            for group in base_groups
            for component in group.get("components", [])
        ],
    }
    base_height = max(1, base_glyph["height"])
    base_width = base_glyph["x_max"] - base_glyph["x_min"]
    marker_width = marker["x_max"] - marker["x_min"]
    horizontal_gap = marker["x_min"] - base_glyph["x_max"]
    if (
        horizontal_gap < 0
        or horizontal_gap > base_height * 0.4
        or marker["y_min"] >= base_glyph["y_min"]
        or marker["y_max"]
        > base_glyph["y_max"] + max(2, base_height * 0.2)
        or not base_width * 0.4 <= marker_width <= base_width * 1.3
    ):
        return None

    base_segment = _numeric_box_segment(
        match.group(1),
        match.group(1),
        [(match.group(1), base_glyph, 0)],
        [],
        origin,
        dpi,
    )
    if base_segment is None:
        return None

    base_segment["segment_text"] = match.group(1)
    box = base_segment["measurement_bbox"]
    horizontal_padding = max(1, int(np.ceil(base_height * 0.08)))
    vertical_padding = max(1, int(np.ceil(base_height * 0.05)))
    box["x_min"] = max(0, box["x_min"] - horizontal_padding)
    box["x_max"] = min(
        origin[0] + marker["x_min"],
        box["x_max"] + horizontal_padding,
    )
    box["y_min"] = max(0, box["y_min"] - vertical_padding)
    box["y_max"] += vertical_padding
    width = box["x_max"] - box["x_min"]
    base_segment["measurement_width_px"] = float(width)
    base_segment["measurement_width_pt"] = _points(width, dpi)
    base_segment["measurement_width_mm"] = round(width * 25.4 / dpi, 4)
    base_segment["excluded_characters"] = [
        {"character": match.group(2), "reason": "superscript"}
    ]
    return [base_segment]


def _typographic_segments(
    crop: np.ndarray,
    text: str,
    origin: tuple[int, int],
    dpi: float,
) -> list[dict[str, Any]] | None:
    footnote_segments = _numeric_footnote_segments(crop, text, origin, dpi)
    if footnote_segments is not None:
        return footnote_segments

    word_segments = _word_typographic_segments(crop, text, origin, dpi)
    number_segments = _numeric_typographic_segments(crop, text, origin, dpi)
    if word_segments is None:
        return None
    segments = [*word_segments, *number_segments]
    segments.sort(key=lambda segment: segment.pop("_token_start", 0))
    return segments


_CHEMICAL_ELEMENT_SYMBOLS = frozenset(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I "
    "Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt "
    "Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr "
    "Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)
_CHEMICAL_MODIFIER_TRANSLATION = str.maketrans(
    "⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉",
    "01234567890123456789",
)


def _normalized_chemical_structure_label(
    text: str,
) -> tuple[str, tuple[str, ...]] | None:
    if any(character.isspace() for character in text.strip()):
        return None
    label = text.strip().replace("\u3001", ".")
    if label == "\u00f6":
        label = "O"
    if label.endswith("."):
        label = label[:-1]
    normalized = "".join(
        character
        for character in label.translate(_CHEMICAL_MODIFIER_TRANSLATION)
        if character not in "_{}^"
    )
    if not normalized or len(normalized) > 8:
        return None

    symbols = []
    position = 0
    while position < len(normalized) and normalized[position].isdigit():
        position += 1
    if position == len(normalized):
        return None
    while position < len(normalized):
        if normalized.startswith("Ph", position):
            symbol = "Ph"
            position += 2
        elif normalized[position] in "RX":
            symbol = normalized[position]
            position += 1
        elif normalized[position].isupper():
            end = position + 1
            if end < len(normalized) and normalized[end].islower():
                end += 1
            symbol = normalized[position:end]
            has_numeric_suffix = any(
                character.isdigit() for character in normalized[end:]
            )
            if (
                symbol not in _CHEMICAL_ELEMENT_SYMBOLS
                and not (len(symbol) == 1 and has_numeric_suffix)
            ):
                return None
            position = end
        else:
            return None
        symbols.append(symbol)
        while position < len(normalized) and normalized[position].isdigit():
            position += 1

    return normalized, tuple(symbols)


def _chemical_structure_pixel_glyphs(
    crop: np.ndarray,
    *,
    include_small: bool = False,
) -> list[dict[str, int]]:
    gray = _gray_uint8(crop)
    if min(gray.shape) < 3:
        return []
    threshold, _ = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    polarity = (
        cv2.THRESH_BINARY_INV
        if float(np.median(gray)) >= threshold
        else cv2.THRESH_BINARY
    )
    _, mask = cv2.threshold(gray, threshold, 255, polarity)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8, ltype=cv2.CV_32S
    )
    components = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if area < 3 or width < 2 or height < 2:
            continue
        components.append(
            {
                "x_min": x,
                "x_max": x + width,
                "y_min": y,
                "y_max": y + height,
                "height": height,
                "area": area,
            }
        )
    if not components:
        return []
    maximum_height = max(component["height"] for component in components)
    maximum_area = max(component["area"] for component in components)
    minimum_height_ratio = 0.3 if include_small else 0.55
    return sorted(
        (
            component
            for component in components
            if component["height"] >= max(
                4, maximum_height * minimum_height_ratio
            )
            and component["area"] >= max(6, maximum_area * 0.08)
        ),
        key=lambda component: (component["x_min"], component["y_min"]),
    )


def _chemical_structure_stacked_glyphs(
    crop: np.ndarray, text: str
) -> list[dict[str, int]] | None:
    if text not in ("NH", "HN", "NZ"):
        return None
    glyphs = _chemical_structure_pixel_glyphs(crop)
    if len(glyphs) != 2:
        return None
    top, bottom = sorted(glyphs, key=lambda glyph: glyph["y_min"])
    top_height = top["y_max"] - top["y_min"]
    bottom_height = bottom["y_max"] - bottom["y_min"]
    horizontal_overlap = min(top["x_max"], bottom["x_max"]) - max(
        top["x_min"], bottom["x_min"]
    )
    vertical_gap = bottom["y_min"] - top["y_max"]
    if (
        horizontal_overlap < min(
            top["x_max"] - top["x_min"],
            bottom["x_max"] - bottom["x_min"],
        ) * 0.6
        or vertical_gap < min(top_height, bottom_height) * 0.12
    ):
        return None
    return [top, bottom]


def _chemical_structure_glyph_is_h(
    crop: np.ndarray, glyph: dict[str, int]
) -> bool:
    gray = _gray_uint8(crop)
    threshold, _ = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    polarity = (
        cv2.THRESH_BINARY_INV
        if float(np.median(gray)) >= threshold
        else cv2.THRESH_BINARY
    )
    _, mask = cv2.threshold(gray, threshold, 255, polarity)
    glyph_mask = mask[
        glyph["y_min"] : glyph["y_max"],
        glyph["x_min"] : glyph["x_max"],
    ]
    if glyph_mask.size == 0:
        return False
    row_occupancy = np.count_nonzero(glyph_mask, axis=1) / glyph_mask.shape[1]
    middle_rows = row_occupancy[
        int(len(row_occupancy) * 0.4) : max(
            int(len(row_occupancy) * 0.6),
            int(len(row_occupancy) * 0.4) + 1,
        )
    ]
    return bool(len(middle_rows) and float(middle_rows.max()) >= 0.7)


def _chemical_structure_stacked_segments(
    crop: np.ndarray,
    text: str,
    origin: tuple[int, int],
    dpi: float,
) -> list[dict[str, Any]] | None:
    glyphs = _chemical_structure_stacked_glyphs(crop, text)
    if glyphs is None:
        return None
    segments = []
    for glyph in glyphs:
        character = "H" if _chemical_structure_glyph_is_h(crop, glyph) else "N"
        rule = evaluate_token_rule(character)
        left = origin[0] + glyph["x_min"]
        top = float(origin[1] + glyph["y_min"])
        right = origin[0] + glyph["x_max"]
        bottom = float(origin[1] + glyph["y_max"])
        width = float(right - left)
        height = bottom - top
        segments.append(
            {
                "segment_text": character,
                "primary_text": character,
                "typographic_rule": rule.step.value,
                "governing_char": rule.governing_char,
                "governing_group": rule.governing_group.value,
                "has_descender": rule.has_descender,
                "typographic_box_top": top,
                "typographic_box_bottom": bottom,
                "typographic_height_px": height,
                "typographic_height_pt": _points(height, dpi),
                "typographic_height_mm": round(height * 25.4 / dpi, 4),
                "typographic_dpi": dpi,
                "baseline_source": "chemical_structure_glyphs",
                "measurement_width_px": width,
                "measurement_width_pt": _points(width, dpi),
                "measurement_width_mm": round(width * 25.4 / dpi, 4),
                "measurement_bbox": {
                    "x_min": left,
                    "y_min": top,
                    "x_max": right,
                    "y_max": bottom,
                },
                "excluded_characters": [],
            }
        )
    return segments


def _correct_chemical_structure_text(text: str, crop: np.ndarray) -> str:
    stripped = text.strip()
    if stripped == "\u4eca":
        return ""
    if stripped == "\u00f6" or stripped in ("O.", "O\u3001", "Ph."):
        return "O" if stripped != "Ph." else "Ph"
    if stripped == "NZ" and _chemical_structure_stacked_glyphs(crop, stripped):
        return "NH"
    return text


def _is_chemical_structure_diagram(regions: Sequence[TextRegion]) -> bool:
    labels = [
        parsed
        for region in regions
        if (parsed := _normalized_chemical_structure_label(region.text)) is not None
    ]
    return (
        len(labels) >= 10
        and len({symbol for _, symbols in labels for symbol in symbols}) >= 4
    )


def _is_chemical_formula_label(text: str) -> bool:
    parsed = _normalized_chemical_structure_label(text)
    if parsed is None:
        return False
    normalized, symbols = parsed
    return (
        any(character.isdigit() for character in normalized)
        and bool(symbols)
        and all(symbol in _CHEMICAL_ELEMENT_SYMBOLS for symbol in symbols)
    )


def _chemical_structure_fallback_segment(
    crop: np.ndarray,
    text: str,
    origin: tuple[int, int],
    dpi: float,
    current_segments: Sequence[dict[str, Any]],
    *,
    include_annotation_box: bool = False,
) -> dict[str, Any] | None:
    parsed = _normalized_chemical_structure_label(text)
    if parsed is None or crop.size == 0:
        return None
    normalized, _ = parsed
    has_digits = any(character.isdigit() for character in normalized)
    height, width = crop.shape[:2]
    glyphs = _chemical_structure_pixel_glyphs(
        crop, include_small=has_digits
    )
    if not glyphs:
        glyphs = sorted(
            _glyph_groups(crop, normalized),
            key=lambda glyph: (glyph["x_min"], glyph["y_min"]),
        )
    if glyphs:
        maximum_height = max(glyph["height"] for glyph in glyphs)
        glyphs = [
            glyph
            for glyph in glyphs
            if glyph["height"] >= max(4, maximum_height * 0.3)
        ]

    def make_segment(
        primary_text: str,
        left: int,
        top: int,
        right: int,
        bottom: int,
        baseline_source: str,
        excluded: list[dict[str, str]],
    ) -> dict[str, Any]:
        rule = evaluate_token_rule(primary_text)
        box_top = float(origin[1] + top)
        box_bottom = float(origin[1] + bottom)
        box_width = float(right - left)
        box_height = box_bottom - box_top
        return {
            "segment_text": text,
            "primary_text": primary_text,
            "typographic_rule": rule.step.value,
            "governing_char": rule.governing_char,
            "governing_group": rule.governing_group.value,
            "has_descender": rule.has_descender,
            "typographic_box_top": box_top,
            "typographic_box_bottom": box_bottom,
            "typographic_height_px": float(box_height),
            "typographic_height_pt": _points(box_height, dpi),
            "typographic_height_mm": round(box_height * 25.4 / dpi, 4),
            "typographic_dpi": dpi,
            "baseline_source": baseline_source,
            "measurement_width_px": box_width,
            "measurement_width_pt": _points(box_width, dpi),
            "measurement_width_mm": round(box_width * 25.4 / dpi, 4),
            "measurement_bbox": {
                "x_min": origin[0] + left,
                "y_min": box_top,
                "x_max": origin[0] + right,
                "y_max": box_bottom,
            },
            "excluded_characters": excluded,
        }

    formatting_exclusions = [
        {"character": character, "reason": "special"}
        for character in text
        if character in "_{}^"
    ]

    if not has_digits:
        if len(current_segments) == 1:
            current = current_segments[0]
            box = current.get("measurement_bbox") or {}
            measured_width = float(box.get("x_max", 0) - box.get("x_min", 0))
            measured_height = float(box.get("y_max", 0) - box.get("y_min", 0))
            covers_region = (
                measured_width >= width * 0.9
                and measured_height >= height * 0.9
            )
            glyph_height = (
                max(glyph["y_max"] for glyph in glyphs)
                - min(glyph["y_min"] for glyph in glyphs)
                if glyphs
                else 0
            )
            glyph_width = (
                max(glyph["x_max"] for glyph in glyphs)
                - min(glyph["x_min"] for glyph in glyphs)
                if glyphs
                else 0
            )
            if (
                len(normalized) == 1
                and normalized in _CHEMICAL_ELEMENT_SYMBOLS
                and (
                    glyph_width < width * 0.35
                    or glyph_height < height * 0.45
                )
            ):
                return make_segment(
                    normalized,
                    0,
                    0,
                    width,
                    height,
                    "ocr_region_geometry",
                    formatting_exclusions,
                )
            region_geometry_fallback = any(
                segment.get("baseline_source") == "ocr_region_geometry"
                for segment in current_segments
            )
            if (
                measured_width >= width * 0.55
                and measured_height >= height * 0.55
                and not (covers_region and glyph_height < height * 0.8)
                and not region_geometry_fallback
            ):
                return None
        if glyphs:
            return make_segment(
                normalized,
                min(glyph["x_min"] for glyph in glyphs),
                min(glyph["y_min"] for glyph in glyphs),
                max(glyph["x_max"] for glyph in glyphs),
                max(glyph["y_max"] for glyph in glyphs),
                "chemical_structure_glyphs",
                formatting_exclusions,
            )
        return make_segment(
            normalized,
            0,
            0,
            width,
            height,
            "ocr_region_geometry",
            formatting_exclusions,
        )

    digit_count = len(normalized) - len(normalized.rstrip("0123456789"))
    character_glyphs: list[tuple[str, dict[str, Any]]] = []
    if digit_count and glyphs:
        body_text = normalized[:-digit_count]
        body_glyphs = glyphs[:-digit_count]
        digit_glyphs = glyphs[-digit_count:]
        if len(body_text) == 1:
            character_glyphs = [
                *((body_text, glyph) for glyph in body_glyphs),
                *zip(normalized[-digit_count:], digit_glyphs),
            ]
        elif len(body_text) == len(body_glyphs):
            character_glyphs = [
                *zip(body_text, body_glyphs),
                *zip(normalized[-digit_count:], digit_glyphs),
            ]
        elif body_glyphs:
            mapping, _ = _align_text_glyphs(body_text, body_glyphs)
            if all(index is not None for index in mapping):
                character_glyphs = [
                    (character, body_glyphs[index])
                    for character, index in zip(body_text, mapping)
                    if index is not None
                ]
                character_glyphs.extend(
                    zip(normalized[-digit_count:], digit_glyphs)
                )
    elif glyphs and len(glyphs) == len(normalized):
        character_glyphs = list(zip(normalized, glyphs))
    elif glyphs:
        mapping, _ = _align_text_glyphs(normalized, glyphs)
        if all(index is not None for index in mapping):
            character_glyphs = [
                (character, glyphs[index])
                for character, index in zip(normalized, mapping)
                if index is not None
            ]

    base_glyphs = [
        glyph for character, glyph in character_glyphs if character.isalpha()
    ]
    digit_glyphs = [
        glyph for character, glyph in character_glyphs if character.isdigit()
    ]
    annotations: list[tuple[str, str]] = []
    annotation_roles: dict[int, str] = {}
    if base_glyphs and digit_glyphs:
        base_top = min(glyph["y_min"] for glyph in base_glyphs)
        base_bottom = max(glyph["y_max"] for glyph in base_glyphs)
        base_height = max(1, base_bottom - base_top)
        for index, (character, glyph) in enumerate(character_glyphs):
            if not character.isdigit():
                continue
            digit_top = glyph["y_min"]
            digit_bottom = glyph["y_max"]
            if (
                digit_top >= base_top + base_height * 0.15
                and digit_bottom >= base_bottom - base_height * 0.05
            ):
                annotation_roles[index] = "subscript"
            elif (
                digit_top <= base_top + base_height * 0.05
                and digit_bottom <= base_bottom - base_height * 0.15
            ):
                annotation_roles[index] = "superscript"
        annotations = [
            (character, annotation_roles[index])
            for index, (character, _) in enumerate(character_glyphs)
            if index in annotation_roles
        ]

    if not character_glyphs or not base_glyphs:
        primary_text = "".join(
            character for character in normalized if character.isalpha()
        ) or normalized
        return make_segment(
            primary_text,
            0,
            0,
            width,
            height,
            "ocr_region_geometry",
            [
                *formatting_exclusions,
                *(
                    {"character": character, "reason": reason}
                    for character, reason in annotations
                ),
            ],
        )

    annotated_digits = {character for character, _ in annotations}
    primary_text = (
        "".join(
            character
            for character in normalized
            if not (character.isdigit() and character in annotated_digits)
        )
        if annotations
        else normalized
    )
    selected_glyphs = base_glyphs if annotations else [
        glyph for _, glyph in character_glyphs
    ]
    horizontal_glyphs = (
        base_glyphs
        if include_annotation_box and annotations
        else [glyph for _, glyph in character_glyphs]
    )
    left = min(glyph["x_min"] for glyph in horizontal_glyphs)
    right = max(glyph["x_max"] for glyph in horizontal_glyphs)
    top = min(glyph["y_min"] for glyph in selected_glyphs)
    bottom = max(glyph["y_max"] for glyph in selected_glyphs)
    if right <= left or bottom <= top:
        return None

    excluded = [
        *formatting_exclusions,
        *(
            {"character": character, "reason": reason}
            for character, reason in annotations
        ),
    ]
    segment = make_segment(
        primary_text,
        left,
        top,
        right,
        bottom,
        "chemical_structure_glyphs",
        excluded,
    )
    if include_annotation_box and annotations:
        annotated_indices = set(annotation_roles)
        annotation_groups: list[tuple[str, list[tuple[str, dict[str, Any]]]]] = []
        for index, (character, glyph) in enumerate(character_glyphs):
            role = annotation_roles.get(index)
            if role is None:
                continue
            if (
                annotation_groups
                and annotation_groups[-1][0] == role
                and index - 1 in annotated_indices
            ):
                annotation_groups[-1][1].append((character, glyph))
            else:
                annotation_groups.append((role, [(character, glyph)]))
        annotation_segments = []
        for role, annotation_pairs in annotation_groups:
            annotation_text = "".join(
                character for character, _ in annotation_pairs
            )
            annotation_glyphs = [
                glyph for _, glyph in annotation_pairs
            ]
            annotation_left = min(
                glyph["x_min"] for glyph in annotation_glyphs
            )
            annotation_right = max(
                glyph["x_max"] for glyph in annotation_glyphs
            )
            annotation_top = min(
                glyph["y_min"] for glyph in annotation_glyphs
            )
            annotation_bottom = max(
                glyph["y_max"] for glyph in annotation_glyphs
            )
            annotation_rule = evaluate_token_rule(annotation_text)
            annotation_segment = make_segment(
                annotation_text,
                annotation_left,
                annotation_top,
                annotation_right,
                annotation_bottom,
                "chemical_structure_glyphs",
                [],
            )
            annotation_segment.update(
                {
                    "segment_text": annotation_text,
                    "primary_text": annotation_text,
                    "typographic_rule": annotation_rule.step.value,
                    "governing_char": annotation_rule.governing_char,
                    "governing_group": annotation_rule.governing_group.value,
                    "annotation_role": role,
                }
            )
            annotation_segments.append(annotation_segment)
        if len(annotation_segments) == 1:
            segment["_annotation_segment"] = annotation_segments[0]
        elif annotation_segments:
            segment["_annotation_segments"] = annotation_segments
        if annotated_indices:
            primary_runs: list[list[tuple[str, dict[str, Any]]]] = []
            current_run: list[tuple[str, dict[str, Any]]] = []
            for index, pair in enumerate(character_glyphs):
                if index in annotated_indices:
                    if current_run:
                        primary_runs.append(current_run)
                        current_run = []
                else:
                    current_run.append(pair)
            if current_run:
                primary_runs.append(current_run)
            if len(primary_runs) > 1:
                split_segments = []
                for run in primary_runs:
                    run_text = "".join(character for character, _ in run)
                    run_glyphs = [glyph for _, glyph in run]
                    split_segment = make_segment(
                        run_text,
                        min(glyph["x_min"] for glyph in run_glyphs),
                        min(glyph["y_min"] for glyph in run_glyphs),
                        max(glyph["x_max"] for glyph in run_glyphs),
                        max(glyph["y_max"] for glyph in run_glyphs),
                        "chemical_structure_glyphs",
                        [],
                    )
                    split_segment["segment_text"] = run_text
                    split_segments.append(split_segment)
                segment["_primary_segments"] = split_segments
    return segment


def _chemical_structure_inline_subscript_segments(
    crop: np.ndarray,
    segments: Sequence[dict[str, Any]],
    origin: tuple[int, int],
    dpi: float,
) -> list[dict[str, Any]]:
    glyphs = _chemical_structure_pixel_glyphs(crop, include_small=True)
    if not glyphs:
        return []

    existing_subscripts = {
        segment.get("segment_text")
        for segment in segments
        if segment.get("annotation_role") == "subscript"
    }
    annotations = []
    for segment in segments:
        digits = "".join(
            item.get("character", "")
            for item in segment.get("excluded_characters", [])
            if item.get("reason") == "subscript"
        )
        primary_text = segment.get("primary_text", "")
        if (
            not digits
            or digits in existing_subscripts
            or not _is_chemical_formula_label(primary_text + digits)
        ):
            continue
        box = segment.get("measurement_bbox")
        if box is None:
            continue

        base_left = float(box["x_min"] - origin[0])
        base_top = float(box["y_min"] - origin[1])
        base_right = float(box["x_max"] - origin[0])
        base_bottom = float(box["y_max"] - origin[1])
        base_height = max(1.0, base_bottom - base_top)
        candidates = [
            glyph
            for glyph in glyphs
            if glyph["x_min"] >= base_right - base_height * 0.15
            and glyph["x_min"] <= base_right + base_height * 1.2
            and glyph["height"] < base_height * 0.9
            and glyph["y_min"] >= base_bottom - base_height * 0.5
            and glyph["y_max"] >= base_bottom - base_height * 0.05
        ]
        candidates.sort(
            key=lambda glyph: (
                abs(glyph["x_min"] - base_right),
                glyph["x_min"],
            )
        )
        if len(candidates) < len(digits):
            continue
        selected = sorted(candidates[: len(digits)], key=lambda glyph: glyph["x_min"])
        left = max(0, min(int(base_left), *(glyph["x_min"] for glyph in selected)) - 1)
        top = max(0, min(int(base_top), *(glyph["y_min"] for glyph in selected)) - 1)
        right = min(
            crop.shape[1],
            max(int(base_right), *(glyph["x_max"] for glyph in selected)) + 1,
        )
        bottom = min(
            crop.shape[0],
            max(int(base_bottom), *(glyph["y_max"] for glyph in selected)) + 1,
        )
        formula_segment = _chemical_structure_fallback_segment(
            crop[top:bottom, left:right],
            primary_text + digits,
            (origin[0] + left, origin[1] + top),
            dpi,
            (segment,),
            include_annotation_box=True,
        )
        if formula_segment is None:
            continue
        annotations.extend(
            annotation
            for annotation in formula_segment.get(
                "_annotation_segments",
                [formula_segment.get("_annotation_segment")],
            )
            if annotation is not None
            and annotation.get("annotation_role") == "subscript"
        )
    return annotations


def _chemical_structure_line_needs_refinement(text: str) -> bool:
    normalized = text.translate(_CHEMICAL_MODIFIER_TRANSLATION)
    if re.search(r"\b(?:IC|EC)\s*[\{_]?\s*50\b", normalized):
        return True
    return (
        normalized.lstrip().startswith("R")
        and "X" in normalized
        and "=" in normalized
    )


def _chemical_structure_line_segments(
    crop: np.ndarray,
    text: str,
    origin: tuple[int, int],
    dpi: float,
) -> list[dict[str, Any]] | None:
    tokens = text.split()
    if len(tokens) < 2:
        return None

    gray = _gray_uint8(crop)
    mask, _ = _contrast_foreground_mask(gray)
    occupied_columns = np.flatnonzero(np.any(mask != 0, axis=0))
    if not len(occupied_columns):
        return None

    runs: list[tuple[int, int]] = []
    start = previous = int(occupied_columns[0])
    for column_value in occupied_columns[1:]:
        column = int(column_value)
        if column > previous + 1:
            runs.append((start, previous + 1))
            start = column
        previous = column
    runs.append((start, previous + 1))

    merge_gap = min(20, max(2, int(crop.shape[0] * 0.28)))
    word_bands: list[tuple[int, int]] = []
    for left, right in runs:
        if word_bands and left - word_bands[-1][1] <= merge_gap:
            word_bands[-1] = (word_bands[-1][0], right)
        else:
            word_bands.append((left, right))
    if len(word_bands) != len(tokens):
        return None

    segments: list[dict[str, Any]] = []
    for token, (left, right) in zip(tokens, word_bands):
        token_crop = crop[:, left:right]
        token_origin = (origin[0] + left, origin[1])
        token_segments = _typographic_segments(
            token_crop, token, token_origin, dpi
        ) or []
        normalized_token = "".join(
            character
            for character in token.translate(_CHEMICAL_MODIFIER_TRANSLATION)
            if character not in "_{}^"
        )
        include_annotation_box = bool(
            re.fullmatch(r"(?:IC|EC)50|R[0-9]+", normalized_token)
        )
        chemical_segment = _chemical_structure_fallback_segment(
            token_crop,
            token,
            token_origin,
            dpi,
            token_segments,
            include_annotation_box=include_annotation_box,
        )
        if chemical_segment is not None:
            annotation_segment = chemical_segment.pop(
                "_annotation_segment", None
            )
            segments.append(chemical_segment)
            if annotation_segment is not None:
                segments.append(annotation_segment)
            continue

        if token in ("μM", "µM", "M"):
            unit_glyphs = _glyph_groups(token_crop)
            has_visible_greek_prefix = (
                len(unit_glyphs) >= 2
                and (
                    token in ("μM", "µM")
                    or (
                        unit_glyphs[0]["y_min"]
                        > unit_glyphs[-1]["y_min"] + token_crop.shape[0] * 0.12
                        and unit_glyphs[0]["y_max"]
                        > unit_glyphs[-1]["y_max"] + token_crop.shape[0] * 0.1
                    )
                )
            )
            if has_visible_greek_prefix:
                greek_glyph = _visual_only_greek_segment(
                    "μ", unit_glyphs[:-1], token_origin, dpi
                )
                if greek_glyph is not None:
                    segments.append(greek_glyph)
                capital = unit_glyphs[-1]
                capital_crop = token_crop[
                    :,
                    capital["x_min"] : capital["x_max"],
                ]
                capital_origin = (
                    token_origin[0] + capital["x_min"],
                    token_origin[1],
                )
                capital_segments = _typographic_segments(
                    capital_crop, "M", capital_origin, dpi
                ) or []
                if capital_segments:
                    segments.append(capital_segments[0])
            else:
                unit_segments = _typographic_segments(
                    token_crop, "M", token_origin, dpi
                ) or []
                if unit_segments:
                    unit = unit_segments[0]
                    unit["segment_text"] = token
                    unit["primary_text"] = "M"
                    if token in ("μM", "µM"):
                        unit["excluded_characters"] = [
                            *unit.get("excluded_characters", []),
                            {"character": token[0], "reason": "greek"},
                        ]
                    segments.append(unit)
            continue

        segments.extend(token_segments)
    return segments


def _component_boxes(
    mask: np.ndarray, config: MeasurementConfig
) -> list[tuple[tuple[int, int, int, int], int]]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=config.connectivity, ltype=cv2.CV_32S
    )
    boxes = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        if area < config.minimum_area:
            continue
        if config.maximum_area is not None and area > config.maximum_area:
            continue
        boxes.append(((x, y, width, height), area))
    return boxes


def _contour_boxes(
    mask: np.ndarray, config: MeasurementConfig
) -> list[tuple[tuple[int, int, int, int], int | None]]:
    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        foreground_area = cv2.countNonZero(mask[y : y + height, x : x + width])
        if foreground_area < config.minimum_area:
            continue
        if (
            config.maximum_area is not None
            and foreground_area > config.maximum_area
        ):
            continue
        boxes.append(((x, y, width, height), None))
    return boxes


def _validate_roi(roi: Box, width: int, height: int) -> Box:
    if len(roi) != 4 or any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in roi
    ):
        raise ValueError("ROI coordinates must be four integers")
    left, top, right, bottom = (int(value) for value in roi)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(
            f"ROI must be a non-empty in-image XYXY box, got {roi} for {width}x{height}"
        )
    return left, top, right, bottom


def measure_image(
    image_path: str | Path,
    *,
    config: MeasurementConfig | None = None,
    roi: Box | None = None,
) -> MeasurementResult:
    """Measure foreground regions from the image read directly from disk.

    ``roi`` uses half-open XYXY coordinates in the original image. It restricts
    processing without cropping, resizing, enhancing, or changing the source.
    """
    source, image = _read_original_image(image_path)
    original_height, original_width = image.shape[:2]
    settings = config or MeasurementConfig()
    bounds = (
        (0, 0, original_width, original_height)
        if roi is None
        else _validate_roi(roi, original_width, original_height)
    )
    left, top, right, bottom = bounds
    gray = _gray_uint8(image[top:bottom, left:right])
    mask, otsu_threshold = _foreground_mask(gray, settings)

    if settings.segmentation_method == "components":
        boxes = _component_boxes(mask, settings)
        object_type: Literal["connected_component", "contour"] = (
            "connected_component"
        )
    else:
        boxes = _contour_boxes(mask, settings)
        object_type = "contour"

    translation = ((1.0, 0.0, float(left)), (0.0, 1.0, float(top)))
    original_boxes = [
        (map_box_to_original(box, translation), foreground_area)
        for box, foreground_area in boxes
    ]
    original_boxes.sort(
        key=lambda item: (
            item[0][1],
            item[0][0],
            item[0][3],
            item[0][2],
        )
    )
    measurements = tuple(
        ObjectMeasurement(
            object_id=index,
            x=x,
            y=y,
            width=width,
            height=min(height + HEIGHT_ADJUSTMENT_PX, original_height - y),
            area=width * height,
            object_type=object_type,
            foreground_area=foreground_area,
            original_height_px=height,
            height_adjustment_px=min(HEIGHT_ADJUSTMENT_PX, original_height - y - height),
        )
        for index, ((x, y, width, height), foreground_area) in enumerate(
            original_boxes, start=1
        )
    )
    return MeasurementResult(
        source_image=source.name,
        original_width=original_width,
        original_height=original_height,
        measurements=measurements,
        config=settings,
        otsu_threshold=otsu_threshold,
        image_channels=1 if image.ndim == 2 else int(image.shape[2]),
        image_format=source.suffix.lstrip(".").lower() or None,
        dpi=settings.dpi,
    )


def measure_regions(
    image_path: str | Path,
    regions: Sequence[Box],
    *,
    image_to_original: Sequence[Sequence[float]] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ),
    dpi: float = DEFAULT_DPI,
) -> MeasurementResult:
    """Measure supplied XYWH regions, such as text detector boxes.

    Boxes may come from a crop, resized image, or rotated image when its
    image-to-original affine transform is supplied. This measures the provided
    regions; it does not detect or verify their semantic contents.
    """
    source, image = _read_original_image(image_path)
    dpi = _validate_dpi(dpi)
    original_height, original_width = image.shape[:2]
    original_boxes = []
    for index, box in enumerate(regions, start=1):
        if len(box) != 4:
            raise ValueError(f"Region {index} must be an XYWH box")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, np.integer))
            for value in box
        ):
            raise ValueError(f"Region {index} coordinates must be integers")
        mapped = map_box_to_original(box, image_to_original)
        x, y, width, height = mapped
        if x < 0 or y < 0 or x + width > original_width or y + height > original_height:
            raise ValueError(f"Region {index} maps outside the original image: {mapped}")
        original_boxes.append(mapped)
    original_boxes.sort(key=lambda box: (box[1], box[0], box[3], box[2]))
    measurements = tuple(
        ObjectMeasurement(
            object_id=index,
            x=x,
            y=y,
            width=width,
            height=min(height + HEIGHT_ADJUSTMENT_PX, original_height - y),
            area=width * height,
            object_type="provided_region",
            original_height_px=height,
            height_adjustment_px=min(HEIGHT_ADJUSTMENT_PX, original_height - y - height),
        )
        for index, (x, y, width, height) in enumerate(original_boxes, start=1)
    )
    return MeasurementResult(
        source_image=source.name,
        original_width=original_width,
        original_height=original_height,
        measurements=measurements,
        config=None,
        otsu_threshold=None,
        image_channels=1 if image.ndim == 2 else int(image.shape[2]),
        image_format=source.suffix.lstrip(".").lower() or None,
        dpi=dpi,
        detection_method="provided_regions",
    )


def _create_cache_key(
    image: np.ndarray,
    origin: tuple[int, int],
    excluded_boxes: Sequence[Box],
    dpi: float,
) -> str:
    """Create a cache key from image content and parameters.
    
    Optimized to use image shape and a checksum instead of sampling,
    which provides better cache hit rates while remaining fast.
    """
    h, w = image.shape[:2]
    
    # Use image shape, dtype, and a quick checksum of corner regions
    # This is faster than full hash but more reliable than sampling
    corners = [
        image[0:min(10, h), 0:min(10, w)],
        image[max(0, h-10):h, max(0, w-10):w]
    ]
    corner_bytes = b''.join(c.tobytes() for c in corners)
    image_sig = hashlib.sha256(corner_bytes).hexdigest()[:12]
    
    # Create deterministic hash of excluded boxes using SHA256
    boxes_str = ",".join(f"{b[0]},{b[1]},{b[2]},{b[3]}" for b in sorted(excluded_boxes))
    boxes_hash = hashlib.sha256(boxes_str.encode()).hexdigest()[:8] if boxes_str else "none"
    
    return (
        f"{h}x{w}_{image_sig}_{origin[0]}_{origin[1]}_"
        f"{boxes_hash}_{dpi:g}"
    )


def clear_ocr_cache() -> None:
    """Clear the global OCR cache. Useful for testing or memory management."""
    global _OCR_CACHE
    _OCR_CACHE.clear()


def _add_to_cache(key: str, value: list[dict[str, Any]]) -> None:
    """Add to cache with LRU eviction when size limit is reached."""
    global _OCR_CACHE
    # Remove oldest entry if cache is full
    if len(_OCR_CACHE) >= _OCR_CACHE_MAX_SIZE:
        _OCR_CACHE.popitem(last=False)  # Remove oldest (FIFO/LRU)
    _OCR_CACHE[key] = value


def _region_glyph_bounds(
    image: np.ndarray,
    region: TextRegion,
    *,
    numeric: bool,
) -> tuple[float, float, float, float, float] | None:
    crop = image[
        region.y : region.y + region.height,
        region.x : region.x + region.width,
    ]
    glyphs = (
        _numeric_glyph_groups(crop, region.text)
        if numeric
        else _glyph_groups(crop, region.text)
    )
    if not glyphs:
        return None
    baseline, body_height = (
        _numeric_geometry_baseline(glyphs)
        if numeric
        else _geometry_baseline(glyphs)
    )
    if baseline is None or not body_height:
        return None
    body_glyphs = [
        glyph for glyph in glyphs if glyph["height"] >= body_height * 0.55
    ]
    if not body_glyphs:
        return None
    return (
        float(region.x + min(glyph["x_min"] for glyph in body_glyphs)),
        float(region.y + min(glyph["y_min"] for glyph in body_glyphs)),
        float(region.x + max(glyph["x_max"] for glyph in body_glyphs)),
        float(region.y + baseline),
        float(body_height),
    )


def _is_spatial_formula_subscript_region(
    base: TextRegion,
    candidate: TextRegion,
    base_glyph_bounds: tuple[float, float, float, float, float] | None,
    candidate_glyph_bounds: tuple[float, float, float, float, float] | None,
) -> bool:
    if not re.fullmatch(r"(?:[A-Z][a-z]?)+", base.text.strip()):
        return False
    if not re.fullmatch(r"[0-9₀₁₂₃₄₅₆₇₈₉]+", candidate.text.strip()):
        return False

    base_left, base_top, base_right, base_bottom, base_height = (
        base_glyph_bounds
        if base_glyph_bounds is not None
        else (
            float(base.x),
            float(base.y),
            float(base.x + base.width),
            float(base.y + base.height),
            float(max(1, base.height)),
        )
    )
    candidate_left, candidate_top, _, candidate_bottom, candidate_height = (
        candidate_glyph_bounds
        if candidate_glyph_bounds is not None
        else (
            float(candidate.x),
            float(candidate.y),
            float(candidate.x + candidate.width),
            float(candidate.y + candidate.height),
            float(candidate.height),
        )
    )
    horizontal_gap = candidate_left - base_right
    return (
        base_height > 0
        and -base_height * 0.15 <= horizontal_gap <= base_height * 0.8
        and candidate_height < base_height * 0.9
        and candidate_top >= base_bottom - base_height * 0.45
        and candidate_bottom >= base_bottom - base_height * 0.05
        and candidate_top >= base_top
    )


def measure_text_regions(
    image: np.ndarray,
    *,
    dpi: float = DEFAULT_DPI,
    reader: Any | None = None,
    origin: tuple[int, int] = (0, 0),
    original_dimensions: tuple[int, int] | None = None,
    minimum_confidence: float = 0.1,
    excluded_boxes: Sequence[Box] = (),
) -> list[dict[str, Any]]:
    """Detect text outside excluded XYXY boxes and measure it in source pixels."""
    dpi = _validate_dpi(dpi)
    # Check cache first
    cache_key = _create_cache_key(image, origin, excluded_boxes, dpi)
    if cache_key in _OCR_CACHE:
        # Move to end to mark as recently used
        _OCR_CACHE.move_to_end(cache_key)
        return _OCR_CACHE[cache_key].copy()

    if len(origin) != 2 or any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in origin
    ):
        raise ValueError("Text-region origin must contain two integer coordinates")
    offset_x, offset_y = (int(value) for value in origin)
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("Text measurement source must be a non-empty image")
    image_height, image_width = image.shape[:2]
    original_width, original_height = original_dimensions or (
        image_width + offset_x,
        image_height + offset_y,
    )
    validated_exclusions: list[Box] = []
    for index, box in enumerate(excluded_boxes, start=1):
        if len(box) != 4 or any(
            isinstance(value, bool) or not isinstance(value, (int, np.integer))
            for value in box
        ):
            raise ValueError(f"Excluded box {index} must contain four integers")
        left, top, right, bottom = (int(value) for value in box)
        if not (
            0 <= left < right <= image_width
            and 0 <= top < bottom <= image_height
        ):
            raise ValueError(
                f"Excluded box {index} is outside the image: {box} "
                f"for {image_width}x{image_height}"
            )
        validated_exclusions.append((left, top, right, bottom))

    ocr_image = image
    if validated_exclusions:
        ocr_image = image.copy()
        if np.issubdtype(ocr_image.dtype, np.integer):
            fill_value = np.iinfo(ocr_image.dtype).max
        elif np.issubdtype(ocr_image.dtype, np.floating):
            fill_value = 1.0
        else:
            raise ValueError(f"Unsupported image dtype: {ocr_image.dtype}")
        for left, top, right, bottom in validated_exclusions:
            ocr_image[top:bottom, left:right] = fill_value

    regions = detect_text_regions(
        ocr_image,
        reader=reader,
        minimum_confidence=minimum_confidence,
        excluded_boxes=validated_exclusions,
    )
    chemical_structure_diagram = _is_chemical_structure_diagram(regions)
    formula_base_glyph_bounds = {
        index: _region_glyph_bounds(image, region, numeric=False)
        for index, region in enumerate(regions)
        if re.fullmatch(r"(?:[A-Z][a-z]?)+", region.text.strip())
    }
    formula_subscript_glyph_bounds = {
        index: _region_glyph_bounds(image, region, numeric=True)
        for index, region in enumerate(regions)
        if re.fullmatch(r"[0-9₀₁₂₃₄₅₆₇₈₉]+", region.text.strip())
    }
    formula_subscript_region_indices: set[int] = set()
    formula_subscripts_by_base: dict[int, list[int]] = {}
    for candidate_index, candidate in enumerate(regions):
        if candidate_index not in formula_subscript_glyph_bounds:
            continue
        matching_bases = [
            base_index
            for base_index, base in enumerate(regions)
            if base_index in formula_base_glyph_bounds
            and base_index != candidate_index
            and _is_spatial_formula_subscript_region(
                base,
                candidate,
                formula_base_glyph_bounds[base_index],
                formula_subscript_glyph_bounds[candidate_index],
            )
        ]
        if not matching_bases:
            continue
        formula_subscript_region_indices.add(candidate_index)
        base_index = min(
            matching_bases,
            key=lambda index: abs(
                (regions[index].x + regions[index].width / 2)
                - (candidate.x + candidate.width / 2)
            ),
        )
        formula_subscripts_by_base.setdefault(base_index, []).append(
            candidate_index
        )
    measurements = []
    for region_index, region in enumerate(regions):
        if region_index in formula_subscript_region_indices:
            continue
        x = region.x + offset_x
        y = region.y + offset_y
        region_right = x + region.width
        region_bottom = y + region.height
        if any(
            x < right and region_right > left and y < bottom and region_bottom > top
            for left, top, right, bottom in validated_exclusions
        ):
            continue
        region_crop = image[
            region.y : region.y + region.height,
            region.x : region.x + region.width,
        ]
        region_text = (
            _correct_chemical_structure_text(region.text, region_crop)
            if chemical_structure_diagram
            else region.text
        )
        chemical_formula_label = _is_chemical_formula_label(region_text)
        baseline_offset = _estimate_text_baseline(region_crop)
        measurement_left, measurement_right = _trim_excluded_edge_bounds(
            region_crop, region_text
        )
        measurement = measurement_from_xyxy(
            len(measurements) + 1,
            "text_region",
            (x, y, region_right, region_bottom),
            original_width,
            original_height,
            dpi,
            text=region_text,
            content_type=region.content_type,
            confidence=region.confidence,
            baseline_y=(
                float(y + baseline_offset) if baseline_offset is not None else None
            ),
            measurement_x_bounds=(
                x + measurement_left,
                x + measurement_right,
            ),
        )
        if region_text != region.text:
            measurement["ocr_text"] = region.text
        typographic_segments = _typographic_segments(
            region_crop, region_text, (x, y), TYPOGRAPHIC_DPI
        )
        stacked_segments = (
            _chemical_structure_stacked_segments(
                region_crop,
                region_text,
                (x, y),
                TYPOGRAPHIC_DPI,
            )
            if chemical_structure_diagram
            else None
        )
        if stacked_segments is not None:
            typographic_segments = stacked_segments
        elif (
            chemical_structure_diagram
            and _chemical_structure_line_needs_refinement(region_text)
        ):
            refined_segments = _chemical_structure_line_segments(
                region_crop,
                region_text,
                (x, y),
                TYPOGRAPHIC_DPI,
            )
            if refined_segments is not None:
                typographic_segments = refined_segments
        elif chemical_structure_diagram or chemical_formula_label:
            chemical_segment = _chemical_structure_fallback_segment(
                region_crop,
                region_text,
                (x, y),
                TYPOGRAPHIC_DPI,
                typographic_segments or (),
                include_annotation_box=True,
            )
            if chemical_segment is not None:
                use_chemical_segment = True
                has_separate_glyph_segments = (
                    "_annotation_segment" in chemical_segment
                    or "_annotation_segments" in chemical_segment
                    or "_primary_segments" in chemical_segment
                )
                if len(typographic_segments or ()) == 1:
                    current_box = typographic_segments[0].get(
                        "measurement_bbox"
                    )
                    chemical_box = chemical_segment.get("measurement_bbox")
                    if current_box is not None and chemical_box is not None:
                        current_source = typographic_segments[0].get(
                            "baseline_source"
                        )
                        current_area = (
                            current_box["x_max"] - current_box["x_min"]
                        ) * (
                            current_box["y_max"] - current_box["y_min"]
                        )
                        chemical_area = (
                            chemical_box["x_max"] - chemical_box["x_min"]
                        ) * (
                            chemical_box["y_max"] - chemical_box["y_min"]
                        )
                        use_chemical_segment = (
                            current_source == "ocr_region_geometry"
                            or has_separate_glyph_segments
                            or chemical_area < current_area * 0.9
                        )
                if use_chemical_segment:
                    annotation_segments = chemical_segment.pop(
                        "_annotation_segments", None
                    )
                    if annotation_segments is None:
                        annotation_segment = chemical_segment.pop(
                            "_annotation_segment", None
                        )
                        annotation_segments = (
                            [annotation_segment]
                            if annotation_segment is not None
                            else []
                        )
                    else:
                        chemical_segment.pop("_annotation_segment", None)
                    primary_segments = chemical_segment.pop(
                        "_primary_segments", None
                    )
                    typographic_segments = (
                        primary_segments
                        if primary_segments is not None
                        else [chemical_segment]
                    )
                    typographic_segments.extend(annotation_segments)
        if typographic_segments:
            typographic_segments.extend(
                _chemical_structure_inline_subscript_segments(
                    region_crop,
                    typographic_segments,
                    (x, y),
                    TYPOGRAPHIC_DPI,
                )
            )
        if typographic_segments is not None:
            typographic = measurement.get("typographic")
            if typographic is not None:
                typographic["segments"] = typographic_segments
                if len(typographic_segments) == 1:
                    typographic.update(
                        {
                            key: value
                            for key, value in typographic_segments[0].items()
                            if key not in ("segment_text", "primary_text")
                        }
                    )
                else:
                    # Back-fill top-level height fields from the segment that
                    # governs the typographic height of the whole token group.
                    # Selection priority: tallest segment whose governing_group
                    # is SEQ_1 > SEQ_2 > SEQ_4 > SEQ_5 > SEQ_3 > NUMERIC.
                    _priority = {
                        "SEQ_1": 0, "SEQ_2": 1, "SEQ_4": 2,
                        "SEQ_5": 3, "SEQ_3": 4, "NUMERIC": 5,
                    }
                    _valid = [
                        seg for seg in typographic_segments
                        if seg.get("typographic_height_px") is not None
                        and seg["typographic_height_px"] > 0
                    ]
                    if _valid:
                        _governing_seg = min(
                            _valid,
                            key=lambda s: (
                                _priority.get(s.get("governing_group", ""), 99),
                                -(s["typographic_height_px"]),
                            ),
                        )
                        typographic.update(
                            {
                                "measurement_scope": "multiple_word_segments",
                                "measurement_bbox": _governing_seg.get("measurement_bbox"),
                                "measurement_width_px": _governing_seg.get("measurement_width_px"),
                                "measurement_width_pt": _governing_seg.get("measurement_width_pt"),
                                "measurement_width_mm": _governing_seg.get("measurement_width_mm"),
                                "typographic_box_top": _governing_seg.get("typographic_box_top"),
                                "typographic_box_bottom": _governing_seg.get("typographic_box_bottom"),
                                "typographic_height_px": _governing_seg.get("typographic_height_px"),
                                "typographic_height_pt": _governing_seg.get("typographic_height_pt"),
                                "typographic_height_mm": _governing_seg.get("typographic_height_mm"),
                                "baseline_source": _governing_seg.get("baseline_source", "character_geometry"),
                                "governing_char": _governing_seg.get("governing_char"),
                                "governing_group": _governing_seg.get("governing_group"),
                                "typographic_rule": _governing_seg.get("typographic_rule"),
                            }
                        )
                    else:
                        typographic.update(
                            {
                                "measurement_scope": "multiple_word_segments",
                                "measurement_bbox": None,
                                "measurement_width_px": None,
                                "measurement_width_pt": None,
                                "measurement_width_mm": None,
                                "typographic_box_top": None,
                                "typographic_box_bottom": None,
                                "typographic_height_px": None,
                                "typographic_height_pt": None,
                                "typographic_height_mm": None,
                                "baseline_source": "character_geometry",
                            }
                        )
                subscript_regions = formula_subscripts_by_base.get(
                    region_index, []
                )
                if subscript_regions:
                    excluded_subscripts = [
                        {"character": character, "reason": "subscript"}
                        for subscript_index in subscript_regions
                        for character in regions[subscript_index].text.strip()
                    ]
                    subscript_centers = [
                        regions[index].x
                        + regions[index].width / 2
                        + offset_x
                        for index in subscript_regions
                    ]
                    target_segment = min(
                        typographic_segments,
                        key=lambda segment: min(
                            abs(
                                (
                                    segment["measurement_bbox"]["x_min"]
                                    + segment["measurement_bbox"]["x_max"]
                                )
                                / 2
                                - center
                            )
                            for center in subscript_centers
                        )
                        if segment.get("measurement_bbox") is not None
                        else float("inf"),
                    ) if typographic_segments else None
                    if target_segment is not None:
                        segment_excluded = target_segment.setdefault(
                            "excluded_characters", []
                        )
                        for annotation in excluded_subscripts:
                            if annotation not in segment_excluded:
                                segment_excluded.append(annotation)
                    typographic = measurement.get("typographic")
                    if typographic is not None:
                        top_level_excluded = typographic.setdefault(
                            "excluded_characters", []
                        )
                        for annotation in excluded_subscripts:
                            if annotation not in top_level_excluded:
                                top_level_excluded.append(annotation)
                        if typographic_segments is not None:
                            for subscript_index in subscript_regions:
                                subscript_region = regions[subscript_index]
                                subscript_crop = image[
                                    subscript_region.y :
                                    subscript_region.y + subscript_region.height,
                                    subscript_region.x :
                                    subscript_region.x + subscript_region.width,
                                ]
                                subscript_segments = _typographic_segments(
                                    subscript_crop,
                                    subscript_region.text,
                                    (
                                        subscript_region.x + offset_x,
                                        subscript_region.y + offset_y,
                                    ),
                                    TYPOGRAPHIC_DPI,
                                )
                                for subscript_segment in subscript_segments:
                                    subscript_segment["annotation_role"] = (
                                        "subscript"
                                    )
                                    typographic_segments.append(
                                        subscript_segment
                                    )
        measurement["ocr_bbox"] = {
            "x": region.ocr_x + offset_x,
            "y": region.ocr_y + offset_y,
            "width": region.ocr_width,
            "height": region.ocr_height,
        }
        measurement["refined_bbox"] = {
            "x": x,
            "y": y,
            "width": region.width,
            "height": region.height,
        }
        measurement["detection_confidence"] = round(
            region.detection_confidence, 4
        )
        measurement["recognition_confidence"] = round(region.confidence, 4)
        measurement["preprocessing"] = region.preprocessing
        # Typographic data is computed inside measurement_from_xyxy when text
        # is present; pass it through so callers receive it in the dict.
        adjusted_bottom = measurement["bounding_box"]["y_max"]
        if any(
            x < right and region_right > left and y < bottom and adjusted_bottom > top
            for left, top, right, bottom in validated_exclusions
        ):
            continue
        measurements.append(measurement)
    
    # Cache the results before returning using LRU mechanism
    _add_to_cache(cache_key, measurements.copy())
    
    return measurements


def measurement_result_from_records(
    source_image: str | Path,
    records: Sequence[dict[str, Any]],
    *,
    original_width: int,
    original_height: int,
    image_channels: int | None = None,
    image_format: str | None = None,
    dpi: float = DEFAULT_DPI,
    detection_method: str = "paddleocr_two_stage_with_opencv_box_refinement",
) -> MeasurementResult:
    """Build a measurement result from already-computed pipeline records."""
    measurements = tuple(
        ObjectMeasurement(
            object_id=record["object_id"],
            x=record["x"],
            y=record["y"],
            width=record["width"],
            height=record["height"],
            area=record["area"],
            object_type=record["object_type"],
            original_height_px=record["original_height_px"],
            height_adjustment_px=record["height_adjustment_px"],
            text=record.get("text"),
            ocr_text=record.get("ocr_text"),
            content_type=record.get("content_type"),
            confidence=record.get("text_detection_confidence"),
            ocr_bbox=record.get("ocr_bbox"),
            refined_bbox=record.get("refined_bbox"),
            detection_confidence=record.get("detection_confidence"),
            preprocessing=record.get("preprocessing"),
            typographic_data=record.get("typographic"),
        )
        for record in records
    )
    return MeasurementResult(
        source_image=Path(source_image).name,
        original_width=original_width,
        original_height=original_height,
        measurements=measurements,
        config=None,
        otsu_threshold=None,
        image_channels=image_channels,
        image_format=image_format,
        dpi=dpi,
        detection_method=detection_method,
    )


def measure_text_image(
    image_path: str | Path,
    *,
    dpi: float = DEFAULT_DPI,
    roi: Box | None = None,
    reader: Any | None = None,
    minimum_confidence: float = 0.1,
) -> MeasurementResult:
    """Measure only OCR-detected text and numeric regions in an original image."""
    source, image = _read_original_image(image_path)
    dpi = _validate_dpi(dpi)
    original_height, original_width = image.shape[:2]
    bounds = (
        (0, 0, original_width, original_height)
        if roi is None
        else _validate_roi(roi, original_width, original_height)
    )
    left, top, right, bottom = bounds
    records = measure_text_regions(
        image[top:bottom, left:right],
        dpi=dpi,
        reader=reader,
        origin=(left, top),
        original_dimensions=(original_width, original_height),
        minimum_confidence=minimum_confidence,
    )
    return measurement_result_from_records(
        source,
        records,
        original_width=original_width,
        original_height=original_height,
        image_channels=1 if image.ndim == 2 else int(image.shape[2]),
        image_format=source.suffix.lstrip(".").lower() or None,
        dpi=dpi,
    )


def measurement_from_xyxy(
    object_id: int,
    object_type: str,
    bounds: tuple[int, int, int, int],
    original_width: int,
    original_height: int,
    dpi: float = DEFAULT_DPI,
    *,
    text: str | None = None,
    content_type: str | None = None,
    confidence: float | None = None,
    baseline_y: float | None = None,
    measurement_x_bounds: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Create a semantic object measurement from an original-image XYXY box.

    When *text* is supplied the typographic rule engine runs automatically and
    the result is embedded under the ``"typographic"`` key.  All pre-existing
    keys are preserved; callers that do not use typographic data are unaffected.
    """
    if not object_type.strip():
        raise ValueError("object_type cannot be empty")
    dpi = _validate_dpi(dpi)
    if len(bounds) != 4 or any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in bounds
    ):
        raise ValueError("Bounding-box coordinates must be four integers")
    x_min, y_min, x_max, y_max = (int(value) for value in bounds)
    if not (
        0 <= x_min < x_max <= original_width
        and 0 <= y_min < y_max <= original_height
    ):
        raise ValueError(
            f"Bounding box {bounds} is outside the original image "
            f"({original_width}x{original_height})"
        )
    width, original_height_px = x_max - x_min, y_max - y_min
    if measurement_x_bounds is None:
        measurement_x_min, measurement_x_max = x_min, x_max
    else:
        if len(measurement_x_bounds) != 2 or any(
            isinstance(value, bool) or not isinstance(value, (int, np.integer))
            for value in measurement_x_bounds
        ):
            raise ValueError("Typographic horizontal bounds must be two integers")
        measurement_x_min, measurement_x_max = (
            int(value) for value in measurement_x_bounds
        )
    if (
        measurement_x_min < x_min
        or measurement_x_max > x_max
        or measurement_x_min >= measurement_x_max
    ):
        raise ValueError("Typographic horizontal bounds must be inside the text region")
    measurement_width = measurement_x_max - measurement_x_min
    actual_adjustment = min(HEIGHT_ADJUSTMENT_PX, original_height - y_max)
    adjusted_height_px = original_height_px + actual_adjustment
    adjusted_y_max = y_max + actual_adjustment
    value: dict[str, Any] = {
        "object_id": object_id,
        "object_type": object_type,
        "x": x_min,
        "y": y_min,
        "width": width,
        "width_px": width,
        "height": adjusted_height_px,
        "adjusted_height_px": adjusted_height_px,
        "original_height_px": original_height_px,
        "height_adjustment_px": actual_adjustment,
        "area": width * adjusted_height_px,
        "area_type": "bounding_box",
        "bounding_box": {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": adjusted_y_max,
        },
        "original_bounding_box": {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
        },
        "coordinate_system": "original_image_pixels",
        "x_points": _points(x_min, dpi),
        "y_points": _points(y_min, dpi),
        "width_points": _points(width, dpi),
        "height_points": _points(adjusted_height_px, dpi),
        "dpi": dpi,
        "area_points_squared": round(
            _points(width, dpi) * _points(adjusted_height_px, dpi),
            4,
        ),
    }
    if text is not None:
        value["text"] = text
    if content_type is not None:
        value["content_type"] = content_type
    if confidence is not None:
        value["text_detection_confidence"] = round(confidence, 4)

    # --- Typographic rule engine -------------------------------------------
    # Use detected foreground geometry where available, with the rule engine's
    # documented baseline estimate as a fallback for callers without an image.
    if text is not None:
        rule = evaluate_token_rule(text)
        if rule.step == RuleStep.STEP_2 and baseline_y is None:
            baseline_y = float(y_max)
        typo = compute_typographic_height(
            text,
            y0=float(y_min),
            total_height_px=float(original_height_px),
            dpi=TYPOGRAPHIC_DPI,
            baseline_y=baseline_y,
            width_px=float(measurement_width),
        )
        typo["measurement_bbox"] = (
            {
                "x_min": measurement_x_min,
                "y_min": typo["typographic_box_top"],
                "x_max": measurement_x_max,
                "y_max": typo["typographic_box_bottom"],
            }
            if typo["typographic_height_px"] > 0
            else None
        )
        value["typographic"] = typo

    return value


def save_measurement_visualization(
    image_path: str | Path,
    result: MeasurementResult,
    destination: str | Path,
) -> Path:
    """Save a side-by-side original and annotated copy; never edit the source."""
    source, original = _read_original_image(image_path)
    if (
        source.name != result.source_image
        or original.shape[1] != result.original_width
        or original.shape[0] != result.original_height
    ):
        raise ValueError("Visualization source does not match the measurement result")
    if original.ndim == 2:
        original_bgr = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    elif original.shape[2] == 4:
        original_bgr = cv2.cvtColor(original, cv2.COLOR_BGRA2BGR)
    elif original.shape[2] == 3:
        original_bgr = original.copy()
    else:
        raise ValueError("Visualization requires a grayscale, BGR, or BGRA image")

    annotated = original_bgr.copy()
    for item in result.measurements:
        color = {
            "number": (255, 0, 255),
            "alphanumeric": (0, 165, 255),
            "text": (0, 200, 0),
        }.get(item.content_type, (0, 0, 255))
        typographic = item.typographic_data
        if typographic is None:
            boxes = [
                {
                    "x_min": item.x,
                    "y_min": item.y,
                    "x_max": item.x + item.width,
                    "y_max": item.y + item.height,
                }
            ]
        elif "segments" in typographic:
            boxes = []
            for segment in typographic["segments"]:
                box = segment.get("measurement_bbox")
                top = segment.get("typographic_box_top")
                bottom = segment.get("typographic_box_bottom")
                if box is not None and top is not None and bottom is not None:
                    box = {**box, "y_min": top, "y_max": bottom}
                boxes.append(box)
        else:
            box = typographic.get("measurement_bbox")
            top = typographic.get("typographic_box_top")
            bottom = typographic.get("typographic_box_bottom")
            if box is not None and top is not None and bottom is not None:
                box = {**box, "y_min": top, "y_max": bottom}
            boxes = [box]

        for box in boxes:
            if box is None:
                continue
            x_min = int(round(box["x_min"]))
            y_min = int(round(box["y_min"]))
            x_max = int(round(box["x_max"]))
            y_max = int(round(box["y_max"]))
            cv2.rectangle(
                annotated,
                (x_min, y_min),
                (max(x_min, x_max - 1), max(y_min, y_max - 1)),
                color,
                1,
            )

    canvas = np.concatenate((original_bgr, annotated), axis=1)
    output = Path(destination)
    if output.resolve() == source.resolve():
        raise ValueError("Visualization output must not overwrite the source image")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"Could not save measurement visualization: {output}")
    return output


def save_typographic_measurement_outputs(
    image_path: str | Path,
    result: MeasurementResult,
    output_directory: str | Path,
) -> tuple[Path, Path]:
    """Write typographic measurement JSON and its side-by-side visualization."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    stem = Path(result.source_image).stem
    json_path = output / f"{stem}.json"
    visualization_path = output / f"{stem}_typographic.png"
    save_measurement_visualization(image_path, result, visualization_path)
    json_path.write_text(
        json.dumps(result.as_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return json_path, visualization_path


def save_semantic_measurement_visualization(
    image: np.ndarray,
    measurements: Sequence[dict[str, Any]],
    destination: str | Path,
    *,
    source_path: str | Path | None = None,
    include_object_ids: bool = False,
    include_labels: bool = True,
) -> Path:
    """Overlay original-coordinate semantic boxes without resizing the image."""
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("Visualization source must be a non-empty image")
    if image.ndim == 2:
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        annotated = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.shape[2] == 3:
        annotated = image.copy()
    else:
        raise ValueError("Visualization requires a grayscale, BGR, or BGRA image")

    colors = {
        "text": (0, 200, 0),
        "alphanumeric": (0, 200, 0),
        "number": (255, 0, 255),
    }
    _font = cv2.FONT_HERSHEY_SIMPLEX
    _font_thickness = 1
    image_height, image_width = annotated.shape[:2]
    for measurement in measurements:
        x, y = measurement["x"], measurement["y"]
        width, height = measurement["width"], measurement["height"]
        if (
            any(isinstance(value, bool) or not isinstance(value, int) for value in (x, y, width, height))
            or width < 1
            or height < 1
            or x < 0
            or y < 0
            or x + width > image_width
            or y + height > image_height
        ):
            raise ValueError(f"Invalid visualization measurement: {measurement}")
        content_type = measurement.get("content_type")
        color = colors.get(content_type, (80, 210, 80))
        cv2.rectangle(annotated, (x, y), (x + width - 1, y + height - 1), color, 1)
        if not include_labels:
            continue

        object_id = (
            f"{measurement.get('object_id')}: " if include_object_ids else ""
        )
        label_height = measurement.get("label_height", height)
        label = (
            f"{object_id}{measurement.get('text', '')} "
            f"{width}x{label_height}px"
        ).strip()
        font_scale = 0.32
        (text_w, text_h), baseline = cv2.getTextSize(
            label, _font, font_scale, _font_thickness
        )
        if text_w > image_width:
            font_scale *= image_width / text_w
        (text_w, text_h), baseline = cv2.getTextSize(
            label, _font, font_scale, _font_thickness
        )

        # Place the label above the box when there is room, otherwise inside.
        label_y_above = y - 2
        if label_y_above - text_h >= 0:
            label_origin = (x, label_y_above)
            bg_top = label_y_above - text_h - baseline
            bg_bottom = label_y_above + baseline
        else:
            label_origin = (x, y + text_h + 1)
            bg_top = y + 1
            bg_bottom = y + text_h + baseline + 2

        # Clamp label origin so it never runs off the right edge.
        label_x = min(label_origin[0], max(0, image_width - text_w - 1))
        label_origin = (label_x, label_origin[1])
        bg_right = min(label_x + text_w, image_width - 1)
        bg_top = max(0, bg_top)
        bg_bottom = min(bg_bottom, image_height - 1)

        # Semi-opaque black background so the label is readable over any color.
        if bg_bottom > bg_top and bg_right > label_x:
            overlay = annotated.copy()
            cv2.rectangle(overlay, (label_x, bg_top), (bg_right, bg_bottom), (0, 0, 0), cv2.FILLED)
            cv2.addWeighted(overlay, 0.55, annotated, 0.45, 0, annotated)

        cv2.putText(
            annotated,
            label,
            label_origin,
            _font,
            font_scale,
            color,
            _font_thickness,
            cv2.LINE_AA,
        )

    output = Path(destination)
    if source_path is not None and output.resolve() == Path(source_path).resolve():
        raise ValueError("Visualization output must not overwrite the source image")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), annotated):
        raise OSError(f"Could not save measurement visualization: {output}")
    return output


def _deduplicate_measurements(
    items: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep one exact box for each overlapping OCR proposal."""
    candidates = sorted(
        items,
        key=lambda item: (
            item["width"] * item["height"],
            -float(item.get("detection_confidence") or item.get("confidence") or 0),
            item["y"],
            item["x"],
        ),
    )
    unique: list[dict[str, Any]] = []
    for candidate in candidates:
        cx0, cy0 = candidate["x"], candidate["y"]
        cx1, cy1 = cx0 + candidate["width"], cy0 + candidate["height"]
        duplicate = False
        for existing in unique:
            ex0, ey0 = existing["x"], existing["y"]
            ex1, ey1 = ex0 + existing["width"], ey0 + existing["height"]
            overlap_x = max(0, min(cx1, ex1) - max(cx0, ex0))
            overlap_y = max(0, min(cy1, ey1) - max(cy0, ey0))
            intersection = overlap_x * overlap_y
            candidate_area = candidate["width"] * candidate["height"]
            existing_area = existing["width"] * existing["height"]
            smaller_area = min(candidate_area, existing_area)
            overlap_ratio = intersection / smaller_area if smaller_area else 0
            text_match = (
                str(candidate.get("text", "")).strip().casefold()
                == str(existing.get("text", "")).strip().casefold()
            )
            if overlap_ratio >= 0.95 or (text_match and overlap_ratio >= 0.65):
                duplicate = True
                break
        if not duplicate:
            unique.append(candidate)
    return sorted(unique, key=lambda item: (item["y"], item["x"]))


def save_text_measurement_visualizations(
    image: np.ndarray,
    measurements: Sequence[dict[str, Any]],
    ocr_destination: str | Path,
    refined_destination: str | Path,
    *,
    source_path: str | Path | None = None,
    include_object_ids: bool = False,
) -> tuple[Path, Path]:
    """Save OCR-proposal and refined-boundary views from the same measurements."""
    ocr_measurements = _deduplicate_measurements([
        {
            **measurement,
            "x": measurement["ocr_bbox"]["x"],
            "y": measurement["ocr_bbox"]["y"],
            "width": measurement["ocr_bbox"]["width"],
            "height": measurement["ocr_bbox"]["height"],
        }
        for measurement in measurements
    ])
    refined_measurements = _deduplicate_measurements([
        {
            **measurement,
            "height": measurement["original_height_px"],
            "label_height": measurement["adjusted_height_px"],
        }
        for measurement in measurements
    ])
    ocr_path = save_semantic_measurement_visualization(
        image,
        ocr_measurements,
        ocr_destination,
        source_path=source_path,
        include_object_ids=include_object_ids,
        include_labels=False,
    )
    refined_path = save_semantic_measurement_visualization(
        image,
        refined_measurements,
        refined_destination,
        source_path=source_path,
        include_object_ids=include_object_ids,
        include_labels=False,
    )
    return ocr_path, refined_path



# OpenCV-only detection, manual CSV labels, Excel, and colour-preserving review

def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert to 8-bit WITHOUT stretching contrast, so colours stay true."""
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        return np.rint(image / 257.0).astype(np.uint8)      # 65535 / 255 = 257
    image = image.astype(np.float32)
    if image.max() <= 1.0:
        image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)

def load_color(path: Path) -> np.ndarray:
    """Load the image as an 8-bit, 3-channel BGR array, keeping its colours.

    - 16-bit / float images are scaled to 8-bit per value (no contrast stretch).
    - Grayscale images are expanded to 3 channels.
    - Images with an alpha channel are composited onto a white background,
      so transparent areas do not turn black.
    """
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    image = _to_uint8(image)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    channels = image.shape[2]
    if channels == 4:
        alpha = image[..., 3:4].astype(np.float32) / 255.0
        bgr = image[..., :3].astype(np.float32)
        blended = bgr * alpha + 255.0 * (1.0 - alpha)
        return np.clip(blended, 0, 255).astype(np.uint8)
    if channels == 2:  # gray + alpha
        alpha = image[..., 1].astype(np.float32) / 255.0
        gray = image[..., 0].astype(np.float32)
        blended = gray * alpha + 255.0 * (1.0 - alpha)
        return cv2.cvtColor(np.clip(blended, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return image

def load_gray(path: Path) -> np.ndarray:
    """Gray copy used ONLY inside detection/measurement. Never saved."""
    return cv2.cvtColor(load_color(path), cv2.COLOR_BGR2GRAY)

def is_effectively_gray(bgr: np.ndarray) -> bool:
    """True when B, G and R are identical everywhere (no real colour)."""
    if bgr.ndim == 2:
        return True
    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    return bool(np.array_equal(b, g) and np.array_equal(g, r))

def detect_opencv_text_regions(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Candidate text boxes (x_min, y_min, x_max, y_max) in reading order."""
    image_height = gray.shape[0]
    edges = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))
    _, mask = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (DETECT_CLOSE_W, DETECT_CLOSE_H))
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
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes

def is_vertical(box: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = box
    return (y1 - y0) > VERTICAL_ASPECT_RATIO * (x1 - x0)

def _ink_mask(work: np.ndarray, inner: tuple[int, int, int, int]) -> np.ndarray:
    """Ink mask (255 = ink). The Otsu threshold is computed inside the text box only."""
    lx0, ly0, lx1, ly1 = inner
    region = work[ly0:ly1, lx0:lx1]
    if region.size == 0 or int(region.min()) == int(region.max()):
        return np.zeros(work.shape, dtype=np.uint8)
    threshold, _ = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark_share = float(np.mean(region <= threshold))
    mask = work <= threshold if dark_share < 0.5 else work > threshold
    return np.where(mask, 255, 0).astype(np.uint8)

def _word_box(ink: np.ndarray, inner: tuple[int, int, int, int]):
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

def refine_box(gray: np.ndarray, detected: tuple[int, int, int, int]):
    """Shrink a detected box to its ink. Returns (box in original pixels, refined?)."""
    x0, y0, x1, y1 = detected
    full_h, full_w = gray.shape
    pad = max(1, round(CROP_PAD_RATIO * min(x1 - x0, y1 - y0)))
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(full_w, x1 + pad), min(full_h, y1 + pad)
    crop = gray[py0:py1, px0:px1]

    vertical = is_vertical(detected)
    if vertical:
        work = np.ascontiguousarray(crop.T)
        inner = (y0 - py0, x0 - px0, y1 - py0, x1 - px0)
    else:
        work = crop
        inner = (x0 - px0, y0 - py0, x1 - px0, y1 - py0)

    box = _word_box(_ink_mask(work, inner), inner)
    if box is None:
        return detected, False
    bx0, by0, bx1, by1 = box
    if vertical:  # undo the transpose
        return (px0 + by0, py0 + bx0, px0 + by1, py0 + bx1), True
    return (px0 + bx0, py0 + by0, px0 + bx1, py0 + by1), True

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
    """Give each region the text from the nearest label row (within LABEL_MATCH_PX)."""
    for region in regions:
        region["text"] = ""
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

def _char_class(char: str) -> str:
    if char.isupper() or char.isdigit():
        return "capital"
    if char in ASCENDERS:
        return "ascender"
    if char in DESCENDERS:
        return "descender"
    if char.islower():
        return "x_height"
    return "other"

def select_height_character(text: str) -> tuple[str | None, str]:
    """Character that represents the word, and the rule that picked it.

    The reported height is the whole word's ink height. This choice is recorded
    for reference so you can see which letter the rules would treat as typical.
    """
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return None, "no_text"
    classes = [_char_class(c) for c in chars]
    if classes[0] == "capital":
        return chars[0], "rule_1_capital_start"
    for index, cls in enumerate(classes):
        if index > 0 and cls == "capital":
            return chars[index], "rule_1b_capital_in_middle"
    for index, cls in enumerate(classes):
        if cls in ("ascender", "descender"):
            return chars[index], "rule_2_4_first_ascender_or_descender"
    for index, cls in enumerate(classes):
        if cls == "x_height":
            return chars[index], "rule_5_x_height_only"
    return chars[0], "rule_6_fallback_first_character"

def _pt(pixels: int, dpi: float) -> float:
    return round(pixels * POINTS_PER_INCH / dpi, 4)

def run_pipeline(image_path: Path, dpi: float, label_rows: list[dict[str, str]]) -> dict[str, Any]:
    gray = load_gray(image_path)                       # gray copy for detection only
    image_height, image_width = gray.shape
    boxes = detect_opencv_text_regions(gray)                  # step 2

    regions: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for detected in boxes:
        refined, refine_applied = refine_box(gray, detected)   # step 4
        rx0, ry0, rx1, ry1 = refined
        width, height = rx1 - rx0, ry1 - ry0
        if width < 1 or height < 1:
            skipped.append({"reason": "empty_after_refinement", "detected_box": detected})
            continue

        vertical = is_vertical(detected)
        text_height_px = width if vertical else height  # across the reading direction
        regions.append({                                # step 5
            "object_id": len(regions) + 1,
            "orientation": "vertical" if vertical else "horizontal",
            "x": rx0,
            "y": ry0,
            "width": width,
            "height": height,
            "text_height_px": text_height_px,
            "text_height_pt": _pt(text_height_px, dpi),
            "width_pt": _pt(width, dpi),
            "height_pt": _pt(height, dpi),
            "x_pt": _pt(rx0, dpi),
            "y_pt": _pt(ry0, dpi),
            "refine_applied": refine_applied,
            "detected_box": {"x_min": detected[0], "y_min": detected[1],
                             "x_max": detected[2], "y_max": detected[3]},
            "refined_box": {"x_min": rx0, "y_min": ry0, "x_max": rx1, "y_max": ry1},
        })

    attach_labels(regions, label_rows)                 # step 3
    for region in regions:
        selected, rule = select_height_character(region["text"])
        region["selected_character"] = selected
        region["selection_rule"] = rule

    return {
        "source_image": image_path.name,
        "original_width": int(image_width),
        "original_height": int(image_height),
        "dpi": dpi,
        "points_per_inch": POINTS_PER_INCH,
        "detection_engine": "opencv",
        "text_source": "labels_csv",
        "refinement_engine": "opencv",
        "regions": regions,
        "skipped": skipped,
    }

def _box_text(box: dict[str, int]) -> str:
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

    headers = ["ID", "Text", "X (px)", "Y (px)", "Width (px)", "Height (px)",
               "Text height (px)", "Text height (pt)", "Orientation",
               "Selected character", "Selection rule", "Detected box", "Refined box"]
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
            region["object_id"], region["text"],
            region["x"], region["y"], region["width"], region["height"],
            region["text_height_px"],
            f"=G{r}*72/$B$3",                       # live formula: px to pt
            region["orientation"], region["selected_character"],
            region["selection_rule"],
            _box_text(region["detected_box"]), _box_text(region["refined_box"]),
        ]
        for col, value in enumerate(values, 1):
            cell = ws.cell(row=r, column=col, value=value)
            cell.font = FORMULA_FONT if col == 8 else INPUT_FONT
        ws.cell(row=r, column=8).number_format = "0.00"

    widths = [6, 26, 9, 9, 11, 11, 14, 14, 12, 12, 30, 26, 26]
    for index, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(index)].width = width
    ws.freeze_panes = "C6"

    skip_ws = wb.create_sheet("Skipped")
    for col, name in enumerate(["Reason", "Detected box"], 1):
        cell = skip_ws.cell(row=1, column=col, value=name)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
    for index, item in enumerate(result["skipped"], 2):
        skip_ws.cell(row=index, column=1, value=item["reason"]).font = INPUT_FONT
        d = item["detected_box"]
        skip_ws.cell(row=index, column=2,
                     value=f"({d[0]}, {d[1]}) to ({d[2]}, {d[3]})").font = INPUT_FONT
    for index, width in enumerate([24, 30], 1):
        skip_ws.column_dimensions[get_column_letter(index)].width = width

    destination.parent.mkdir(parents=True, exist_ok=True)
    wb.save(destination)
    return destination

def save_reviewed(image_path: Path, result: dict[str, Any], destination: Path) -> Path:
    annotated = load_color(image_path)        # colour BGR, never gray
    font = cv2.FONT_HERSHEY_SIMPLEX
    for region in result["regions"]:
        b = region["refined_box"]
        cv2.rectangle(annotated, (b["x_min"], b["y_min"]),
                      (b["x_max"] - 1, b["y_max"] - 1), (0, 200, 0), 1)
        name = region["text"] or f"#{region['object_id']}"
        label = f"{name} {region['text_height_px']}px"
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

def report_colour(image_path: Path, reviewed_path: Path) -> None:
    """Print whether the input and the saved reviewed image are colour or gray."""
    source = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    saved = cv2.imread(str(reviewed_path), cv2.IMREAD_UNCHANGED)
    src_channels = 1 if source.ndim == 2 else source.shape[2]
    out_channels = 1 if saved.ndim == 2 else saved.shape[2]
    src_gray = is_effectively_gray(load_color(image_path))
    print(f"Colour check: input channels={src_channels}, "
          f"input has colour={'NO (input itself is gray)' if src_gray else 'YES'}")
    print(f"Colour check: reviewed channels={out_channels}")
    if src_gray:
        print("NOTE: the input image has no colour (R=G=B everywhere), "
              "so the reviewed copy can only be gray plus the coloured boxes.")



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure image text using OCR or OpenCV with manual CSV labels."
    )
    parser.add_argument("image", type=Path, help="Original source image")
    parser.add_argument(
        "--engine", choices=("ocr", "opencv"), default="ocr",
        help="OCR recognition or OpenCV detection with manually supplied CSV labels",
    )
    parser.add_argument("--output", type=Path, help="Write JSON to this path (OCR mode)")
    parser.add_argument("--visualization", type=Path, help="Save an annotated image (OCR mode)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Output directory for OpenCV mode")
    parser.add_argument("--dpi", type=float, default=DEFAULT_DPI)
    parser.add_argument("--roi", nargs=4, type=int,
                        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Half-open ROI in original-image coordinates (OCR mode)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.engine == "opencv":
        if not np.isfinite(args.dpi) or args.dpi <= 0:
            raise ValueError("--dpi must be a finite positive number")
        out_dir = args.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = args.image.stem
        labels_file = out_dir / f"{stem}_labels.csv"
        json_path = out_dir / f"{stem}_measurements.json"
        excel_path = out_dir / f"{stem}_measurements.xlsx"
        reviewed_path = out_dir / REVIEWED_SUBDIR / f"{stem}_reviewed.png"

        label_rows = read_labels(labels_file) if labels_file.exists() else []
        result = run_pipeline(args.image, args.dpi, label_rows)
        if not labels_file.exists():
            write_label_template(result["regions"], labels_file)

        json_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        write_excel(result, excel_path)
        save_reviewed(args.image, result, reviewed_path)
        labelled = sum(1 for region in result["regions"] if region["text"])
        print(f"Regions: {len(result['regions'])}  With text: {labelled}  "
              f"Skipped: {len(result['skipped'])}")
        print(f"Labels:   {labels_file}")
        print(f"JSON:     {json_path}")
        print(f"Excel:    {excel_path}")
        print(f"Reviewed: {reviewed_path}")
        report_colour(args.image, reviewed_path)
        return 0

    if args.output is not None and args.output.resolve() == args.image.resolve():
        raise ValueError("JSON output must not overwrite the source image")
    if args.visualization is not None and args.visualization.resolve() == args.image.resolve():
        raise ValueError("Visualization output must not overwrite the source image")
    if (args.output is not None and args.visualization is not None
            and args.output.resolve() == args.visualization.resolve()):
        raise ValueError("JSON output and visualization must use different paths")

    roi = tuple(args.roi) if args.roi is not None else None
    result = measure_text_image(args.image, dpi=args.dpi, roi=roi)
    if args.visualization is not None:
        save_measurement_visualization(args.image, result, args.visualization)
    output = json.dumps(result.as_dict(), indent=2, ensure_ascii=False) + "\n"
    if args.output is None:
        print(output, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
