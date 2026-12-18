"""Generate full-image coordinate maps for processed images."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

COLORS = {
    "chart_crop": (0, 200, 255),
    "chart_detection": (255, 115, 0),
    "plot_area": (180, 80, 240),
    "x_axis_ocr": (30, 120, 255),
    "y_axis_ocr": (255, 45, 115),
    "non_chart_crop": (255, 180, 0),
    "non_chart_text": (0, 190, 90),
}
CSV_FIELDS = [
    "kind", "chart_id", "axis", "item_id", "text", "content_type",
    "local_x1", "local_y1", "width", "height",
    "full_x1", "full_y1", "full_x2_exclusive", "full_y2_exclusive",
    "valid_in_image",
]


def _is_valid_box(
    box: tuple[float, float, float, float], size: tuple[int, int]
) -> bool:
    x1, y1, x2, y2 = box
    width, height = size
    return (
        x1 >= 0
        and y1 >= 0
        and x2 > x1
        and y2 > y1
        and x2 <= width
        and y2 <= height
    )


def _add_box(
    rows: list[dict[str, Any]],
    image_size: tuple[int, int],
    kind: str,
    box: tuple[float, float, float, float],
    *,
    chart_id: Any = "",
    axis: str = "",
    item_id: str = "",
    text: str = "",
    content_type: str = "",
    local: tuple[float, float, float, float] | None = None,
) -> None:
    x1, y1, x2, y2 = box
    row: dict[str, Any] = {
        "kind": kind,
        "chart_id": chart_id,
        "axis": axis,
        "item_id": item_id,
        "text": text,
        "content_type": content_type,
        "local_x1": "",
        "local_y1": "",
        "width": "",
        "height": "",
        "full_x1": x1,
        "full_y1": y1,
        "full_x2_exclusive": x2,
        "full_y2_exclusive": y2,
        "valid_in_image": _is_valid_box(box, image_size),
    }
    if local is not None:
        row.update(
            {
                "local_x1": local[0],
                "local_y1": local[1],
                "width": local[2],
                "height": local[3],
            }
        )
    rows.append(row)


def _box_from_measurement(item: dict[str, Any]) -> tuple[int, int, int, int] | None:
    bbox = item.get("bounding_box") or {}
    if all(key in bbox for key in ("x_min", "y_min", "x_max", "y_max")):
        return tuple(int(bbox[key]) for key in ("x_min", "y_min", "x_max", "y_max"))
    if all(key in item for key in ("x", "y", "width", "height")):
        x, y = int(item["x"]), int(item["y"])
        return x, y, x + int(item["width"]), y + int(item["height"])
    return None


def _coordinate_rows(
    data: dict[str, Any], image_size: tuple[int, int]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chart in data.get("charts", []) or []:
        chart_id = chart.get("chart_id", "")
        crop = chart.get("crop_bounding_box") or []
        if len(crop) == 4:
            crop_box = tuple(int(value) for value in crop)
            _add_box(rows, image_size, "chart_crop", crop_box, chart_id=chart_id)
        else:
            crop_box = ()

        detection = chart.get("bounding_box")
        if isinstance(detection, (list, tuple)) and len(detection) == 4:
            _add_box(
                rows,
                image_size,
                "chart_detection",
                tuple(int(value) for value in detection),
                chart_id=chart_id,
            )

        plot = chart.get("plot_area") or {}
        if len(crop_box) == 4 and all(
            key in plot for key in ("left", "top", "right", "bottom")
        ):
            offset_x, offset_y = crop_box[:2]
            left, top, right, bottom = (
                float(plot[key]) for key in ("left", "top", "right", "bottom")
            )
            _add_box(
                rows,
                image_size,
                "plot_area",
                (
                    math.floor(offset_x + left),
                    math.floor(offset_y + top),
                    math.ceil(offset_x + right),
                    math.ceil(offset_y + bottom),
                ),
                chart_id=chart_id,
                local=(left, top, right - left, bottom - top),
            )

        if len(crop_box) < 2:
            continue
        offset_x, offset_y = crop_box[:2]
        for axis, key in (("X", "x_tick_ocr"), ("Y", "y_tick_ocr")):
            kind = "x_axis_ocr" if axis == "X" else "y_axis_ocr"
            for index, item in enumerate(chart.get(key, []) or [], 1):
                bbox = item.get("bbox_in_crop") or {}
                if not all(
                    name in bbox for name in ("x", "y", "width", "height")
                ):
                    continue
                x, y, width, height = (
                    int(bbox[name]) for name in ("x", "y", "width", "height")
                )
                _add_box(
                    rows,
                    image_size,
                    kind,
                    (
                        offset_x + x,
                        offset_y + y,
                        offset_x + x + width,
                        offset_y + y + height,
                    ),
                    chart_id=chart_id,
                    axis=axis,
                    item_id=f"C{chart_id}-{axis}{index:02d}",
                    text=str(item.get("text", "")),
                    content_type=str(item.get("content_type", "")),
                    local=(x, y, width, height),
                )

    for index, region in enumerate(data.get("non_chart_detections", []) or [], 1):
        bbox = region.get("crop_bounding_box") or {}
        if all(key in bbox for key in ("x1", "y1", "x2", "y2")):
            _add_box(
                rows,
                image_size,
                "non_chart_crop",
                tuple(int(bbox[key]) for key in ("x1", "y1", "x2", "y2")),
                item_id=f"NC{index}",
                text=str(region.get("class_name", "")),
                content_type=str(region.get("object_name", "")),
            )

    for item in data.get("measurements", []) or []:
        box = _box_from_measurement(item)
        if box is None:
            continue
        _add_box(
            rows,
            image_size,
            "non_chart_text",
            box,
            item_id=f"T{item.get('object_id', '')}",
            text=str(item.get("text", "")),
            content_type=str(item.get("content_type", "")),
        )
    return rows


def _draw_box(
    draw: ImageDraw.ImageDraw,
    row: dict[str, Any],
    image_size: tuple[int, int],
    color: tuple[int, int, int],
    label: str | None,
    thickness: int,
    font: ImageFont.ImageFont,
) -> None:
    image_width, image_height = image_size
    x1, y1, x2, y2 = (
        int(row[key])
        for key in ("full_x1", "full_y1", "full_x2_exclusive", "full_y2_exclusive")
    )
    draw.rectangle(
        (x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)),
        outline=color,
        width=thickness,
    )
    if not label:
        return
    bounds = draw.textbbox((0, 0), label, font=font)
    text_width, text_height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    label_x = min(x1, max(0, image_width - text_width - 6))
    label_y = (
        y1 - text_height - 6
        if y1 - text_height - 6 >= 0
        else min(image_height - text_height - 6, y1 + 2)
    )
    draw.rectangle(
        (label_x, label_y, label_x + text_width + 6, label_y + text_height + 4),
        fill=(0, 0, 0),
    )
    draw.text((label_x + 3, label_y + 1), label, font=font, fill=color)


def _render_overlay(
    original: Image.Image, stem: str, rows: list[dict[str, Any]], axis_count: int
) -> Image.Image:
    width, height = original.size
    canvas = Image.new("RGB", (width, height + 80), (24, 30, 40))
    canvas.paste(original, (0, 0))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    for row in rows:
        if not row["valid_in_image"]:
            continue
        kind = row["kind"]
        label = None
        if kind in ("chart_crop", "chart_detection", "plot_area"):
            label = f"C{row['chart_id']} {kind.replace('_', ' ')}"
        elif kind == "non_chart_crop":
            label = f"{row['item_id']} crop"
        thickness = (
            3 if kind == "chart_crop" else (1 if kind == "non_chart_text" else 2)
        )
        _draw_box(draw, row, (width, height), COLORS[kind], label, thickness, font)

    legend = [
        ("Chart crop", "chart_crop"),
        ("Detection", "chart_detection"),
        ("Plot area", "plot_area"),
        ("X OCR", "x_axis_ocr"),
        ("Y OCR", "y_axis_ocr"),
        ("Non-chart crop", "non_chart_crop"),
        ("OCR text", "non_chart_text"),
    ]
    x, y = 14, height + 10
    for label, kind in legend:
        draw.rectangle((x, y, x + 16, y + 16), fill=COLORS[kind])
        draw.text((x + 21, y), label, font=font, fill=(245, 245, 245))
        x += 26 + int(draw.textlength(label, font=font))
    draw.text(
        (14, height + 48),
        f"{stem} | {width} x {height}px | {axis_count} mapped chart OCR boxes | coordinates in CSV",
        font=font,
        fill=(245, 245, 245),
    )
    return canvas


def save_coordinate_map(
    image_path: str | Path,
    data: dict[str, Any],
    output_directory: str | Path,
) -> tuple[Path, Path]:
    """Write an annotated full-image PNG and a CSV of mapped coordinates."""
    source_path = Path(image_path)
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as source:
        original = source.convert("RGB")

    rows = _coordinate_rows(data, original.size)
    axis_count = sum(row["kind"] in ("x_axis_ocr", "y_axis_ocr") for row in rows)
    png_path = output_path / f"{source_path.stem}_coordinate_map.png"
    csv_path = output_path / f"{source_path.stem}_coordinates.csv"
    expected_size = (
        data.get("image_width", original.width),
        data.get("image_height", original.height),
    )
    if expected_size != original.size:
        raise ValueError(
            f"JSON/image dimension mismatch for {source_path.name}: "
            f"{expected_size} != {original.size}"
        )
    _render_overlay(original, source_path.stem, rows, axis_count).save(png_path)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return png_path, csv_path
