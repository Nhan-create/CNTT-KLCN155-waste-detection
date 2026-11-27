"""Draw Vietnamese class labels and confidence onto detection boxes."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.detection.types import DetectionResult
from src.app.presentation import COLOR_BY_CLASS, present_label

DETECTION_CLASS_NAMES_VI = (
    "Pin",
    "Rác hữu cơ",
    "Bìa carton",
    "Quần áo",
    "Thủy tinh",
    "Kim loại",
    "Giấy",
    "Nhựa",
    "Giày dép",
    "Rác khác",
)

DETECTION_DISPLAY_NAMES = {
    "battery": "Pin",
    "biological": "Rác hữu cơ",
    "cardboard": "Bìa carton",
    "clothes": "Quần áo",
    "glass": "Thủy tinh",
    "metal": "Kim loại",
    "paper": "Giấy",
    "plastic": "Nhựa",
    "shoes": "Giày dép",
    "trash": "Rác khác",
    # Legacy aliases
    "organic": "Rác hữu cơ",
    "hazardous": "Rác nguy hại",
}

DETECTION_COLORS = {
    **COLOR_BY_CLASS,
    "battery": "#DC2626",      # Red
    "biological": "#16A34A",   # Green
    "cardboard": "#D97706",    # Amber/Brown
    "clothes": "#9333EA",      # Purple
    "glass": "#0284C7",        # Sky Blue
    "metal": "#475569",        # Slate
    "paper": "#2563EB",        # Blue
    "plastic": "#EA580C",      # Orange
    "shoes": "#0D9488",        # Teal
    "trash": "#64748B",        # Gray
    "organic": "#15803D",
    "hazardous": "#B91C1C",
}

CLASS_INDEX_MAP = {
    0: "battery",
    1: "biological",
    2: "cardboard",
    3: "clothes",
    4: "glass",
    5: "metal",
    6: "paper",
    7: "plastic",
    8: "shoes",
    9: "trash",
}


def detection_label(class_id: str | int) -> str:
    """Use the 10-class Vietnamese labels without changing phase-1 classification labels.

    Supports both class name strings and integer indices (0..9).
    """
    if isinstance(class_id, int):
        if 0 <= class_id < len(DETECTION_CLASS_NAMES_VI):
            return DETECTION_CLASS_NAMES_VI[class_id]
        return f"Lớp {class_id}"
    return DETECTION_DISPLAY_NAMES.get(class_id, present_label(class_id).display_name)


def _label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # TrueType fonts cover Vietnamese diacritics on common Windows/Linux hosts.
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _rgb_color(class_id: str | int) -> tuple[int, int, int]:
    if isinstance(class_id, int):
        class_id = CLASS_INDEX_MAP.get(class_id, "trash")
    value = DETECTION_COLORS.get(class_id, "#64748B").lstrip("#")
    return tuple(int(value[index : index + 2], 16) for index in (0, 2, 4))


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def draw_detections(
    image: Image.Image, result: DetectionResult, style: str = "box"
) -> Image.Image:
    """Return a copy with readable annotations for every detection.

    Draws sharp, rectangular bounding boxes and non-overlapping Vietnamese label tags.
    Does not draw obscuring contour masks over objects.
    """
    canvas = ImageOps.exif_transpose(image).convert("RGB")
    min_side = min(canvas.size)
    line_width = max(2, round(min_side / 210))
    font_size = max(15, round(min_side / 30))
    font = _label_font(font_size)
    padding = max(4, line_width)

    # Optional subtle fill for highlight style, without obscuring the object
    if style in ("highlight", "contour"):
        np_canvas = np.array(canvas)
        overlay = np_canvas.copy()
        for detection in result.detections:
            box = detection.box.clip(*canvas.size) or detection.box.clamp(*canvas.size)
            x1, y1, x2, y2 = round(box.x1), round(box.y1), round(box.x2), round(box.y2)
            color = _rgb_color(detection.class_id)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, 0.15, np_canvas, 0.85, 0, np_canvas)
        canvas = Image.fromarray(np_canvas)

    draw = ImageDraw.Draw(canvas)
    placed_labels: list[tuple[int, int, int, int]] = []
    for detection in result.detections:
        box = detection.box.clip(*canvas.size) or detection.box.clamp(*canvas.size)
        color = _rgb_color(detection.class_id)
        coordinates = (round(box.x1), round(box.y1), round(box.x2), round(box.y2))

        draw.rectangle(coordinates, outline=color, width=line_width)

        label = detection_label(detection.class_id)
        text = f"{label} {detection.confidence:.0%}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_width = right - left
        text_height = bottom - top
        tag_w = text_width + padding * 2
        tag_h = text_height + padding * 2

        label_x = max(0, min(coordinates[0], canvas.width - tag_w))
        candidates_y = [
            max(0, coordinates[1] - tag_h),
            min(canvas.height - tag_h, coordinates[1] + line_width),
            min(canvas.height - tag_h, max(0, coordinates[3] - tag_h)),
        ]
        chosen_bg = None
        for cy in candidates_y:
            cand = (label_x, cy, min(canvas.width, label_x + tag_w), min(canvas.height, cy + tag_h))
            if not any(_rects_overlap(cand, prev) for prev in placed_labels):
                chosen_bg = cand
                break
        if chosen_bg is None:
            cy = candidates_y[0]
            for step in range(1, 8):
                ny = min(canvas.height - tag_h, cy + step * (tag_h + 2))
                cand = (label_x, ny, min(canvas.width, label_x + tag_w), min(canvas.height, ny + tag_h))
                if not any(_rects_overlap(cand, prev) for prev in placed_labels):
                    chosen_bg = cand
                    break
        if chosen_bg is None:
            cy = candidates_y[0]
            chosen_bg = (label_x, cy, min(canvas.width, label_x + tag_w), min(canvas.height, cy + tag_h))

        placed_labels.append(chosen_bg)
        draw.rectangle(chosen_bg, fill=color)
        draw.text(
            (chosen_bg[0] + padding, chosen_bg[1] + padding - top),
            text,
            fill=(255, 255, 255),
            font=font,
        )
    return canvas
