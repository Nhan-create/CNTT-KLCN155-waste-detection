"""Kiểm thử danh mục 10 lớp rác chuẩn, nhãn tiếng Việt và các phép biến đổi tọa độ khung bao."""

from __future__ import annotations

import pytest
from PIL import Image

from src.app.presentation import present_label
from src.data.schema import CLASS_NAMES, canonicalize_label
from src.detection.coordinates import (
    clip_and_validate_box,
    ensure_exif_orientation,
    letterbox_image,
    padded_crop_box,
    scale_coords_back,
    tile_to_image,
)
from src.detection.schema import DETECTION_CLASS_NAMES, map_source_label
from src.detection.types import BoundingBox, Detection, DetectionResult
from src.detection.visualization import detection_label, draw_detections


def test_ten_canonical_waste_classes() -> None:
    expected = (
        "battery",
        "biological",
        "cardboard",
        "clothes",
        "glass",
        "metal",
        "paper",
        "plastic",
        "shoes",
        "trash",
    )
    assert CLASS_NAMES == expected
    assert DETECTION_CLASS_NAMES == expected
    for index, class_id in enumerate(expected):
        assert detection_label(class_id)
        assert detection_label(index)
        assert present_label(class_id).display_name


def test_label_normalization_and_mapping() -> None:
    assert canonicalize_label("  Plastic-Cup ") == "plastic_cup"
    assert map_source_label("garbage_v2", "battery") == "battery"
    assert map_source_label("vn_trash", "pet") == "plastic"
    assert map_source_label("vn_trash", "alu") == "metal"


def test_bounding_box_clip_and_letterbox_roundtrip() -> None:
    image = Image.new("RGB", (400, 200), (120, 130, 140))
    letterboxed, scale, pad = letterbox_image(image, target_size=640)
    assert letterboxed.size == (640, 640)

    box_in_letterbox = BoundingBox(
        100 * scale + pad[0],
        50 * scale + pad[1],
        300 * scale + pad[0],
        150 * scale + pad[1],
    )
    restored = scale_coords_back([box_in_letterbox], scale, pad, image.size)
    assert len(restored) == 1
    assert restored[0].x1 == pytest.approx(100.0)
    assert restored[0].y1 == pytest.approx(50.0)
    assert restored[0].x2 == pytest.approx(300.0)
    assert restored[0].y2 == pytest.approx(150.0)


def test_tile_to_image_and_padded_crop() -> None:
    mapped = tile_to_image((10, 20, 60, 80), offset=(100, 50), image_size=(300, 200))
    assert mapped == BoundingBox(110.0, 70.0, 160.0, 130.0)
    assert clip_and_validate_box((350, 10, 400, 50), 300, 200) is None

    crop_bounds = padded_crop_box(mapped, 300, 200, pad_ratio=0.10)
    assert crop_bounds == (105, 64, 165, 136)


def test_draw_detections_produces_annotated_rgb_image() -> None:
    image = ensure_exif_orientation(Image.new("RGB", (200, 150), (240, 240, 240)))
    result = DetectionResult(
        detections=(
            Detection(7, "plastic", 0.88, BoundingBox(20, 25, 120, 110)),
        ),
        image_width=200,
        image_height=150,
        inference_ms=12.5,
    )
    rendered = draw_detections(image, result, style="highlight")
    assert rendered.size == (200, 150)
    assert rendered.mode == "RGB"
