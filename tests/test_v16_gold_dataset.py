"""Unit tests for Task 5 dataset builder & scarce-class reinforcement helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from scripts.build_v16_gold_dataset import (
    dedup_garment_overlaps,
    evaluate_dataset_gates,
    link_or_resize_image,
    write_dataset_yaml,
)
from scripts.reinforce_v16_scarce_pack import (
    harmonize_and_blend_cutout,
    has_hard_distractor,
)
from src.detection.schema import DETECTION_CLASS_NAMES


def test_evaluate_dataset_gates_pass_and_failures() -> None:
    full_cls = {n: 1500 for n in DETECTION_CLASS_NAMES}
    assert (
        evaluate_dataset_gates(
            train_images=6200,
            protected_exact_leaks=0,
            protected_near_leaks=0,
            schema_error_count=0,
            oversized_count=0,
            free_gb=32.5,
            class_boxes=full_cls,
        )
        == []
    )

    low_cls = dict(full_cls)
    low_cls["biological"] = 800
    errs = evaluate_dataset_gates(
        train_images=3500,
        protected_exact_leaks=1,
        protected_near_leaks=2,
        schema_error_count=1,
        oversized_count=3,
        free_gb=15.0,
        class_boxes=low_cls,
    )
    assert len(errs) == 6


def test_link_or_resize_image_and_yaml(tmp_path: Path) -> None:
    src_small = tmp_path / "small.jpg"
    Image.new("RGB", (400, 300), (60, 100, 140)).save(src_small, quality=90)
    dst_small = tmp_path / "out_small.jpg"
    mode, w, h, _ = link_or_resize_image(src_small, dst_small, max_side=1280)
    assert mode in ("hardlink", "copy")
    assert (w, h) == (400, 300)

    src_big = tmp_path / "big.jpg"
    Image.new("RGB", (2400, 1600), (80, 90, 100)).save(src_big, quality=90)
    dst_big = tmp_path / "out_big.jpg"
    mode2, w2, h2, _ = link_or_resize_image(src_big, dst_big, max_side=1280)
    assert mode2 == "resized_jpg"
    assert max(w2, h2) == 1280

    yp = write_dataset_yaml(tmp_path)
    txt = yp.read_text(encoding="utf-8")
    assert "nc: 10" in txt
    assert "9: trash" in txt


def test_distractor_filter_and_harmonize_blend() -> None:
    assert has_hard_distractor([(None, 0.42, (0, 0, 50, 50), "cooked meal")])
    assert not has_hard_distractor([(7, 0.80, (0, 0, 50, 50), "plastic bottle")])
    assert not has_hard_distractor([(None, 0.12, (0, 0, 50, 50), "book")], conf_thr=0.30)

    bg = np.full((120, 120, 3), 100, dtype=np.uint8)
    fg = np.full((40, 40, 3), 200, dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=np.float32)
    mask[8:32, 8:32] = 1.0
    blended = harmonize_and_blend_cutout(bg.copy(), fg, mask, 30, 30)
    # Center of cutout should change while outer background remains untouched
    assert int(blended[50, 50, 0]) > 110
    assert int(blended[5, 5, 0]) == 100


def test_dedup_garment_overlaps() -> None:
    # Single garment image: clothes(3) with spurious overlapping cardboard(2) and plastic(7)
    boxes = [
        (3, 0.5, 0.5, 0.6, 0.7),
        (2, 0.5, 0.52, 0.5, 0.5),
        (7, 0.5, 0.5, 0.55, 0.65),
        (0, 0.1, 0.1, 0.08, 0.08),  # unrelated battery far away -> keep
    ]
    cleaned = dedup_garment_overlaps(boxes, is_single_item_source=True)
    assert [b[0] for b in cleaned] == [3, 0]
    # Multi-object street pile source -> untouched
    assert len(dedup_garment_overlaps(boxes, is_single_item_source=False)) == 4
