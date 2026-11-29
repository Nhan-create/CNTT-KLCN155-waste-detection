"""Unit tests for V16 Gold Benchmark verification and COCO mAP evaluation tooling."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from scripts.eval_on_gold import evaluate_predictions
from scripts.verify_gold_benchmark import audit_split, find_cross_overlap
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.types import BoundingBox, Detection


def test_evaluate_predictions_perfect_and_hard_negative() -> None:
    gt = [
        [
            Detection(7, "plastic", 1.0, BoundingBox(10, 10, 100, 100)),
            Detection(9, "trash", 1.0, BoundingBox(120, 20, 260, 200)),
        ],
        [],  # Hard Negative image
    ]
    preds = [
        [
            Detection(7, "plastic", 0.90, BoundingBox(10, 10, 100, 100)),
            Detection(9, "trash", 0.85, BoundingBox(120, 20, 260, 200)),
        ],
        [Detection(3, "clothes", 0.40, BoundingBox(5, 5, 50, 50))],  # FP on HN
    ]
    res = evaluate_predictions(gt, preds, conf_thr=0.28)
    assert res["map50"] == 1.0
    assert res["map50_95"] == 1.0
    assert res["min_class_recall"] == 1.0
    assert res["hard_negatives"]["num_images"] == 1
    assert res["hard_negatives"]["images_with_fp"] == 1
    assert res["hard_negatives"]["fp_image_rate"] == 1.0


def test_verify_gold_benchmark_catches_exact_overlap(tmp_path: Path) -> None:
    for split in ("val", "test"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
    im = Image.new("RGB", (128, 128), (40, 120, 200))
    im.save(tmp_path / "images" / "val" / "a.jpg")
    im.save(tmp_path / "images" / "test" / "b.jpg")
    (tmp_path / "labels" / "val" / "a.txt").write_text("7 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    (tmp_path / "labels" / "test" / "b.txt").write_text("7 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    v = audit_split("val", tmp_path / "images" / "val", tmp_path / "labels" / "val")
    t = audit_split("test", tmp_path / "images" / "test", tmp_path / "labels" / "test")
    assert v["schema_error_count"] == 0
    assert t["schema_error_count"] == 0
    assert v["class_boxes"]["plastic"] == 1
    assert set(v["class_boxes"].keys()) == set(DETECTION_CLASS_NAMES)
    exact, near = find_cross_overlap(v["sha_map"], v["dhash_map"], t["sha_map"], t["dhash_map"])
    assert len(exact) == 1
    assert len(near) == 1
