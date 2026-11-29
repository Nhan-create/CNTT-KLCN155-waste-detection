"""Unit tests for Task 3 source audit decision logic (synthetic drop, distractor reject, partial label)."""

from __future__ import annotations

from scripts.audit_existing_sources_v16 import classify_source_bucket, evaluate_image_audit


def test_source_bucket_classification() -> None:
    assert classify_source_bucket("v15binpack_0000") == "v15binpack_synthetic"
    assert classify_source_bucket("v15dense_pile_0001") == "v15dense_synthetic"
    assert classify_source_bucket("v5_e1638__taco_1224") == "taco"
    assert classify_source_bucket("gc3v15_07176") == "keremberke_gc3"
    assert classify_source_bucket("t8aux_task8g_0197") == "task8"
    assert classify_source_bucket("wm_hardneg_asphalt_road_002") == "hard_negative"


def test_audit_drops_broken_synthetic_and_distractor_poison() -> None:
    # Broken synthetic always dropped
    keep, reason = evaluate_image_audit("v15binpack_synthetic", [(7, (10, 10, 100, 100))], [], width=640, height=480)
    assert not keep and reason == "drop_broken_synthetic"

    # task8 truck headlight mislabeled as glass -> dropped by distractor conflict
    gt_headlight = [(4, (100, 200, 300, 350))]
    preds_headlight = [(None, 0.72, (95, 195, 305, 355), "car headlight")]
    keep, reason = evaluate_image_audit("task8", gt_headlight, preds_headlight, width=640, height=480)
    assert not keep and reason == "drop_distractor_mismatch"

    # GC3 fresh croissant mislabeled as biological -> dropped
    gt_food = [(1, (50, 50, 250, 250))]
    preds_food = [(None, 0.80, (45, 45, 255, 255), "croissant pastry")]
    keep, reason = evaluate_image_audit("keremberke_gc3", gt_food, preds_food, width=400, height=400)
    assert not keep and reason == "drop_distractor_mismatch"


def test_audit_catches_partial_labeling_and_keeps_confirmed_task8() -> None:
    # Partial labeling: only 1 GT box, but YOLOE finds 3 high-conf unlabeled waste items elsewhere
    gt = [(4, (10, 10, 80, 80))]
    preds = [
        (4, 0.70, (12, 12, 78, 78), "glass bottle"),
        (7, 0.65, (200, 200, 300, 320), "plastic bag"),
        (9, 0.62, (350, 200, 480, 350), "garbage bag"),
        (2, 0.58, (500, 180, 620, 330), "cardboard box"),
    ]
    keep, reason = evaluate_image_audit("task8", gt, preds, width=640, height=480)
    assert not keep and reason == "drop_partial_labeling"

    # Clean confirmed task8 image -> kept
    preds_clean = [(4, 0.72, (12, 12, 78, 78), "glass bottle")]
    keep, reason = evaluate_image_audit("task8", gt, preds_clean, width=640, height=480)
    assert keep and reason == "keep_task8_verified"


def test_audit_hard_negative_rejects_hidden_waste() -> None:
    keep_bad, reason_bad = evaluate_image_audit(
        "hard_negative", [], [(7, 0.60, (50, 50, 150, 150), "plastic bag")], width=640, height=480
    )
    assert not keep_bad and reason_bad == "drop_hn_contains_waste"

    keep_ok, reason_ok = evaluate_image_audit("hard_negative", [], [], width=640, height=480)
    assert keep_ok and reason_ok == "keep_clean_hn"
