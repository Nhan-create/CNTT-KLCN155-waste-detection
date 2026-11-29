"""Kiểm thử pipeline phát hiện vật thể: NMS, WBF Fusion, SAHI Tiling và Two-Stage Refinement."""

from __future__ import annotations

import pytest
from PIL import Image

from src.app.detection_logic import apply_class_thresholds, build_detection_pipeline
from src.app.detection_settings import parse_detection_settings
from src.detection.fusion import (
    class_wise_nms,
    fuse_consensus_detections,
    fuse_detections,
    suppress_cluster_boxes,
    suppress_coincident_cross_class,
    suppress_nested_same_class,
)
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.tiling import TiledDetector, compute_tiles
from src.detection.tracking import TemporalDetectionSmoother
from src.detection.two_stage import TwoStageDetector
from src.detection.types import BoundingBox, Detection, DetectionResult


def test_class_wise_nms_and_wbf_fusion() -> None:
    d1 = Detection(7, "plastic", 0.90, BoundingBox(10, 10, 100, 100))
    d2 = Detection(7, "plastic", 0.75, BoundingBox(12, 12, 98, 98))
    d3 = Detection(5, "metal", 0.85, BoundingBox(10, 10, 100, 100))

    kept = class_wise_nms([d1, d2, d3], iou_threshold=0.5)
    assert [d.class_id for d in kept] == ["plastic", "metal"]

    r1 = DetectionResult((d1,), 200, 200, 10.0)
    r2 = DetectionResult((d2,), 200, 200, 12.0)
    fused = fuse_detections([r1, r2], weights=(1.0, 1.0), iou_threshold=0.55)
    assert len(fused.detections) == 1
    assert fused.detections[0].class_id == "plastic"
    assert fused.detections[0].confidence == pytest.approx(0.825, rel=1e-2)

    # Cross-class dedup drops coincident different-class duplicate (IoU >= 0.72)
    # while preserving genuinely adjacent/overlapping objects (IoU < 0.72).
    neighbor = Detection(4, "glass", 0.70, BoundingBox(55, 10, 145, 100))
    deduped = suppress_coincident_cross_class([d1, d3, neighbor], iou_threshold=0.72)
    assert [d.class_id for d in deduped] == ["plastic", "glass"]

    # Cluster-box filter drops giant wrapper swallowing >=2 distinct objects
    child_a = Detection(4, "glass", 0.43, BoundingBox(120, 60, 190, 200))
    child_b = Detection(5, "metal", 0.34, BoundingBox(10, 50, 95, 205))
    cluster = Detection(7, "plastic", 0.30, BoundingBox(5, 45, 195, 210))
    cleaned = suppress_cluster_boxes([cluster, child_a, child_b])
    assert [d.class_id for d in cleaned] == ["glass", "metal"]

    # Score-power calibration tames over-confident detector before WBF
    overconf_ssd = DetectionResult((Detection(4, "glass", 0.90, BoundingBox(10, 10, 100, 100)),), 200, 200, 5.0)
    cal_yolo = DetectionResult((Detection(7, "plastic", 0.65, BoundingBox(10, 10, 100, 100)),), 200, 200, 5.0)
    fused_cal = fuse_detections(
        [overconf_ssd, cal_yolo],
        weights=(0.40, 0.60),
        score_powers=(2.2, 1.0),
        iou_threshold=0.55,
    )
    assert len(fused_cal.detections) == 1
    assert fused_cal.detections[0].class_id == "plastic"

    # Nested same-class filter drops bottle-cap sub-parts & weaker shifted duplicates
    full_bag = Detection(7, "plastic", 0.88, BoundingBox(10, 10, 110, 110))
    cap_subpart = Detection(7, "plastic", 0.58, BoundingBox(20, 15, 50, 45))
    shifted_dup = Detection(7, "plastic", 0.48, BoundingBox(15, 45, 112, 145))
    other_bag = Detection(7, "plastic", 0.70, BoundingBox(120, 10, 195, 110))
    pruned = suppress_nested_same_class([full_bag, cap_subpart, shifted_dup, other_bag])
    assert [round(d.confidence, 2) for d in pruned] == [0.88, 0.70]

    # Reference coordinate snapping pulls coarse box edges toward sharp YOLO box
    coarse_ssd = DetectionResult((Detection(7, "plastic", 0.95, BoundingBox(2, 2, 108, 108)),), 200, 200, 5.0)
    sharp_yolo = DetectionResult((Detection(7, "plastic", 0.80, BoundingBox(12, 12, 98, 98)),), 200, 200, 5.0)
    snapped = fuse_detections(
        [coarse_ssd, sharp_yolo],
        weights=(0.40, 0.60),
        score_powers=(2.2, 1.0),
        coord_reference_index=1,
        coord_snap_alpha=0.80,
    )
    assert len(snapped.detections) == 1
    assert snapped.detections[0].box.x1 > 9.5
    assert snapped.detections[0].box.x2 < 100.5

    # 3-model WBF V12 (SSDLite + YOLOv8n + YOLO11s) snaps box toward tertiary reference
    sharp_y11s = DetectionResult((Detection(7, "plastic", 0.85, BoundingBox(14, 14, 96, 96)),), 200, 200, 5.0)
    fused_3m = fuse_detections(
        [coarse_ssd, sharp_yolo, sharp_y11s],
        weights=(0.30, 0.30, 0.40),
        score_powers=(2.2, 1.0, 1.0),
        coord_reference_index=2,
        coord_snap_alpha=0.60,
    )
    assert len(fused_3m.detections) == 1
    assert fused_3m.detections[0].class_id == "plastic"
    assert fused_3m.detections[0].box.x1 > 11.5
    assert fused_3m.detections[0].box.x2 < 98.5

    # Damped Consensus WBF V13 preserves strong single-model recall & boosts multi-model consensus
    empty = DetectionResult((), 200, 200, 5.0)
    solo_y13 = DetectionResult((Detection(7, "plastic", 0.80, BoundingBox(15, 15, 95, 95)),), 200, 200, 5.0)
    cons_solo = fuse_consensus_detections(
        [empty, empty, solo_y13],
        weights=(0.58, 0.88, 1.00),
        score_powers=(2.2, 1.0, 1.0),
        single_factor=0.75,
        agree_bonus=0.22,
        output_threshold=0.35,
    )
    assert len(cons_solo.detections) == 1
    assert cons_solo.detections[0].confidence == pytest.approx(0.60, rel=1e-2)
    cons_agreed = fuse_consensus_detections(
        [coarse_ssd, sharp_yolo, sharp_y11s],
        weights=(0.58, 0.88, 1.00),
        score_powers=(2.2, 1.0, 1.0),
        coord_weights=(0.10, 0.42, 0.48),
        single_factor=0.75,
        agree_bonus=0.22,
        output_threshold=0.35,
    )
    assert len(cons_agreed.detections) == 1
    assert cons_agreed.detections[0].confidence > 0.90


def test_tiled_detector_merges_overlapping_windows() -> None:
    tiles = compute_tiles(1000, 800, tile_size=640, overlap=0.2)
    assert len(tiles) == 4

    class DummyDetector:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            w, h = image.size
            return DetectionResult(
                (Detection(4, "glass", 0.80, BoundingBox(10, 10, min(50, w), min(50, h))),),
                w,
                h,
                5.0,
            )

    tiled = TiledDetector(DummyDetector(), tile_size=320, overlap=0.2, min_side_to_tile=400)
    out = tiled.detect_pil(Image.new("RGB", (500, 400)))
    assert tiled.last_tile_count >= 2
    assert len(out.detections) >= 1


def test_two_stage_detector_rescores_proposals() -> None:
    class DummyDetector:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            return DetectionResult(
                (Detection(7, "plastic", 0.80, BoundingBox(10, 10, 80, 80)),),
                image.width,
                image.height,
                5.0,
            )

    class DummyClassifier:
        class_names = DETECTION_CLASS_NAMES

        def predict_proba(self, images):
            row = [0.01] * len(DETECTION_CLASS_NAMES)
            row[DETECTION_CLASS_NAMES.index("metal")] = 0.91
            return [row for _ in images]

    two_stage = TwoStageDetector(
        DummyDetector(),
        DummyClassifier(),
        scoring_mode="product",
    )
    res = two_stage.detect_pil(Image.new("RGB", (120, 120)))
    assert len(res.detections) == 1
    assert res.detections[0].class_id == "metal"
    assert res.detections[0].box == BoundingBox(10, 10, 80, 80)
    assert res.detections[0].confidence == pytest.approx(0.80 * 0.91)

    # Blend mode + high-confidence detector guard when classifier is uncertain (<0.45)
    class UnsureClassifier:
        class_names = DETECTION_CLASS_NAMES

        def predict_proba(self, images):
            row = [0.06] * len(DETECTION_CLASS_NAMES)
            row[DETECTION_CLASS_NAMES.index("glass")] = 0.34
            return [row for _ in images]

    guarded = TwoStageDetector(
        DummyDetector(),
        UnsureClassifier(),
        scoring_mode="blend",
        blend_weight=0.55,
    )
    res_guarded = guarded.detect_pil(Image.new("RGB", (120, 120)))
    assert len(res_guarded.detections) == 1
    assert res_guarded.detections[0].class_id == "plastic"
    assert res_guarded.detections[0].confidence == pytest.approx(0.80)

    blended = TwoStageDetector(
        DummyDetector(),
        DummyClassifier(),
        scoring_mode="blend",
        blend_weight=0.55,
    )
    res_blend = blended.detect_pil(Image.new("RGB", (120, 120)))
    assert res_blend.detections[0].class_id == "metal"
    assert res_blend.detections[0].confidence == pytest.approx(0.55 * 0.80 + 0.45 * 0.91)


def test_tiling_preserves_small_boxes_and_offsets() -> None:
    class SmallObjectDetector:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            return DetectionResult(
                (Detection(4, "glass", 0.8, BoundingBox(2, 3, 7, 9)),),
                image.width,
                image.height,
            )

    detector = TiledDetector(
        SmallObjectDetector(),
        tile_size=100,
        min_side_to_tile=100,
        include_full_image=False,
    )
    result = detector.detect_pil(Image.new("RGB", (180, 100)))
    assert [d.box for d in result.detections] == [
        BoundingBox(2, 3, 7, 9),
        BoundingBox(82, 3, 87, 9),
    ]


def test_per_class_threshold_filtering_and_smoother(tmp_path) -> None:
    raw = DetectionResult(
        (
            Detection(7, "plastic", 0.40, BoundingBox(10, 10, 50, 50)),
            Detection(0, "battery", 0.40, BoundingBox(60, 60, 90, 90)),
        ),
        100,
        100,
    )
    filtered = apply_class_thresholds(
        raw, default_threshold=0.35, per_class={"plastic": 0.50}
    )
    assert [d.class_id for d in filtered.detections] == ["battery"]

    smoother = TemporalDetectionSmoother(iou_threshold=0.3, smoothing_alpha=0.5)
    first = smoother.update(filtered)
    second = smoother.update(filtered)
    assert len(first.detections) == 1
    assert len(second.detections) == 1

    ckpt = tmp_path / "dummy.pt"
    ckpt.touch()
    settings = parse_detection_settings(
        ["--detector", str(ckpt), "--confidence-threshold", "0.35"], {}
    )
    pipeline = build_detection_pipeline(object(), settings)
    assert pipeline is not None


def test_v14_context_square_crop_adaptive_sahi_and_smart_guard() -> None:
    from src.detection.coordinates import extract_context_square_crop

    tall_img = Image.new("RGB", (300, 400), (180, 190, 200))
    sq_crop = extract_context_square_crop(tall_img, BoundingBox(120, 60, 165, 290), pad_ratio=0.12)
    assert sq_crop is not None
    assert abs(sq_crop.width - sq_crop.height) <= 2

    # Loose cross-class ghost box (e.g. coarse 320px SSDLite glass box around sharp 640px YOLO plastic box)
    # with IoU ~0.58 and >0.20 score gap is suppressed in Consensus WBF
    coarse_wrong = DetectionResult(
        (Detection(4, "glass", 0.72, BoundingBox(8, 8, 108, 108)),), 200, 200, 4.0
    )
    sharp_right_a = DetectionResult(
        (Detection(7, "plastic", 0.78, BoundingBox(16, 16, 94, 94)),), 200, 200, 5.0
    )
    sharp_right_b = DetectionResult(
        (Detection(7, "plastic", 0.82, BoundingBox(15, 15, 95, 95)),), 200, 200, 5.0
    )
    cons_clean = fuse_consensus_detections(
        [coarse_wrong, sharp_right_a, sharp_right_b],
        weights=(0.55, 0.86, 1.00),
        score_powers=(2.2, 1.0, 1.0),
        output_threshold=0.25,
    )
    assert [d.class_id for d in cons_clean.detections] == ["plastic"]

    # Adaptive SAHI tiles medium 620x480 scene even when tile_size=640
    class MediumSceneDetector:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            w, h = image.size
            return DetectionResult(
                (Detection(7, "plastic", 0.75, BoundingBox(10, 10, min(45, w), min(45, h))),),
                w, h, 2.0,
            )

    adap = TiledDetector(MediumSceneDetector(), tile_size=640, adaptive=True)
    adap_res = adap.detect_pil(Image.new("RGB", (620, 480)))
    assert adap.last_tile_count >= 4
    assert len(adap_res.detections) >= 1

    # Smart Two-Stage Guard blocks weak marginal classifier override (0.53 vs 0.46) over strong detector (0.72)
    class ConfidentPlasticDetector:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            return DetectionResult(
                (Detection(7, "plastic", 0.72, BoundingBox(20, 20, 90, 90)),),
                image.width, image.height, 3.0,
            )

    class MarginalGlassClassifier:
        class_names = DETECTION_CLASS_NAMES

        def predict_proba(self, images):
            row = [0.0] * len(DETECTION_CLASS_NAMES)
            row[DETECTION_CLASS_NAMES.index("glass")] = 0.53
            row[DETECTION_CLASS_NAMES.index("plastic")] = 0.47
            return [row for _ in images]

    smart_ts = TwoStageDetector(
        ConfidentPlasticDetector(),
        MarginalGlassClassifier(),
        scoring_mode="blend",
        blend_weight=0.55,
    )
    ts_out = smart_ts.detect_pil(Image.new("RGB", (140, 140)))
    assert len(ts_out.detections) == 1
    assert ts_out.detections[0].class_id == "plastic"
