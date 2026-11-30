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

    # Weak background proposal (<0.22) disagreeing with closed-set classifier must be dampened (<0.28)
    class WeakNoiseDetector:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            return DetectionResult(
                (Detection(7, "plastic", 0.09, BoundingBox(10, 10, 80, 80)),),
                image.width,
                image.height,
                5.0,
            )

    dampened = TwoStageDetector(
        WeakNoiseDetector(),
        DummyClassifier(),
        scoring_mode="blend",
        blend_weight=0.55,
    )
    res_damp = dampened.detect_pil(Image.new("RGB", (120, 120)))
    assert len(res_damp.detections) == 1
    assert res_damp.detections[0].confidence < 0.28

    # Medium-high detector confidence (>=0.55) is preserved when classifier is uncertain (<0.50)
    class MediumMetalDetector:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            return DetectionResult(
                (Detection(5, "metal", 0.62, BoundingBox(10, 10, 80, 80)),),
                image.width,
                image.height,
                5.0,
            )

    res_med = TwoStageDetector(
        MediumMetalDetector(),
        UnsureClassifier(),
        scoring_mode="blend",
        blend_weight=0.55,
    ).detect_pil(Image.new("RGB", (120, 120)))
    assert res_med.detections[0].class_id == "metal"
    assert res_med.detections[0].confidence == pytest.approx(0.62)


def test_tiling_adaptive_grid_and_cross_class_dedup() -> None:
    class CrossClassTileDetector:
        def __init__(self) -> None:
            self.calls = 0

        def detect_pil(self, image: Image.Image) -> DetectionResult:
            self.calls += 1
            cls_idx, cls_id, conf = (7, "plastic", 0.72) if self.calls == 1 else (4, "glass", 0.45)
            return DetectionResult(
                (Detection(cls_idx, cls_id, conf, BoundingBox(20, 20, 120, 120)),),
                image.width,
                image.height,
            )

    tiled = TiledDetector(
        CrossClassTileDetector(),
        tile_size=640,
        overlap=0.2,
        max_tiles_per_axis=3,
    )
    assert tiled.effective_tile_size(2500, 2500) >= 960
    result = tiled.detect_pil(Image.new("RGB", (2500, 2500)))
    assert tiled.last_tile_count <= 9
    # Overlapping lower-confidence glass duplicate at (20,20,120,120) must be suppressed
    top_left = [d for d in result.detections if d.box.x1 < 50 and d.box.y1 < 50]
    assert len(top_left) == 1
    assert top_left[0].class_id == "plastic"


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


def test_suppress_cluster_boxes_exempts_trash_pile() -> None:
    plastic_child = Detection(7, "plastic", 0.72, BoundingBox(20, 50, 90, 140))
    cardboard_child = Detection(2, "cardboard", 0.65, BoundingBox(110, 55, 185, 145))
    trash_pile = Detection(9, "trash", 0.60, BoundingBox(10, 40, 195, 160))

    kept = suppress_cluster_boxes([trash_pile, plastic_child, cardboard_child])
    assert {d.class_id for d in kept} == {"trash", "plastic", "cardboard"}

    # Non-exempt class swallowing >=2 distinct children is still suppressed
    plastic_cluster = Detection(7, "plastic", 0.50, BoundingBox(10, 40, 195, 160))
    glass_child = Detection(4, "glass", 0.70, BoundingBox(20, 50, 90, 140))
    metal_child = Detection(5, "metal", 0.68, BoundingBox(110, 55, 185, 145))
    cleaned = suppress_cluster_boxes([plastic_cluster, glass_child, metal_child])
    assert {d.class_id for d in cleaned} == {"glass", "metal"}


def test_two_model_diverse_wbf_v16_and_factory(tmp_path) -> None:
    from src.detection.factory import create_detector
    from src.detection.fusion import FusionDetector
    from src.detection.yolo import WasteDetector

    empty = DetectionResult((), 640, 480, 10.0)
    solo_p2 = DetectionResult(
        (Detection(9, "trash", 0.50, BoundingBox(40, 80, 220, 260)),), 640, 480, 8.0
    )
    fused_solo = fuse_consensus_detections([empty, solo_p2], output_threshold=0.30)
    assert len(fused_solo.detections) == 1
    assert fused_solo.detections[0].class_id == "trash"
    assert fused_solo.detections[0].confidence == pytest.approx(0.50 * 0.92, rel=1e-2)

    s2_det = DetectionResult(
        (Detection(9, "trash", 0.55, BoundingBox(42, 82, 218, 258)),), 640, 480, 10.0
    )
    fused_agree = fuse_consensus_detections([s2_det, solo_p2], output_threshold=0.30)
    assert len(fused_agree.detections) == 1
    assert fused_agree.detections[0].confidence == pytest.approx(0.55 + 0.18 * 0.50, rel=1e-2)

    # Factory builds 2-model YOLO11s + YOLO11s-P2 consensus FusionDetector without SSDLite
    p1 = tmp_path / "yolo11s_v16_s2.pt"
    p2 = tmp_path / "yolo11s_p2_v16_640.pt"
    p1.touch()
    p2.touch()
    wbf = create_detector(
        "wbf",
        p1,
        secondary_model_path=p2,
        device="cpu",
        confidence_threshold=0.28,
        fusion_mode="consensus",
    )
    assert isinstance(wbf, FusionDetector)
    assert wbf.fusion_mode == "consensus"
    assert len(wbf.detectors) == 2
    assert all(isinstance(d, WasteDetector) for d in wbf.detectors)
    assert wbf.fusion_options["score_powers"] == (1.0, 1.0)


def test_adaptive_sahi_activates_on_640x480_and_nmm_merges_seam_halves() -> None:
    from src.detection.tiling import non_maximum_merging

    class CountingDetector:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            w, h = image.size
            return DetectionResult(
                (Detection(9, "trash", 0.70, BoundingBox(20, 20, min(140, w), min(140, h))),),
                w,
                h,
                5.0,
            )

    tiled = TiledDetector(CountingDetector(), tile_size=640, overlap=0.2, merge="nmm")
    assert tiled.should_tile(640, 480) is True
    assert tiled.effective_tile_size(640, 480) == 384
    assert tiled.effective_tile_size(720, 720) == 432
    assert tiled.effective_tile_size(960, 720) == 576
    _ = tiled.detect_pil(Image.new("RGB", (640, 480)))
    assert tiled.last_tile_count == 4

    # Tiny 320x240 image skips tiling cleanly
    assert tiled.should_tile(320, 240) is False
    _ = tiled.detect_pil(Image.new("RGB", (320, 240)))
    assert tiled.last_tile_count == 0

    # NMM merges two border-sliced halves of one garbage bag straddling a tile seam
    left_half = Detection(9, "trash", 0.64, BoundingBox(100, 100, 320, 240))
    right_half = Detection(9, "trash", 0.58, BoundingBox(220, 100, 420, 240))
    merged = non_maximum_merging(
        [left_half, right_half],
        iou_threshold=0.45,
        ios_threshold=0.48,
        border_flags=[True, True],
    )
    assert len(merged) == 1
    assert merged[0].box == BoundingBox(100, 100, 420, 240)
    assert merged[0].confidence == pytest.approx(0.64)

    # Distinct adjacent bottles (not touching a seam, low IoU) stay separate
    bottle_a = Detection(7, "plastic", 0.80, BoundingBox(10, 10, 60, 100))
    bottle_b = Detection(7, "plastic", 0.76, BoundingBox(55, 10, 105, 100))
    kept_pair = non_maximum_merging(
        [bottle_a, bottle_b],
        iou_threshold=0.45,
        ios_threshold=0.48,
        border_flags=[False, False],
    )
    assert len(kept_pair) == 2


def test_two_stage_11class_background_rejection() -> None:
    from src.detection.checkpoint import BACKGROUND_CLASS_NAME, CLASS_NAMES_WITH_BACKGROUND

    class MultiProposalDetector:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            return DetectionResult(
                (
                    # Proposal 0: motorbike FP (moderate det conf) -> rejected by high p_bg
                    Detection(5, "metal", 0.45, BoundingBox(5, 5, 45, 45)),
                    # Proposal 1: real waste pile -> kept
                    Detection(9, "trash", 0.76, BoundingBox(55, 5, 115, 65)),
                    # Proposal 2: strong real waste box with marginal p_bg -> protected by override guard
                    Detection(7, "plastic", 0.80, BoundingBox(5, 60, 50, 115)),
                    # Proposal 3: high-conf motorbike FP with overwhelming p_bg >= 0.65 -> rejected
                    Detection(8, "shoes", 0.78, BoundingBox(60, 70, 115, 115)),
                ),
                image.width,
                image.height,
                10.0,
            )

    class BgAwareClassifier:
        class_names = CLASS_NAMES_WITH_BACKGROUND

        def predict_proba(self, images):
            rows = []
            # 0: strong background (0.62)
            r0 = [0.038] * 10 + [0.62]
            # 1: clear trash (0.74), low bg (0.04)
            r1 = [0.02] * 9 + [0.78, 0.04]
            # 2: uncertain marginal bg (0.34) vs plastic (0.30)
            r2 = [0.04] * 7 + [0.30, 0.04, 0.04, 0.34]
            # 3: overwhelming background (0.82)
            r3 = [0.018] * 10 + [0.82]
            return [r0, r1, r2, r3][: len(images)]

    stage = TwoStageDetector(
        MultiProposalDetector(),
        BgAwareClassifier(),
        scoring_mode="filter",
        background_reject_threshold=0.42,
        strong_background_reject_threshold=0.65,
        background_override_threshold=0.72,
    )
    res = stage.detect_pil(Image.new("RGB", (120, 120)))
    assert stage.last_rejected_background_count == 2
    assert [d.class_id for d in res.detections] == ["trash", "plastic"]
    assert res.detections[0].confidence > res.detections[1].confidence
    for det, detail in zip(res.detections, stage.last_details, strict=True):
        assert det.class_id != BACKGROUND_CLASS_NAME
        assert BACKGROUND_CLASS_NAME not in {cid for cid, _ in detail.top_k}
        assert 0.0 <= detail.background_prob < 0.65
