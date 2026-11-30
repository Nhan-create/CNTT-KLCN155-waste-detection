"""Calibrate V16 2-model WBF, per-class F1 thresholds, Two-Stage background FP rejection,
and Adaptive SAHI+NMM strictly on Gold Val, then verify on Gold Test, Independent VN HNs,
and real Vietnamese street-pile stress tests.

Outputs:
  - configs/v16_per_class_thresholds.json (compatible with load_threshold_configuration)
  - reports/v16_recovery/calibration_v16_report.json
  - reports/v16_recovery/task9_stress_overlays/*.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.eval_on_gold import evaluate_predictions, load_gt
from src.app.classifier_service import MobileNetClassifier
from src.app.detection_logic import apply_class_thresholds
from src.app.detection_settings import load_threshold_configuration
from src.detection.coordinates import padded_crop_box
from src.detection.evaluation import match_predictions
from src.detection.fusion import FusionDetector, fuse_consensus_detections, fuse_detections
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.tiling import TiledDetector
from src.detection.two_stage import MobileNetBatchAdapter, TwoStageDetector
from src.detection.types import Detection, DetectionResult
from src.detection.visualization import draw_detections
from src.detection.yolo import WasteDetector

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_split(gold_dir: Path, split: str) -> tuple[list[Path], list[tuple[int, int]], list[list[Detection]]]:
    img_dir = gold_dir / "images" / split
    lbl_dir = gold_dir / "labels" / split
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    sizes: list[tuple[int, int]] = []
    gts: list[list[Detection]] = []
    for p in imgs:
        with Image.open(p) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
            sizes.append(rgb.size)
            gts.append(load_gt(lbl_dir / f"{p.stem}.txt", *rgb.size))
    return imgs, sizes, gts


def run_detector_cached(detector: WasteDetector, imgs: list[Path]) -> tuple[list[DetectionResult], float]:
    outputs: list[DetectionResult] = []
    t0 = time.perf_counter()
    for p in imgs:
        with Image.open(p) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
        outputs.append(detector.detect_pil(rgb))
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(imgs))
    return outputs, round(avg_ms, 1)


def eval_operating_fast(
    all_gt: list[list[Detection]],
    all_pred: list[list[Detection]],
    *,
    default_thr: float,
    per_class: dict[str, float] | None = None,
) -> dict:
    """Fast 0.5-IoU operating P/R/F1 & HN-FP evaluator for inner grid search (~15ms)."""
    precs, recs, f1s = [], [], []
    for cid, cname in enumerate(DETECTION_CLASS_NAMES):
        thr = float(per_class.get(cname, default_thr)) if per_class else default_thr
        total_gt = sum(1 for gts in all_gt for g in gts if g.class_index == cid)
        if total_gt == 0:
            continue
        tp = fp = 0
        for gts, preds in zip(all_gt, all_pred, strict=True):
            gt_c = [g for g in gts if g.class_index == cid]
            pr_c = [p for p in preds if p.class_index == cid and p.confidence >= thr]
            if not pr_c:
                continue
            for is_tp in match_predictions(pr_c, gt_c, iou_threshold=0.5):
                if is_tp:
                    tp += 1
                else:
                    fp += 1
        p_op = tp / max(1, tp + fp)
        r_op = tp / max(1, total_gt)
        f1_op = (2 * p_op * r_op / (p_op + r_op)) if (p_op + r_op) > 0 else 0.0
        precs.append(p_op)
        recs.append(r_op)
        f1s.append(f1_op)
    hn_imgs = hn_boxes = 0
    for gts, preds in zip(all_gt, all_pred, strict=True):
        if len(gts) == 0:
            kept = [
                p
                for p in preds
                if p.confidence >= (per_class.get(p.class_id, default_thr) if per_class else default_thr)
            ]
            if kept:
                hn_imgs += 1
                hn_boxes += len(kept)
    return {
        "macro_precision": float(np.mean(precs)) if precs else 0.0,
        "macro_recall": float(np.mean(recs)) if recs else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "hn_fp_imgs": hn_imgs,
        "hn_fp_boxes": hn_boxes,
    }


def evaluate_with_per_class(
    all_gt: list[list[Detection]],
    all_pred: list[list[Detection]],
    *,
    default_thr: float,
    per_class: dict[str, float] | None = None,
) -> dict:
    """Evaluate full 101-point mAP + operating P/R/F1/HN-FP using optional per-class thresholds."""
    base = evaluate_predictions(all_gt, all_pred, conf_thr=default_thr)
    if not per_class:
        f1s = [m["f1"] for m in base["per_class"].values() if m["objects"] > 0]
        base["macro_f1"] = round(float(np.mean(f1s)) if f1s else 0.0, 4)
        return base

    per_cls_op: dict[str, dict] = {}
    precs, recs, f1s = [], [], []
    for cid, cname in enumerate(DETECTION_CLASS_NAMES):
        thr = float(per_class.get(cname, default_thr))
        total_gt = sum(1 for gts in all_gt for g in gts if g.class_index == cid)
        tp = fp = 0
        for gts, preds in zip(all_gt, all_pred, strict=True):
            gt_c = [g for g in gts if g.class_index == cid]
            pr_c = [p for p in preds if p.class_index == cid and p.confidence >= thr]
            if not pr_c:
                continue
            for is_tp in match_predictions(pr_c, gt_c, iou_threshold=0.5):
                if is_tp:
                    tp += 1
                else:
                    fp += 1
        p_op = tp / max(1, tp + fp)
        r_op = tp / max(1, total_gt)
        f1_op = (2 * p_op * r_op / (p_op + r_op)) if (p_op + r_op) > 0 else 0.0
        entry = dict(base["per_class"][cname])
        entry.update(
            {
                "threshold": round(thr, 3),
                "precision": round(p_op, 4),
                "recall": round(r_op, 4),
                "f1": round(f1_op, 4),
            }
        )
        per_cls_op[cname] = entry
        if total_gt > 0:
            precs.append(p_op)
            recs.append(r_op)
            f1s.append(f1_op)

    hn_total = hn_fp_imgs = hn_fp_boxes = 0
    for gts, preds in zip(all_gt, all_pred, strict=True):
        if len(gts) == 0:
            hn_total += 1
            kept = [p for p in preds if p.confidence >= per_class.get(p.class_id, default_thr)]
            if kept:
                hn_fp_imgs += 1
                hn_fp_boxes += len(kept)

    out = dict(base)
    out["conf_threshold"] = default_thr
    out["per_class_thresholds"] = {k: round(float(v), 3) for k, v in per_class.items()}
    out["macro_precision"] = round(float(np.mean(precs)) if precs else 0.0, 4)
    out["macro_recall"] = round(float(np.mean(recs)) if recs else 0.0, 4)
    out["macro_f1"] = round(float(np.mean(f1s)) if f1s else 0.0, 4)
    out["min_class_recall"] = round(min(recs) if recs else 0.0, 4)
    out["zero_recall_classes"] = [k for k, m in per_cls_op.items() if m["objects"] > 0 and m["recall"] == 0.0]
    out["hard_negatives"] = {
        "num_images": hn_total,
        "images_with_fp": hn_fp_imgs,
        "total_fp_boxes": hn_fp_boxes,
        "fp_image_rate": round(hn_fp_imgs / max(1, hn_total), 4),
    }
    out["per_class"] = per_cls_op
    return out


def calibrate_per_class_thresholds(
    all_gt: list[list[Detection]],
    all_pred: list[list[Detection]],
    *,
    min_thr: float = 0.20,
    max_thr: float = 0.56,
) -> dict[str, float]:
    """Optimize per-class F1 thresholds strictly on Gold Val with a clean noise floor."""
    thrs = np.round(np.arange(min_thr, max_thr + 1e-6, 0.02), 2)
    best_per_class: dict[str, float] = {}
    for cid, cname in enumerate(DETECTION_CLASS_NAMES):
        total_gt = sum(1 for gts in all_gt for g in gts if g.class_index == cid)
        if total_gt == 0:
            best_per_class[cname] = 0.28
            continue
        best_thr = 0.28
        best_obj = -1.0
        for thr in thrs:
            tp = fp = hn_fp = 0
            for gts, preds in zip(all_gt, all_pred, strict=True):
                gt_c = [g for g in gts if g.class_index == cid]
                pr_c = [p for p in preds if p.class_index == cid and p.confidence >= float(thr)]
                if len(gts) == 0:
                    hn_fp += len(pr_c)
                if not pr_c:
                    continue
                for is_tp in match_predictions(pr_c, gt_c, iou_threshold=0.5):
                    if is_tp:
                        tp += 1
                    else:
                        fp += 1
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, total_gt)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            obj = f1 - 0.005 * hn_fp + (0.02 if rec > 0.0 else -0.25)
            if obj > best_obj + 1e-9:
                best_obj = obj
                best_thr = float(thr)
        best_per_class[cname] = round(best_thr, 2)
    return best_per_class


def fuse_with_cfg(rs1: list[DetectionResult], rs2: list[DetectionResult], cfg: dict) -> list[DetectionResult]:
    if cfg["fusion_mode"] == "avg":
        return [
            fuse_detections(
                [r1, r2],
                weights=tuple(cfg["weights"]),
                score_powers=tuple(cfg["score_powers"]),
                iou_threshold=float(cfg["iou_threshold"]),
                confidence_threshold=float(cfg["input_threshold"]),
                output_threshold=0.04,
                coord_reference_index=int(cfg["coord_reference_index"]),
                coord_snap_alpha=float(cfg["coord_snap_alpha"]),
            )
            for r1, r2 in zip(rs1, rs2, strict=True)
        ]
    return [
        fuse_consensus_detections(
            [r1, r2],
            weights=tuple(cfg["weights"]),
            score_powers=tuple(cfg["score_powers"]),
            coord_weights=tuple(cfg["coord_weights"]),
            single_factor=float(cfg["single_factor"]),
            agree_bonus=float(cfg["agree_bonus"]),
            iou_threshold=float(cfg["iou_threshold"]),
            confidence_threshold=float(cfg["input_threshold"]),
            output_threshold=0.04,
        )
        for r1, r2 in zip(rs1, rs2, strict=True)
    ]


def precompute_classifier_probs(
    imgs: list[Path],
    wbf_results: list[DetectionResult],
    adapter: MobileNetBatchAdapter,
    *,
    pad_ratio: float = 0.10,
    batch_size: int = 32,
) -> list[list[list[float]]]:
    """Run 11-class MobileNetV3-Large V16 once on every WBF proposal crop for fast grid search."""
    all_probs: list[list[list[float]]] = []
    for p, res in zip(imgs, wbf_results, strict=True):
        if not res.detections:
            all_probs.append([])
            continue
        with Image.open(p) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
        crops = []
        valid_idx = []
        for idx, det in enumerate(res.detections):
            cbox = padded_crop_box(det.box, *rgb.size, pad_ratio)
            if cbox is not None:
                crops.append(rgb.crop(cbox))
                valid_idx.append(idx)
        img_probs: list[list[float]] = [[0.0] * len(adapter.class_names) for _ in res.detections]
        for start in range(0, len(crops), batch_size):
            batch_out = adapter.predict_proba(crops[start : start + batch_size])
            for k, row in enumerate(batch_out):
                img_probs[valid_idx[start + k]] = row
        all_probs.append(img_probs)
    return all_probs


def apply_cached_two_stage(
    wbf_results: list[DetectionResult],
    cached_probs: list[list[list[float]]],
    *,
    class_names: tuple[str, ...],
    scoring_mode: str,
    bg_thr: float,
    strong_bg_thr: float,
    bg_override_thr: float,
    reject_bg_top1: bool,
    bg_damp: float,
) -> list[list[Detection]]:
    """Fast exact mirror of TwoStageDetector using precomputed classifier probabilities."""

    class _CachedDet:
        def __init__(self, r: DetectionResult):
            self._r = r

        def detect_pil(self, image):
            return self._r

    class _CachedClf:
        def __init__(self, rows: list[list[float]]):
            self.class_names = class_names
            self._rows = rows
            self._pos = 0

        def predict_proba(self, images):
            n = len(images)
            out = self._rows[self._pos : self._pos + n]
            self._pos += n
            return out

    # Reuse one tiny cached RGB image per unique (w, h) to avoid allocating images inside inner grid
    size_cache: dict[tuple[int, int], Image.Image] = {}
    out_preds: list[list[Detection]] = []
    for res, probs in zip(wbf_results, cached_probs, strict=True):
        if not res.detections:
            out_preds.append([])
            continue
        valid_dets = []
        valid_probs = []
        for d, row in zip(res.detections, probs, strict=True):
            if any(v > 0.0 for v in row):
                valid_dets.append(d)
                valid_probs.append(row)
        if not valid_dets:
            out_preds.append([])
            continue
        ts = TwoStageDetector(
            _CachedDet(DetectionResult(tuple(valid_dets), res.image_width, res.image_height)),
            _CachedClf(valid_probs),
            scoring_mode=scoring_mode,
            background_reject_threshold=bg_thr,
            strong_background_reject_threshold=strong_bg_thr,
            background_override_threshold=bg_override_thr,
            reject_when_background_top1=reject_bg_top1,
            background_damp_strength=bg_damp,
            pad_ratio=0.10,
            iou_threshold=0.55,
            max_detections=100,
        )
        key = (res.image_width, res.image_height)
        if key not in size_cache:
            size_cache[key] = Image.new("RGB", key)
        out_preds.append(list(ts.detect_pil(size_cache[key]).detections))
    return out_preds


def eval_hn_list(
    preds_list: list[list[Detection]],
    *,
    default_thr: float,
    per_class: dict[str, float] | None = None,
) -> dict:
    fp_imgs = fp_boxes = 0
    for preds in preds_list:
        kept = [
            p
            for p in preds
            if p.confidence >= (per_class.get(p.class_id, default_thr) if per_class else default_thr)
        ]
        if kept:
            fp_imgs += 1
            fp_boxes += len(kept)
    n = max(1, len(preds_list))
    return {
        "num_images": len(preds_list),
        "images_with_fp": fp_imgs,
        "total_fp_boxes": fp_boxes,
        "fp_image_rate": round(fp_imgs / n, 4),
        "fp_boxes_per_image": round(fp_boxes / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-dir", type=Path, default=REPO / "data" / "benchmark_gold_v16")
    parser.add_argument(
        "--primary",
        type=Path,
        default=REPO / "artifacts" / "v16_recovery" / "yolo11s_v16_s2" / "weights" / "best.pt",
    )
    parser.add_argument(
        "--secondary",
        type=Path,
        default=REPO / "artifacts" / "v16_recovery" / "yolo11s_p2_v16_640" / "weights" / "best.pt",
    )
    parser.add_argument(
        "--classifier",
        type=Path,
        default=REPO / "artifacts" / "v16_recovery" / "mobilenetv3_v16" / "best_model.pt",
    )
    parser.add_argument(
        "--out-config",
        type=Path,
        default=REPO / "configs" / "v16_per_class_thresholds.json",
    )
    parser.add_argument(
        "--out-report",
        type=Path,
        default=REPO / "reports" / "v16_recovery" / "calibration_v16_report.json",
    )
    parser.add_argument("--default-conf", type=float, default=0.28)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== V16 Pipeline Calibration (WBF + Per-Class Thresholds + Two-Stage + Adaptive SAHI) ===", flush=True)

    val_imgs, _, val_gts = load_split(args.gold_dir, "val")
    test_imgs, _, test_gts = load_split(args.gold_dir, "test")
    indep_hn_dir = REPO / "data" / "benchmarks" / "independent_v4g"
    indep_hn_imgs = (
        sorted(
            p
            for p in indep_hn_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "hardneg" in p.name.lower()
        )
        if indep_hn_dir.is_dir()
        else []
    )
    print(
        f"Loaded splits: Gold Val={len(val_imgs)}, Gold Test={len(test_imgs)}, Indep VN HN={len(indep_hn_imgs)}",
        flush=True,
    )

    det_s2 = WasteDetector(
        args.primary,
        device="auto",
        confidence_threshold=0.04,
        iou_threshold=0.55,
        expected_backend="yolo11s",
    )
    det_p2 = WasteDetector(
        args.secondary,
        device="auto",
        confidence_threshold=0.04,
        iou_threshold=0.55,
        expected_backend="yolo11s-p2",
    )

    print("1/5 Running primary YOLO11s V16 S2 & secondary YOLO11s-P2 V16 on Val/Test/HN...", flush=True)
    val_s2, ms_s2_val = run_detector_cached(det_s2, val_imgs)
    val_p2, ms_p2_val = run_detector_cached(det_p2, val_imgs)
    test_s2, ms_s2_test = run_detector_cached(det_s2, test_imgs)
    test_p2, ms_p2_test = run_detector_cached(det_p2, test_imgs)
    hn_s2, _ = run_detector_cached(det_s2, indep_hn_imgs)
    hn_p2, _ = run_detector_cached(det_p2, indep_hn_imgs)

    val_s2_m = evaluate_with_per_class(val_gts, [list(r.detections) for r in val_s2], default_thr=args.default_conf)
    val_p2_m = evaluate_with_per_class(val_gts, [list(r.detections) for r in val_p2], default_thr=args.default_conf)
    test_s2_m = evaluate_with_per_class(test_gts, [list(r.detections) for r in test_s2], default_thr=args.default_conf)
    test_p2_m = evaluate_with_per_class(test_gts, [list(r.detections) for r in test_p2], default_thr=args.default_conf)

    print(
        f"  [Val ] S2: mAP50={val_s2_m['map50']:.4f} mAP95={val_s2_m['map50_95']:.4f} F1={val_s2_m['macro_f1']:.4f} ({ms_s2_val}ms) | "
        f"P2: mAP50={val_p2_m['map50']:.4f} F1={val_p2_m['macro_f1']:.4f} ({ms_p2_val}ms)",
        flush=True,
    )
    print(
        f"  [Test] S2: mAP50={test_s2_m['map50']:.4f} mAP95={test_s2_m['map50_95']:.4f} F1={test_s2_m['macro_f1']:.4f} ({ms_s2_test}ms) | "
        f"P2: mAP50={test_p2_m['map50']:.4f} F1={test_p2_m['macro_f1']:.4f} ({ms_p2_test}ms)",
        flush=True,
    )

    # 2/5 Grid-search 2-model WBF (both avg and consensus modes) strictly on Gold Val
    print("2/5 Tuning 2-model WBF (avg vs consensus) strictly on Gold Val...", flush=True)
    candidate_cfgs: list[dict] = []
    for w in ([0.60, 0.40], [0.65, 0.35], [0.70, 0.30], [0.55, 0.45]):
        for iou_t in (0.50, 0.55):
            candidate_cfgs.append(
                {
                    "fusion_mode": "avg",
                    "weights": w,
                    "score_powers": [1.0, 1.0],
                    "iou_threshold": iou_t,
                    "input_threshold": 0.04,
                    "coord_reference_index": 0,
                    "coord_snap_alpha": 0.65,
                }
            )
    for w in ([1.0, 0.60], [1.0, 0.70], [1.0, 0.80], [1.0, 0.90]):
        for sf in (0.85, 0.90, 0.94):
            for ab in (0.16, 0.22):
                candidate_cfgs.append(
                    {
                        "fusion_mode": "consensus",
                        "weights": w,
                        "score_powers": [1.0, 1.0],
                        "coord_weights": [0.65, 0.35],
                        "single_factor": sf,
                        "agree_bonus": ab,
                        "iou_threshold": 0.55,
                        "input_threshold": 0.04,
                    }
                )

    best_wbf_cfg = None
    best_wbf_obj = -1.0
    for cfg in candidate_cfgs:
        fused_val = fuse_with_cfg(val_s2, val_p2, cfg)
        m = evaluate_with_per_class(
            val_gts, [list(r.detections) for r in fused_val], default_thr=args.default_conf
        )
        obj = 0.55 * m["map50"] + 0.45 * m["map50_95"]
        if obj > best_wbf_obj:
            best_wbf_obj = obj
            best_wbf_cfg = cfg

    assert best_wbf_cfg is not None
    print(f"  Best WBF V16 config (Gold Val): {best_wbf_cfg}", flush=True)

    val_wbf = fuse_with_cfg(val_s2, val_p2, best_wbf_cfg)
    test_wbf = fuse_with_cfg(test_s2, test_p2, best_wbf_cfg)
    hn_wbf = fuse_with_cfg(hn_s2, hn_p2, best_wbf_cfg)

    val_wbf_flat = evaluate_with_per_class(val_gts, [list(r.detections) for r in val_wbf], default_thr=args.default_conf)
    test_wbf_flat = evaluate_with_per_class(test_gts, [list(r.detections) for r in test_wbf], default_thr=args.default_conf)

    # 3/5 Calibrate per-class F1 thresholds strictly on Gold Val
    print("3/5 Calibrating per-class F1 thresholds strictly on Gold Val...", flush=True)
    # In avg WBF, solo boxes are scaled by w1/(w1+w2) (~0.62), so lower bound adapts cleanly
    min_cal_thr = 0.18 if best_wbf_cfg["fusion_mode"] == "avg" else 0.22
    per_class_thrs = calibrate_per_class_thresholds(
        val_gts, [list(r.detections) for r in val_wbf], min_thr=min_cal_thr, max_thr=0.56
    )
    val_wbf_cal = evaluate_with_per_class(
        val_gts, [list(r.detections) for r in val_wbf], default_thr=args.default_conf, per_class=per_class_thrs
    )
    test_wbf_cal = evaluate_with_per_class(
        test_gts, [list(r.detections) for r in test_wbf], default_thr=args.default_conf, per_class=per_class_thrs
    )
    hn_wbf_cal = eval_hn_list([list(r.detections) for r in hn_wbf], default_thr=args.default_conf, per_class=per_class_thrs)
    print(f"  Per-class thresholds: {per_class_thrs}", flush=True)
    print(
        f"  [Val ] WBF cal: mAP50={val_wbf_cal['map50']:.4f} mAP95={val_wbf_cal['map50_95']:.4f} "
        f"F1={val_wbf_cal['macro_f1']:.4f} R={val_wbf_cal['macro_recall']:.4f} HN_FP={val_wbf_cal['hard_negatives']['fp_image_rate']:.2%} ({val_wbf_cal['hard_negatives']['total_fp_boxes']} boxes)",
        flush=True,
    )
    print(
        f"  [Test] WBF cal: mAP50={test_wbf_cal['map50']:.4f} mAP95={test_wbf_cal['map50_95']:.4f} "
        f"F1={test_wbf_cal['macro_f1']:.4f} R={test_wbf_cal['macro_recall']:.4f} HN_FP={test_wbf_cal['hard_negatives']['fp_image_rate']:.2%} ({test_wbf_cal['hard_negatives']['total_fp_boxes']} boxes)",
        flush=True,
    )

    # 4/5 Tune Two-Stage V16 (11-class MobileNetV3-Large V16 background_not_waste FP rejection) on Gold Val
    print("4/5 Running 11-class MobileNetV3-Large V16 & tuning Two-Stage FP rejection on Gold Val...", flush=True)
    clf = MobileNetClassifier(args.classifier, device="auto", prefer_onnx=False)
    adapter = MobileNetBatchAdapter(clf)
    cls_tuple = tuple(adapter.class_names)

    val_probs = precompute_classifier_probs(val_imgs, val_wbf, adapter)
    test_probs = precompute_classifier_probs(test_imgs, test_wbf, adapter)
    hn_probs = precompute_classifier_probs(indep_hn_imgs, hn_wbf, adapter)

    base_val_rec = val_wbf_cal["macro_recall"]
    base_val_hn_boxes = max(1, val_wbf_cal["hard_negatives"]["total_fp_boxes"])

    best_ts_cfg = None
    best_ts_score = -1e9
    for bg_thr in (0.18, 0.21, 0.24, 0.28, 0.34, 0.42):
        for strong_bg in (0.42, 0.50, 0.60):
            if strong_bg < bg_thr:
                continue
            for override_thr in (0.52, 0.62, 0.72):
                for bg_damp in (0.35, 0.55, 0.75):
                    for rej_top1 in (True, False):
                        ts_val_preds = apply_cached_two_stage(
                            val_wbf,
                            val_probs,
                            class_names=cls_tuple,
                            scoring_mode="filter",
                            bg_thr=bg_thr,
                            strong_bg_thr=strong_bg,
                            bg_override_thr=override_thr,
                            reject_bg_top1=rej_top1,
                            bg_damp=bg_damp,
                        )
                        m = eval_operating_fast(
                            val_gts, ts_val_preds, default_thr=args.default_conf, per_class=per_class_thrs
                        )
                        rec_delta = m["macro_recall"] - base_val_rec
                        hn_box_red = (base_val_hn_boxes - m["hn_fp_boxes"]) / base_val_hn_boxes
                        feasible = (rec_delta >= -0.02) and (hn_box_red >= 0.40)
                        score = (
                            (10.0 if feasible else 0.0)
                            + 1.5 * m["macro_f1"]
                            + 0.7 * min(0.80, hn_box_red)
                            + 3.0 * min(0.0, rec_delta + 0.02)
                            + 2.0 * min(0.0, hn_box_red - 0.40)
                        )
                        if score > best_ts_score:
                            best_ts_score = score
                            best_ts_cfg = {
                                "scoring_mode": "filter",
                                "background_reject_threshold": bg_thr,
                                "strong_background_reject_threshold": strong_bg,
                                "background_override_threshold": override_thr,
                                "reject_when_background_top1": rej_top1,
                                "background_damp_strength": bg_damp,
                                "val_hn_box_reduction": round(hn_box_red, 4),
                                "val_recall_delta": round(rec_delta, 4),
                            }

    assert best_ts_cfg is not None
    print(f"  Best Two-Stage V16 config (Gold Val): {best_ts_cfg}", flush=True)

    ts_val_preds = apply_cached_two_stage(
        val_wbf,
        val_probs,
        class_names=cls_tuple,
        scoring_mode=str(best_ts_cfg["scoring_mode"]),
        bg_thr=float(best_ts_cfg["background_reject_threshold"]),
        strong_bg_thr=float(best_ts_cfg["strong_background_reject_threshold"]),
        bg_override_thr=float(best_ts_cfg["background_override_threshold"]),
        reject_bg_top1=bool(best_ts_cfg["reject_when_background_top1"]),
        bg_damp=float(best_ts_cfg["background_damp_strength"]),
    )
    ts_test_preds = apply_cached_two_stage(
        test_wbf,
        test_probs,
        class_names=cls_tuple,
        scoring_mode=str(best_ts_cfg["scoring_mode"]),
        bg_thr=float(best_ts_cfg["background_reject_threshold"]),
        strong_bg_thr=float(best_ts_cfg["strong_background_reject_threshold"]),
        bg_override_thr=float(best_ts_cfg["background_override_threshold"]),
        reject_bg_top1=bool(best_ts_cfg["reject_when_background_top1"]),
        bg_damp=float(best_ts_cfg["background_damp_strength"]),
    )
    ts_hn_preds = apply_cached_two_stage(
        hn_wbf,
        hn_probs,
        class_names=cls_tuple,
        scoring_mode=str(best_ts_cfg["scoring_mode"]),
        bg_thr=float(best_ts_cfg["background_reject_threshold"]),
        strong_bg_thr=float(best_ts_cfg["strong_background_reject_threshold"]),
        bg_override_thr=float(best_ts_cfg["background_override_threshold"]),
        reject_bg_top1=bool(best_ts_cfg["reject_when_background_top1"]),
        bg_damp=float(best_ts_cfg["background_damp_strength"]),
    )

    val_ts_m = evaluate_with_per_class(val_gts, ts_val_preds, default_thr=args.default_conf, per_class=per_class_thrs)
    test_ts_m = evaluate_with_per_class(test_gts, ts_test_preds, default_thr=args.default_conf, per_class=per_class_thrs)
    hn_ts_m = eval_hn_list(ts_hn_preds, default_thr=args.default_conf, per_class=per_class_thrs)

    val_fp_red = (
        val_wbf_cal["hard_negatives"]["total_fp_boxes"] - val_ts_m["hard_negatives"]["total_fp_boxes"]
    ) / max(1, val_wbf_cal["hard_negatives"]["total_fp_boxes"])
    test_fp_red = (
        test_wbf_cal["hard_negatives"]["total_fp_boxes"] - test_ts_m["hard_negatives"]["total_fp_boxes"]
    ) / max(1, test_wbf_cal["hard_negatives"]["total_fp_boxes"])
    indep_fp_red = (hn_wbf_cal["total_fp_boxes"] - hn_ts_m["total_fp_boxes"]) / max(1, hn_wbf_cal["total_fp_boxes"])

    print(
        f"  [Two-Stage Val ] mAP50={val_ts_m['map50']:.4f} mAP95={val_ts_m['map50_95']:.4f} F1={val_ts_m['macro_f1']:.4f} "
        f"R={val_ts_m['macro_recall']:.4f} (dR={val_ts_m['macro_recall']-val_wbf_cal['macro_recall']:+.4f}) "
        f"HN boxes {val_wbf_cal['hard_negatives']['total_fp_boxes']}->{val_ts_m['hard_negatives']['total_fp_boxes']} ({val_fp_red:.1%} drop)",
        flush=True,
    )
    print(
        f"  [Two-Stage Test] mAP50={test_ts_m['map50']:.4f} mAP95={test_ts_m['map50_95']:.4f} F1={test_ts_m['macro_f1']:.4f} "
        f"R={test_ts_m['macro_recall']:.4f} (dR={test_ts_m['macro_recall']-test_wbf_cal['macro_recall']:+.4f}) "
        f"HN boxes {test_wbf_cal['hard_negatives']['total_fp_boxes']}->{test_ts_m['hard_negatives']['total_fp_boxes']} ({test_fp_red:.1%} drop)",
        flush=True,
    )
    print(
        f"  [Two-Stage Indep 40 HN] boxes {hn_wbf_cal['total_fp_boxes']}->{hn_ts_m['total_fp_boxes']} ({indep_fp_red:.1%} drop), "
        f"FP imgs {hn_wbf_cal['images_with_fp']}/{hn_wbf_cal['num_images']} -> {hn_ts_m['images_with_fp']}/{hn_ts_m['num_images']}",
        flush=True,
    )

    # Save configs/v16_per_class_thresholds.json & verify with production loader
    cfg_payload = {
        "version": "v16",
        "calibrated_on": str(args.gold_dir / "images" / "val"),
        "default_threshold": args.default_conf,
        "disabled_classes": [],
        "per_class_thresholds": per_class_thrs,
        "wbf_v16": best_wbf_cfg,
        "two_stage_v16": {
            "classifier_path": str(args.classifier.relative_to(REPO)).replace("\\", "/"),
            "scoring_mode": best_ts_cfg["scoring_mode"],
            "background_reject_threshold": best_ts_cfg["background_reject_threshold"],
            "strong_background_reject_threshold": best_ts_cfg["strong_background_reject_threshold"],
            "background_override_threshold": best_ts_cfg["background_override_threshold"],
            "reject_when_background_top1": best_ts_cfg["reject_when_background_top1"],
            "background_damp_strength": best_ts_cfg["background_damp_strength"],
        },
        "sahi_v16": {
            "adaptive": True,
            "tile_size": 640,
            "min_side_to_tile": 500,
            "overlap": 0.2,
            "merge": "nmm",
            "ios_threshold": 0.48,
        },
    }
    args.out_config.parent.mkdir(parents=True, exist_ok=True)
    args.out_config.write_text(json.dumps(cfg_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    loaded_pairs, loaded_disabled = load_threshold_configuration(args.out_config)
    assert len(loaded_pairs) == len(DETECTION_CLASS_NAMES) and loaded_disabled == ()
    print(f"  Saved & verified {args.out_config}", flush=True)

    # 5/5 Adaptive SAHI + NMM & Two-Stage Stress Tests
    print("5/5 Running Adaptive SAHI+NMM & Two-Stage stress tests...", flush=True)
    if best_wbf_cfg["fusion_mode"] == "avg":
        wbf_live = FusionDetector(
            (det_s2, det_p2),
            fusion_mode="avg",
            weights=tuple(best_wbf_cfg["weights"]),
            score_powers=tuple(best_wbf_cfg["score_powers"]),
            iou_threshold=float(best_wbf_cfg["iou_threshold"]),
            confidence_threshold=float(best_wbf_cfg["input_threshold"]),
            output_threshold=0.04,
            coord_reference_index=int(best_wbf_cfg["coord_reference_index"]),
            coord_snap_alpha=float(best_wbf_cfg["coord_snap_alpha"]),
        )
    else:
        wbf_live = FusionDetector(
            (det_s2, det_p2),
            fusion_mode="consensus",
            weights=tuple(best_wbf_cfg["weights"]),
            score_powers=tuple(best_wbf_cfg["score_powers"]),
            coord_weights=tuple(best_wbf_cfg["coord_weights"]),
            single_factor=float(best_wbf_cfg["single_factor"]),
            agree_bonus=float(best_wbf_cfg["agree_bonus"]),
            iou_threshold=float(best_wbf_cfg["iou_threshold"]),
            confidence_threshold=float(best_wbf_cfg["input_threshold"]),
            output_threshold=0.04,
        )
    sahi_live = TiledDetector(
        wbf_live,
        tile_size=640,
        overlap=0.2,
        adaptive=True,
        merge="nmm",
        iou_threshold=0.50,
        ios_threshold=0.48,
    )
    ts_live = TwoStageDetector(
        wbf_live,
        adapter,
        scoring_mode=str(best_ts_cfg["scoring_mode"]),
        background_reject_threshold=float(best_ts_cfg["background_reject_threshold"]),
        strong_background_reject_threshold=float(best_ts_cfg["strong_background_reject_threshold"]),
        background_override_threshold=float(best_ts_cfg["background_override_threshold"]),
        reject_when_background_top1=bool(best_ts_cfg["reject_when_background_top1"]),
        background_damp_strength=float(best_ts_cfg["background_damp_strength"]),
    )
    sahi_ts_live = TwoStageDetector(
        sahi_live,
        adapter,
        scoring_mode=str(best_ts_cfg["scoring_mode"]),
        background_reject_threshold=float(best_ts_cfg["background_reject_threshold"]),
        strong_background_reject_threshold=float(best_ts_cfg["strong_background_reject_threshold"]),
        background_override_threshold=float(best_ts_cfg["background_override_threshold"]),
        reject_when_background_top1=bool(best_ts_cfg["reject_when_background_top1"]),
        background_damp_strength=float(best_ts_cfg["background_damp_strength"]),
    )

    stress_candidates: list[tuple[str, Path, tuple[int, int, int, int] | None]] = []
    cal20_dir = REPO / "data" / "benchmark_gold_v16_draft" / "calibration_20" / "images"
    if cal20_dir.is_dir():
        for tag in ("kho_14", "kho_17", "kho_19", "kho_20"):
            matches = sorted(p for p in cal20_dir.iterdir() if tag in p.name)
            if matches:
                stress_candidates.append((tag, matches[0], None))
    user_crop = Path(
        r"C:\Users\ad\.gemini\antigravity\brain\2e0cdf8e-0ff3-4c01-95ad-3ee39144a066\.user_uploaded\media_1795932533618_8ee315ab.jpg"
    )
    if user_crop.is_file():
        # Clean inner street photo crop of dan_anh_130836_712.png from the Streamlit screenshot
        stress_candidates.append(("dan_anh_street_crop", user_crop, (322, 205, 560, 444)))
        stress_candidates.append(("dan_anh_full_screen", user_crop, None))

    overlay_dir = REPO / "reports" / "v16_recovery" / "task9_stress_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    stress_results: dict[str, dict] = {}
    for tag, img_path, crop_rect in stress_candidates:
        with Image.open(img_path) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
        if crop_rect is not None:
            rgb = rgb.crop(crop_rect)
        full_raw = wbf_live.detect_pil(rgb)
        full_kept = apply_class_thresholds(full_raw, args.default_conf, per_class_thrs)
        ts_raw = ts_live.detect_pil(rgb)
        ts_kept = apply_class_thresholds(ts_raw, args.default_conf, per_class_thrs)
        sahi_ts_raw = sahi_ts_live.detect_pil(rgb)
        sahi_ts_kept = apply_class_thresholds(sahi_ts_raw, args.default_conf, per_class_thrs)

        draw_detections(rgb, sahi_ts_kept).save(overlay_dir / f"{tag}_sahi_nmm_ts.jpg", quality=92)
        draw_detections(rgb, ts_kept).save(overlay_dir / f"{tag}_wbf_twostage.jpg", quality=92)
        stress_results[tag] = {
            "path": str(img_path),
            "size": list(rgb.size),
            "wbf_full_boxes": len(full_kept.detections),
            "wbf_full_classes": sorted({d.class_id for d in full_kept.detections}),
            "wbf_full_ms": round(full_raw.inference_ms or 0.0, 1),
            "wbf_twostage_boxes": len(ts_kept.detections),
            "wbf_twostage_rejected_bg": ts_live.last_rejected_background_count,
            "wbf_twostage_classes": sorted({d.class_id for d in ts_kept.detections}),
            "sahi_nmm_tiles": sahi_live.last_tile_count,
            "sahi_nmm_ts_boxes": len(sahi_ts_kept.detections),
            "sahi_nmm_ts_rejected_bg": sahi_ts_live.last_rejected_background_count,
            "sahi_nmm_ts_classes": sorted({d.class_id for d in sahi_ts_kept.detections}),
            "sahi_nmm_ts_ms": round(sahi_ts_raw.inference_ms or 0.0, 1),
        }
        print(
            f"  [Stress {tag:19s} {rgb.size[0]}x{rgb.size[1]}] "
            f"WBF={len(full_kept.detections)} ({full_raw.inference_ms:.0f}ms) | "
            f"TwoStage={len(ts_kept.detections)} (rej={ts_live.last_rejected_background_count}) | "
            f"SAHI+NMM+TS={len(sahi_ts_kept.detections)} (tiles={sahi_live.last_tile_count}, rej={sahi_ts_live.last_rejected_background_count}, {sahi_ts_raw.inference_ms:.0f}ms)",
            flush=True,
        )

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "gold_dir": str(args.gold_dir),
        "wbf_v16_config": best_wbf_cfg,
        "per_class_thresholds": per_class_thrs,
        "two_stage_v16_config": best_ts_cfg,
        "gold_val": {
            "yolo11s_s2": val_s2_m,
            "yolo11s_p2": val_p2_m,
            "wbf_v16_flat_028": val_wbf_flat,
            "wbf_v16_per_class": val_wbf_cal,
            "wbf_v16_twostage": val_ts_m,
        },
        "gold_test": {
            "yolo11s_s2": test_s2_m,
            "yolo11s_p2": test_p2_m,
            "wbf_v16_flat_028": test_wbf_flat,
            "wbf_v16_per_class": test_wbf_cal,
            "wbf_v16_twostage": test_ts_m,
        },
        "independent_vn_hn_40": {
            "wbf_v16_per_class": hn_wbf_cal,
            "wbf_v16_twostage": hn_ts_m,
            "fp_box_reduction_rate": round(indep_fp_red, 4),
        },
        "two_stage_deltas": {
            "gold_val_fp_box_reduction": round(val_fp_red, 4),
            "gold_val_recall_delta": round(val_ts_m["macro_recall"] - val_wbf_cal["macro_recall"], 4),
            "gold_test_fp_box_reduction": round(test_fp_red, 4),
            "gold_test_recall_delta": round(test_ts_m["macro_recall"] - test_wbf_cal["macro_recall"], 4),
            "indep_vn_hn_fp_box_reduction": round(indep_fp_red, 4),
        },
        "stress_tests": stress_results,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved full report to {args.out_report} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
