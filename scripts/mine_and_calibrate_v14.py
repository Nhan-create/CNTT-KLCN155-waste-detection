"""Hard-Example Mining (Zero-Miss & Zero-Misclassification Loop) + WBF/Threshold Calibration & Full Benchmark."""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.app.classifier_service import MobileNetClassifier
from src.app.detection_logic import apply_class_thresholds, build_detection_pipeline
from src.app.detection_settings import DetectionWebSettings
from src.data.detection_manifest import read_yolo_labels
from src.detection.coordinates import extract_context_square_crop
from src.detection.factory import create_detector
from src.detection.fusion import box_iou
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.types import BoundingBox, Detection, DetectionResult

DET_ROOT = REPO / "data" / "v14_mac" / "detection"
CLS_ROOT = REPO / "data" / "v14_mac" / "classifier"
HN_BENCH_DIR = REPO / "data" / "v14_mac" / "hard_negatives_eval"
V14_ART = REPO / "artifacts" / "v14_mac"


def load_gt_detections(img_path: Path, width: int, height: int) -> list[Detection]:
    lbl_path = img_path.parents[2] / "labels" / img_path.parent.name / f"{img_path.stem}.txt"
    rows = read_yolo_labels(lbl_path, allow_missing=True)
    out = []
    for cid, xc, yc, bw, bh in rows:
        x1 = max(0.0, (xc - bw * 0.5) * width)
        y1 = max(0.0, (yc - bh * 0.5) * height)
        x2 = min(float(width), (xc + bw * 0.5) * width)
        y2 = min(float(height), (yc + bh * 0.5) * height)
        if x2 > x1 and y2 > y1:
            out.append(Detection(cid, DETECTION_CLASS_NAMES[cid], 1.0, BoundingBox(x1, y1, x2, y2)))
    return out


def analyze_split_errors(detector, split_txt: Path, conf_thr: float = 0.30, per_cls_thr: dict[str, float] | None = None) -> dict:
    """Detailed instance-level evaluation separating Localization Misses vs Class Misclassifications vs Background FPs."""
    img_paths = [Path(ln.strip()) for ln in split_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    unique_paths = list(dict.fromkeys(p for p in img_paths if p.is_file()))

    total_gt = 0
    matched_correct_cls = 0
    matched_wrong_cls = 0
    missed_objects = 0
    bg_false_positives = 0
    total_preds = 0

    per_cls_gt = collections.Counter()
    per_cls_tp = collections.Counter()
    per_cls_pred = collections.Counter()
    confusion_pairs = collections.Counter()
    hard_images: list[tuple[Path, int, int, int]] = []  # (path, n_miss, n_wrong_cls, n_fp)

    for p in unique_paths:
        with Image.open(p) as opened:
            im = ImageOps.exif_transpose(opened).convert("RGB")
            w, h = im.size
            raw_res = detector.detect_pil(im)
        res = apply_class_thresholds(raw_res, conf_thr, per_cls_thr or {})
        preds = list(res.detections)
        gts = load_gt_detections(p, w, h)

        total_gt += len(gts)
        total_preds += len(preds)
        for g in gts:
            per_cls_gt[g.class_id] += 1
        for pr in preds:
            per_cls_pred[pr.class_id] += 1

        # Step 1: Same-class greedy matching (IoU >= 0.50)
        used_gt: set[int] = set()
        used_pr: set[int] = set()
        for pr_i in sorted(range(len(preds)), key=lambda idx: -preds[idx].confidence):
            pr = preds[pr_i]
            best_ov, best_g = 0.0, -1
            for g_i, g in enumerate(gts):
                if g_i in used_gt or g.class_index != pr.class_index:
                    continue
                ov = box_iou(pr.box, g.box)
                if ov >= 0.50 and ov > best_ov:
                    best_ov, best_g = ov, g_i
            if best_g >= 0:
                used_gt.add(best_g)
                used_pr.add(pr_i)
                matched_correct_cls += 1
                per_cls_tp[pr.class_id] += 1

        # Step 2: Among unmatched GT and unmatched preds, separate Wrong-Class Box vs Pure Missed Object!
        img_wrong = 0
        for g_i, g in enumerate(gts):
            if g_i in used_gt:
                continue
            best_ov, best_pr = 0.0, -1
            for pr_i, pr in enumerate(preds):
                if pr_i in used_pr:
                    continue
                ov = box_iou(pr.box, g.box)
                if pr.class_index != g.class_index and ov >= 0.45 and ov > best_ov:
                    best_ov, best_pr = ov, pr_i
            if best_pr >= 0:
                used_gt.add(g_i)
                used_pr.add(best_pr)
                matched_wrong_cls += 1
                img_wrong += 1
                confusion_pairs[f"{g.class_id} -> {preds[best_pr].class_id}"] += 1

        img_miss = len(gts) - len(used_gt)
        img_fp = len(preds) - len(used_pr)
        missed_objects += img_miss
        bg_false_positives += img_fp
        if img_miss > 0 or img_wrong > 0 or (len(gts) == 0 and img_fp > 0):
            hard_images.append((p, img_miss, img_wrong, img_fp))

    precision = matched_correct_cls / max(1, total_preds)
    recall = matched_correct_cls / max(1, total_gt)
    loc_recall = (matched_correct_cls + matched_wrong_cls) / max(1, total_gt)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    cls_acc_given_localized = matched_correct_cls / max(1, matched_correct_cls + matched_wrong_cls)

    per_class = {}
    for cname in DETECTION_CLASS_NAMES:
        tp = per_cls_tp[cname]
        gt_n = per_cls_gt[cname]
        pr_n = per_cls_pred[cname]
        cp = tp / max(1, pr_n)
        cr = tp / max(1, gt_n)
        cf1 = (2 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
        per_class[cname] = {
            "gt": gt_n,
            "tp": tp,
            "pred": pr_n,
            "precision": round(cp, 4),
            "recall": round(cr, 4),
            "f1": round(cf1, 4),
        }

    return {
        "images": len(unique_paths),
        "total_gt_objects": total_gt,
        "true_positives": matched_correct_cls,
        "wrong_class_detections": matched_wrong_cls,
        "missed_objects": missed_objects,
        "background_fp": bg_false_positives,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "localization_recall": round(loc_recall, 4),
        "class_accuracy_on_localized": round(cls_acc_given_localized, 4),
        "top_confusions": dict(confusion_pairs.most_common(12)),
        "per_class": per_class,
        "_hard_images": hard_images,
    }


def run_hard_mining() -> None:
    """Mine training errors ONLY (zero val/test leakage!) and build hard-boosted manifest + hard classifier crops."""
    y11_pt = V14_ART / "yolo11s_v14" / "weights" / "best.pt"
    det = create_detector("yolo11s", y11_pt, device="auto", confidence_threshold=0.28, iou_threshold=0.55)
    print("[Hard-Mining] Scanning training split for missed objects & confused classes...", flush=True)
    rep = analyze_split_errors(det, DET_ROOT / "train.txt", conf_thr=0.28)
    hard_imgs = rep.pop("_hard_images")
    print(
        f"[Hard-Mining] Train scan done: Recall={rep['recall']:.4f}, LocRecall={rep['localization_recall']:.4f}, "
        f"ClassAcc={rep['class_accuracy_on_localized']:.4f}, HardScenes={len(hard_imgs)}/{rep['images']}",
        flush=True,
    )
    print("[Hard-Mining] Top train confusions:", rep["top_confusions"], flush=True)

    base_lines = [ln.strip() for ln in (DET_ROOT / "train.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    hard_paths = [p.resolve().as_posix() for p, n_miss, n_wrong, n_fp in hard_imgs if (n_miss + n_wrong + n_fp) > 0]
    # Add 2 extra copies of hard error scenes so fine-tuning focuses directly on remaining blind spots!
    boosted_lines = base_lines + hard_paths + hard_paths
    boosted_txt = DET_ROOT / "train_hard_boosted.txt"
    boosted_txt.write_text("\n".join(boosted_lines) + "\n", encoding="utf-8")

    yaml_hard = (
        f"path: {DET_ROOT.resolve().as_posix()}\n"
        f"train: {boosted_txt.resolve().as_posix()}\n"
        f"val: {(DET_ROOT / 'val.txt').resolve().as_posix()}\n"
        f"test: {(DET_ROOT / 'test.txt').resolve().as_posix()}\n"
        "nc: 10\n"
        "names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(DETECTION_CLASS_NAMES))
        + "\n"
    )
    (DET_ROOT / "dataset_hard.yaml").write_text(yaml_hard, encoding="utf-8")

    # Also extract GT context-square crops from hard wrong-class & missed scenes into field_crops_train
    added_crops = 0
    for idx, (p, n_miss, n_wrong, _) in enumerate(hard_imgs):
        if n_wrong == 0 and n_miss == 0:
            continue
        with Image.open(p) as opened:
            im = ImageOps.exif_transpose(opened).convert("RGB")
            w, h = im.size
            gts = load_gt_detections(p, w, h)
            for b_i, g in enumerate(gts):
                sq = extract_context_square_crop(im, g.box, pad_ratio=0.14)
                if sq is None or min(sq.size) < 20:
                    continue
                if max(sq.size) > 288:
                    sq.thumbnail((288, 288), Image.Resampling.BILINEAR)
                dst = CLS_ROOT / "field_crops_train" / g.class_id / f"hardmine_{idx:04d}_{b_i}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                sq.save(dst, format="JPEG", quality=92)
                added_crops += 1

    print(
        f"[Hard-Mining] Wrote {boosted_txt} ({len(boosted_lines)} entries) & added {added_crops} hard crops.",
        flush=True,
    )


def optimize_per_class_thresholds(detector, val_txt: Path) -> dict[str, float]:
    """Tune per-class confidence thresholds on Val to maximize F1 with high recall."""
    img_paths = list(dict.fromkeys(Path(ln.strip()) for ln in val_txt.read_text(encoding="utf-8").splitlines() if ln.strip()))
    cached_preds: list[tuple[list[Detection], list[Detection]]] = []
    for p in img_paths:
        with Image.open(p) as opened:
            im = ImageOps.exif_transpose(opened).convert("RGB")
            w, h = im.size
            res = detector.detect_pil(im)
        cached_preds.append((list(res.detections), load_gt_detections(p, w, h)))

    best_thrs: dict[str, float] = {}
    grid = [round(0.28 + 0.02 * i, 2) for i in range(14)]  # 0.28 .. 0.54
    for c_idx, cname in enumerate(DETECTION_CLASS_NAMES):
        best_f1, best_t = -1.0, 0.30
        for thr in grid:
            tp = fp = fn = 0
            for preds, gts in cached_preds:
                c_preds = [pr for pr in preds if pr.class_index == c_idx and pr.confidence >= thr]
                c_gts = [g for g in gts if g.class_index == c_idx]
                used = set()
                for pr in sorted(c_preds, key=lambda d: -d.confidence):
                    ov_best, g_best = 0.0, -1
                    for gi, g in enumerate(c_gts):
                        if gi not in used:
                            ov = box_iou(pr.box, g.box)
                            if ov >= 0.50 and ov > ov_best:
                                ov_best, g_best = ov, gi
                    if g_best >= 0:
                        used.add(g_best)
                        tp += 1
                    else:
                        fp += 1
                fn += len(c_gts) - len(used)
            p_val = tp / max(1, tp + fp)
            r_val = tp / max(1, tp + fn)
            f1_val = (2.0 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
            if f1_val > best_f1:
                best_f1 = f1_val
                best_t = thr
        best_thrs[cname] = best_t
    return best_thrs


def eval_hard_negatives(detector, default_thr: float, per_cls: dict[str, float]) -> dict:
    hn_imgs = sorted(HN_BENCH_DIR.glob("*.jpg"))
    fp_imgs = 0
    fp_boxes = 0
    for hp in hn_imgs:
        with Image.open(hp) as im:
            raw = detector.detect_pil(im)
        filt = apply_class_thresholds(raw, default_thr, per_cls)
        if filt.detections:
            fp_imgs += 1
            fp_boxes += len(filt.detections)
    return {
        "num_images": len(hn_imgs),
        "images_with_fp": fp_imgs,
        "fp_per_image": round(fp_boxes / max(1, len(hn_imgs)), 4),
    }


def run_calibration_and_benchmark(y11_ckpt: Path, y8_ckpt: Path, ssd_ckpt: Path, cls_ckpt: Path) -> None:
    t0 = time.perf_counter()
    print("=== CALIBRATING & BENCHMARKING FULL PIPELINE (BEFORE vs AFTER) ===", flush=True)

    # 1. Baseline Legacy E4 WBF (what the Mac was previously falling back to!)
    e4_ssd = REPO / "artifacts" / "detection_v4_expanded" / "E4_ssdlite320_10cls" / "weights" / "best.pt"
    e4_y8 = REPO / "artifacts" / "detection_v4_expanded" / "E4_yolov8n_10cls" / "weights" / "best.pt"
    legacy_ssd_det = create_detector("ssdlite", e4_ssd, device="auto", confidence_threshold=0.35, iou_threshold=0.55)
    legacy_wbf_det = create_detector(
        "wbf", e4_ssd, secondary_model_path=e4_y8, device="auto",
        confidence_threshold=0.35, iou_threshold=0.55, fusion_mode="avg",
    )
    leg_ssd_test = analyze_split_errors(legacy_ssd_det, DET_ROOT / "test.txt", conf_thr=0.35)
    leg_ssd_test.pop("_hard_images", None)
    leg_wbf_test = analyze_split_errors(legacy_wbf_det, DET_ROOT / "test.txt", conf_thr=0.35)
    leg_wbf_test.pop("_hard_images", None)

    # 2. Build V14 Consensus WBF (SSDLite320 V14 + YOLOv8n V14 + YOLO11s V14) + Smart Two-Stage + Adaptive SAHI
    # Note: SSDLite320 has higher solo background FP on textures, so give it conservative solo weight (0.42)
    # while rewarding multi-model consensus (+0.24) and anchoring coordinates to sharp 640px YOLO models!
    base_wbf = create_detector(
        "wbf",
        ssd_ckpt,
        secondary_model_path=y8_ckpt,
        tertiary_model_path=y11_ckpt,
        device="auto",
        confidence_threshold=0.16,
        iou_threshold=0.55,
        fusion_mode="consensus",
        fusion_weights=(0.42, 0.92, 1.00),
        fusion_score_powers=(2.4, 1.0, 1.0),
        fusion_coord_weights=(0.06, 0.42, 0.52),
        fusion_single_factor=0.82,
        fusion_agree_bonus=0.24,
        fusion_input_threshold=0.14,
    )
    classifier = MobileNetClassifier(cls_ckpt, device="auto", prefer_onnx=False)

    settings_full = DetectionWebSettings(
        model_path=ssd_ckpt,
        backend="wbf",
        secondary_model_path=y8_ckpt,
        tertiary_model_path=y11_ckpt,
        confidence_threshold=0.18,
        iou_threshold=0.55,
        enable_tiling=True,
        tile_size=544,
        tile_overlap=0.25,
        enable_two_stage=True,
        classifier_path=cls_ckpt,
        two_stage_padding=0.14,
        two_stage_proposal_threshold=0.18,
        two_stage_scoring_mode="blend",
        two_stage_blend_weight=0.58,
    )
    full_pipeline_raw = build_detection_pipeline(base_wbf, settings_full, classifier)

    print("[Calibrate] Optimizing per-class thresholds on Validation split...", flush=True)
    opt_thrs = optimize_per_class_thresholds(full_pipeline_raw, DET_ROOT / "val.txt")
    print("[Calibrate] Optimal per-class thresholds:", opt_thrs, flush=True)

    # Save calibrated thresholds to configs/detection_thresholds_calibrated.json
    thr_json_path = REPO / "configs" / "detection_thresholds_calibrated.json"
    thr_json_path.write_text(
        json.dumps({"per_class_thresholds": opt_thrs}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Evaluate Val & Locked Test on V14 YOLO11s solo, V14 WBF Consensus, and V14 Full (WBF + SAHI + Two-Stage + Calibrated Thresholds)
    y11_det = create_detector("yolo11s", y11_ckpt, device="auto", confidence_threshold=0.28, iou_threshold=0.55)
    y11_test = analyze_split_errors(y11_det, DET_ROOT / "test.txt", conf_thr=0.28)
    y11_test.pop("_hard_images", None)

    wbf_only_test = analyze_split_errors(base_wbf, DET_ROOT / "test.txt", conf_thr=0.28)
    wbf_only_test.pop("_hard_images", None)

    full_val = analyze_split_errors(full_pipeline_raw, DET_ROOT / "val.txt", conf_thr=0.28, per_cls_thr=opt_thrs)
    full_val.pop("_hard_images", None)
    full_test = analyze_split_errors(full_pipeline_raw, DET_ROOT / "test.txt", conf_thr=0.28, per_cls_thr=opt_thrs)
    full_test.pop("_hard_images", None)
    hn_res = eval_hard_negatives(full_pipeline_raw, 0.28, opt_thrs)

    report = {
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "calibrated_per_class_thresholds": opt_thrs,
        "before_legacy_ssdlite_e4_test": {
            k: leg_ssd_test[k]
            for k in ("precision", "recall", "f1", "localization_recall", "class_accuracy_on_localized", "missed_objects", "wrong_class_detections")
        },
        "before_legacy_wbf_e4_test": {
            k: leg_wbf_test[k]
            for k in ("precision", "recall", "f1", "localization_recall", "class_accuracy_on_localized", "missed_objects", "wrong_class_detections")
        },
        "after_v14_yolo11s_test": {
            k: y11_test[k]
            for k in ("precision", "recall", "f1", "localization_recall", "class_accuracy_on_localized", "missed_objects", "wrong_class_detections")
        },
        "after_v14_wbf_consensus_test": {
            k: wbf_only_test[k]
            for k in ("precision", "recall", "f1", "localization_recall", "class_accuracy_on_localized", "missed_objects", "wrong_class_detections")
        },
        "after_v14_full_sahi_twostage_val": full_val,
        "after_v14_full_sahi_twostage_test": full_test,
        "hard_negatives_eval": hn_res,
    }
    (REPO / "configs" / "v14_recommended.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("=== FINAL BENCHMARK REPORT (BEFORE vs AFTER) ===", flush=True)
    print(json.dumps(
        {
            "before_legacy_ssdlite_e4_test": report["before_legacy_ssdlite_e4_test"],
            "before_legacy_wbf_e4_test": report["before_legacy_wbf_e4_test"],
            "after_v14_yolo11s_test": report["after_v14_yolo11s_test"],
            "after_v14_wbf_consensus_test": report["after_v14_wbf_consensus_test"],
            "after_v14_full_sahi_twostage_test_headline": {
                k: full_test[k]
                for k in ("precision", "recall", "f1", "localization_recall", "class_accuracy_on_localized", "missed_objects", "wrong_class_detections", "top_confusions")
            },
            "hard_negatives_eval": hn_res,
        },
        indent=2,
        ensure_ascii=False,
    ), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("mine", "calibrate"), required=True)
    parser.add_argument("--yolo11s-ckpt", type=Path, default=V14_ART / "yolo11s_v14_r2" / "weights" / "best.pt")
    parser.add_argument("--yolov8n-ckpt", type=Path, default=V14_ART / "yolov8n_v14_r2" / "weights" / "best.pt")
    parser.add_argument("--ssdlite-ckpt", type=Path, default=V14_ART / "ssdlite320_v14" / "weights" / "best.pt")
    parser.add_argument("--cls-ckpt", type=Path, default=V14_ART / "mobilenetv3_v14" / "best_model.pt")
    args = parser.parse_args()

    if args.mode == "mine":
        run_hard_mining()
    else:
        y11 = args.yolo11s_ckpt if args.yolo11s_ckpt.is_file() else (V14_ART / "yolo11s_v14" / "weights" / "best.pt")
        y8 = args.yolov8n_ckpt if args.yolov8n_ckpt.is_file() else (V14_ART / "yolov8n_v14" / "weights" / "best.pt")
        run_calibration_and_benchmark(y11, y8, args.ssdlite_ckpt, args.cls_ckpt)


if __name__ == "__main__":
    main()
