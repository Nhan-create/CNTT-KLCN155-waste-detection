"""Evaluate any detector backend (SSDLite, YOLO, WBF, optional SAHI) on Gold Benchmark V16.

Computes 101-point COCO AP@0.5, mAP@0.5:0.95, per-class Precision/Recall/F1, Hard Negative FP
rate on 0-box images, and average latency (ms/image).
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

from src.app.detection_logic import build_detection_pipeline
from src.app.detection_settings import (
    DetectionWebSettings,
    detector_input_threshold,
    paths_for_backend,
    tertiary_path_for_backend,
)
from src.detection.evaluation import match_predictions
from src.detection.factory import create_detector
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.types import BoundingBox, Detection

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_gt(lbl_path: Path, width: int, height: int) -> list[Detection]:
    if not lbl_path.is_file():
        return []
    out: list[Detection] = []
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ps = line.strip().split()
        if len(ps) < 5:
            continue
        cid = int(ps[0])
        xc, yc, bw, bh = (float(v) for v in ps[1:5])
        box = BoundingBox(
            (xc - bw / 2) * width,
            (yc - bh / 2) * height,
            (xc + bw / 2) * width,
            (yc + bh / 2) * height,
        ).clip(width, height)
        if box is not None and 0 <= cid < len(DETECTION_CLASS_NAMES):
            out.append(Detection(cid, DETECTION_CLASS_NAMES[cid], 1.0, box))
    return out


def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.01]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def evaluate_predictions(
    all_gt: list[list[Detection]],
    all_pred: list[list[Detection]],
    conf_thr: float,
) -> dict:
    iou_thrs = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    per_class: dict[str, dict] = {}
    ap50_list, ap95_list = [], []

    for cid, cname in enumerate(DETECTION_CLASS_NAMES):
        total_gt = sum(1 for gts in all_gt for g in gts if g.class_index == cid)
        if total_gt == 0:
            per_class[cname] = {"objects": 0, "ap50": 0.0, "map50_95": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
            continue

        aps_per_iou = []
        tp_at_thr = fp_at_thr = 0
        for iou_t in iou_thrs:
            scored: list[tuple[float, int]] = []
            for gts, preds in zip(all_gt, all_pred, strict=True):
                gt_c = [g for g in gts if g.class_index == cid]
                pr_c = [p for p in preds if p.class_index == cid]
                if not pr_c:
                    continue
                matches = match_predictions(pr_c, gt_c, iou_threshold=iou_t)
                for p, is_tp in zip(pr_c, matches, strict=True):
                    scored.append((p.confidence, int(is_tp)))
                    if iou_t == 0.5 and p.confidence >= conf_thr:
                        if is_tp:
                            tp_at_thr += 1
                        else:
                            fp_at_thr += 1
            if not scored:
                aps_per_iou.append(0.0)
                continue
            scored.sort(key=lambda x: -x[0])
            tps = np.cumsum([s[1] for s in scored], dtype=np.float64)
            fps = np.cumsum([1 - s[1] for s in scored], dtype=np.float64)
            recs = tps / total_gt
            precs = tps / np.maximum(tps + fps, 1e-9)
            aps_per_iou.append(compute_ap_101(recs, precs))

        p_op = tp_at_thr / max(1, tp_at_thr + fp_at_thr)
        r_op = tp_at_thr / max(1, total_gt)
        f1_op = (2 * p_op * r_op / (p_op + r_op)) if (p_op + r_op) > 0 else 0.0
        ap50_list.append(aps_per_iou[0])
        ap95_list.append(float(np.mean(aps_per_iou)))
        per_class[cname] = {
            "objects": total_gt,
            "precision": round(p_op, 4),
            "recall": round(r_op, 4),
            "f1": round(f1_op, 4),
            "ap50": round(aps_per_iou[0], 4),
            "map50_95": round(float(np.mean(aps_per_iou)), 4),
        }

    # Hard Negative FP rate on 0-box images
    hn_total = hn_fp_imgs = hn_fp_boxes = 0
    for gts, preds in zip(all_gt, all_pred, strict=True):
        if len(gts) == 0:
            hn_total += 1
            kept = [p for p in preds if p.confidence >= conf_thr]
            if kept:
                hn_fp_imgs += 1
                hn_fp_boxes += len(kept)

    active_recalls = [m["recall"] for m in per_class.values() if m["objects"] > 0]
    return {
        "conf_threshold": conf_thr,
        "map50": round(float(np.mean(ap50_list)) if ap50_list else 0.0, 4),
        "map50_95": round(float(np.mean(ap95_list)) if ap95_list else 0.0, 4),
        "macro_precision": round(float(np.mean([m["precision"] for m in per_class.values() if m["objects"] > 0])) if active_recalls else 0.0, 4),
        "macro_recall": round(float(np.mean(active_recalls)) if active_recalls else 0.0, 4),
        "min_class_recall": round(min(active_recalls) if active_recalls else 0.0, 4),
        "zero_recall_classes": [k for k, m in per_class.items() if m["objects"] > 0 and m["recall"] == 0.0],
        "hard_negatives": {
            "num_images": hn_total,
            "images_with_fp": hn_fp_imgs,
            "total_fp_boxes": hn_fp_boxes,
            "fp_image_rate": round(hn_fp_imgs / max(1, hn_total), 4),
        },
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate waste detector backends on Gold Benchmark.")
    parser.add_argument("--gold-dir", type=Path, default=REPO / "data" / "benchmark_gold_v16")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--backends", nargs="+", default=["ssdlite", "yolo11s", "wbf"])
    parser.add_argument("--model-path", type=Path, default=None, help="Optional checkpoint override when evaluating a single backend")
    parser.add_argument("--conf", type=float, default=0.28)
    parser.add_argument("--sahi", action="store_true")
    parser.add_argument("--out", type=Path, default=REPO / "reports" / "v16_recovery" / "eval_gold.json")
    args = parser.parse_args()

    img_dir = args.gold_dir / "images" / args.split
    lbl_dir = args.gold_dir / "labels" / args.split
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        raise SystemExit(f"No images found in {img_dir}")

    results_out = {"gold_dir": str(args.gold_dir), "split": args.split, "num_images": len(imgs), "backends": {}}
    base_settings = DetectionWebSettings(confidence_threshold=0.05, enable_tiling=args.sahi)

    for backend in args.backends:
        if args.model_path is not None and len(args.backends) == 1:
            primary, secondary, tertiary = str(args.model_path), None, None
        else:
            primary, secondary = paths_for_backend(base_settings, backend)
            tertiary = tertiary_path_for_backend(base_settings, backend)
        from dataclasses import replace

        s = replace(
            base_settings,
            backend=backend,
            model_path=primary,
            secondary_model_path=secondary,
            tertiary_model_path=tertiary,
        )
        base = create_detector(
            s.backend,
            s.model_path,
            secondary_model_path=s.secondary_model_path,
            tertiary_model_path=s.tertiary_model_path,
            device=s.device,
            confidence_threshold=detector_input_threshold(s),
            iou_threshold=s.iou_threshold,
            max_detections=s.max_detections,
            fusion_weights=s.fusion_weights,
            fusion_score_powers=s.fusion_score_powers,
            fusion_iou_threshold=s.fusion_iou_threshold,
            fusion_input_threshold=s.fusion_input_threshold,
            fusion_mode=s.fusion_mode,
            fusion_single_factor=s.fusion_single_factor,
            fusion_agree_bonus=s.fusion_agree_bonus,
            fusion_coord_weights=s.fusion_coord_weights,
        )
        det = build_detection_pipeline(base, s)

        all_gt: list[list[Detection]] = []
        all_pred: list[list[Detection]] = []
        t0 = time.perf_counter()
        for p in imgs:
            with Image.open(p) as opened:
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
            all_gt.append(load_gt(lbl_dir / f"{p.stem}.txt", *rgb.size))
            res = det.detect_pil(rgb)
            all_pred.append(list(res.detections))
        avg_ms = (time.perf_counter() - t0) * 1000.0 / len(imgs)

        metrics = evaluate_predictions(all_gt, all_pred, conf_thr=args.conf)
        metrics["avg_ms_per_image"] = round(avg_ms, 1)
        results_out["backends"][backend] = metrics
        print(
            f"[{backend}] mAP@0.5={metrics['map50']:.4f} mAP@0.5:0.95={metrics['map50_95']:.4f} "
            f"min_recall={metrics['min_class_recall']:.4f} HN_FP={metrics['hard_negatives']['fp_image_rate']:.2%} "
            f"({avg_ms:.0f} ms/img)",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results_out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
