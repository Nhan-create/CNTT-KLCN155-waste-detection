"""Run complete V16 Final Acceptance Suite (Task 10 / Gate 4):
  1. RTX 2050 warm latency benchmark (Full & Adaptive SAHI+NMM)
  2. Real-world VN street field evaluation on D:\\Hinh_Anh_Rac (V15 vs V16) + side-by-side overlays
  3. Legacy Locked Test 363 historical thesis comparison table (read-only)
  4. Protected original thesis artifacts SHA-256 integrity verification
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.eval_on_gold import evaluate_predictions, load_gt
from src.app.classifier_service import MobileNetClassifier
from src.app.detection_logic import build_detection_pipeline
from src.app.detection_settings import (
    DEFAULT_CLASSIFIER_V16_PATH,
    DEFAULT_SSDLITE_V15_PATH,
    DEFAULT_SSDLITE_V16_PATH,
    DEFAULT_V16_THRESHOLDS_PATH,
    DEFAULT_YOLO11S_P2_V16_PATH,
    DEFAULT_YOLO11S_V14_PATH,
    DEFAULT_YOLO11S_V15_PATH,
    DEFAULT_YOLO11S_V16_PATH,
    DetectionWebSettings,
    detector_input_threshold,
    load_threshold_configuration,
    parse_detection_settings,
)
from src.detection.factory import create_detector
from src.detection.two_stage import MobileNetBatchAdapter
from src.detection.visualization import draw_detections

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pipeline_from_settings(settings: DetectionWebSettings, classifier=None):
    base = create_detector(
        settings.backend,
        settings.model_path,
        secondary_model_path=settings.secondary_model_path,
        tertiary_model_path=settings.tertiary_model_path,
        device=settings.device,
        confidence_threshold=detector_input_threshold(settings),
        iou_threshold=settings.iou_threshold,
        image_size=settings.image_size,
        max_detections=settings.max_detections,
        fusion_weights=settings.fusion_weights,
        fusion_score_powers=settings.fusion_score_powers,
        fusion_iou_threshold=settings.fusion_iou_threshold,
        fusion_input_threshold=settings.fusion_input_threshold,
        fusion_mode=settings.fusion_mode,
        fusion_single_factor=settings.fusion_single_factor,
        fusion_agree_bonus=settings.fusion_agree_bonus,
        fusion_coord_weights=settings.fusion_coord_weights,
    )
    return build_detection_pipeline(base, settings, classifier)


def benchmark_latency(detector, images: list[Image.Image], warmup: int = 3) -> dict:
    for im in images[:warmup]:
        _ = detector.detect_pil(im)
    times_ms: list[float] = []
    for im in images:
        t0 = time.perf_counter()
        _ = detector.detect_pil(im)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "n": len(images),
        "mean_ms": round(float(arr.mean()), 1),
        "p50_ms": round(float(np.median(arr)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
    }


def make_side_by_side(left: Image.Image, right: Image.Image, left_label: str, right_label: str) -> Image.Image:
    h = max(left.height, right.height)
    pad = 12
    banner = 34
    canvas = Image.new("RGB", (left.width + right.width + pad * 3, h + banner + pad * 2), (24, 24, 28))
    canvas.paste(left, (pad, banner + pad))
    canvas.paste(right, (left.width + pad * 2, banner + pad))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 6, 10), left_label, fill=(255, 190, 120))
    draw.text((left.width + pad * 2 + 6, 10), right_label, fill=(130, 245, 165))
    return canvas


def eval_dir_coco(detector, img_dir: Path, lbl_dir: Path, conf_thr: float = 0.28) -> dict:
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    all_gt, all_pred = [], []
    t0 = time.perf_counter()
    for p in imgs:
        with Image.open(p) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
        all_gt.append(load_gt(lbl_dir / f"{p.stem}.txt", *rgb.size))
        all_pred.append(list(detector.detect_pil(rgb).detections))
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(imgs))
    m = evaluate_predictions(all_gt, all_pred, conf_thr=conf_thr)
    f1s = [v["f1"] for v in m["per_class"].values() if v["objects"] > 0]
    m["macro_f1"] = round(float(np.mean(f1s)) if f1s else 0.0, 4)
    m["avg_ms_per_image"] = round(avg_ms, 1)
    m["num_images"] = len(imgs)
    return m


def main() -> None:
    t0 = time.perf_counter()
    print("=== V16 FINAL ACCEPTANCE SUITE (Task 10) ===", flush=True)

    # 1. Protected thesis artifacts SHA-256 integrity audit
    print("1/4 Computing SHA-256 integrity proof for protected thesis checkpoints...", flush=True)
    protected_paths = [
        REPO / "artifacts/official_run/best_model.pt",
        REPO / "artifacts/detection_v4_expanded/E4_ssdlite320_10cls/weights/best.pt",
        REPO / "artifacts/detection_v4_expanded/E4_yolov8n_10cls/weights/best.pt",
        DEFAULT_SSDLITE_V15_PATH,
        DEFAULT_YOLO11S_V15_PATH,
    ]
    sha_records = {}
    for p in protected_paths:
        if p.is_file():
            st = p.stat()
            sha_records[str(p.relative_to(REPO)).replace("\\", "/")] = {
                "exists": True,
                "size_bytes": st.st_size,
                "mtime_epoch": int(st.st_mtime),
                "sha256": sha256_file(p),
            }
        else:
            sha_records[str(p.relative_to(REPO)).replace("\\", "/")] = {"exists": False}

    locked_dir = REPO / "data/detection_v8_working_task2_v2_rc/images/test"
    locked_lbl = REPO / "data/detection_v8_working_task2_v2_rc/labels/test"
    locked_imgs = sorted(p for p in locked_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    locked_manifest_hash = hashlib.sha256(
        "\n".join(f"{p.name}:{p.stat().st_size}" for p in locked_imgs).encode("utf-8")
    ).hexdigest()
    sha_records["data/detection_v8_working_task2_v2_rc/images/test"] = {
        "exists": locked_dir.is_dir(),
        "num_images": len(locked_imgs),
        "manifest_sha256": locked_manifest_hash,
    }

    # Build V16 production detectors via exact detection_settings.py / detection_logic.py wiring
    per_class_v16, _ = load_threshold_configuration(DEFAULT_V16_THRESHOLDS_PATH)
    clf_v16 = MobileNetClassifier(DEFAULT_CLASSIFIER_V16_PATH, device="auto", prefer_onnx=False)
    adapter_v16 = MobileNetBatchAdapter(clf_v16)

    s_ssd_v16 = parse_detection_settings(["--backend", "ssdlite"], {})
    s_y11_v16 = parse_detection_settings(["--backend", "yolo11s"], {})
    s_p2_v16 = parse_detection_settings(["--backend", "yolo11s-p2"], {})
    s_wbf_v16 = parse_detection_settings(["--backend", "wbf"], {})
    s_wbf_ts_v16 = replace(s_wbf_v16, enable_two_stage=True)
    s_wbf_sahi_v16 = replace(s_wbf_v16, enable_tiling=True)
    s_wbf_sahi_ts_v16 = replace(s_wbf_v16, enable_tiling=True, enable_two_stage=True)

    # Also build legacy V15 WBF for exact Before vs After comparison
    s_wbf_v15 = DetectionWebSettings(
        backend="wbf",
        model_path=DEFAULT_SSDLITE_V15_PATH,
        secondary_model_path=DEFAULT_YOLO11S_V14_PATH,
        tertiary_model_path=DEFAULT_YOLO11S_V15_PATH,
        confidence_threshold=0.28,
        fusion_mode="consensus",
        fusion_weights=(0.62, 0.95, 1.00),
        fusion_score_powers=(1.5, 1.0, 1.0),
        fusion_coord_weights=(0.12, 0.42, 0.46),
        fusion_single_factor=0.78,
        fusion_agree_bonus=0.20,
        fusion_input_threshold=0.06,
    )

    det_ssd_v16 = build_pipeline_from_settings(s_ssd_v16)
    det_y11_v16 = build_pipeline_from_settings(s_y11_v16)
    det_p2_v16 = build_pipeline_from_settings(s_p2_v16)
    det_wbf_v16 = build_pipeline_from_settings(s_wbf_v16)
    det_wbf_ts_v16 = build_pipeline_from_settings(s_wbf_ts_v16, classifier=adapter_v16)
    det_wbf_sahi_v16 = build_pipeline_from_settings(s_wbf_sahi_v16)
    det_wbf_sahi_ts_v16 = build_pipeline_from_settings(s_wbf_sahi_ts_v16, classifier=adapter_v16)
    det_wbf_v15 = build_pipeline_from_settings(s_wbf_v15)

    # 2. Warm RTX 2050 Latency Benchmark (30 real street images)
    print("2/4 Running RTX 2050 warm latency benchmark (30 real street images)...", flush=True)
    gold_test_imgs = sorted(
        p for p in (REPO / "data/benchmark_gold_v16/images/test").iterdir() if p.suffix.lower() in IMAGE_EXTS
    )
    bench_pils = []
    for p in gold_test_imgs[:30]:
        with Image.open(p) as opened:
            bench_pils.append(ImageOps.exif_transpose(opened).convert("RGB"))
    # Also 640x480 dense street images for Adaptive SAHI latency check
    sahi_pils = [im.resize((640, 480), Image.Resampling.BILINEAR) for im in bench_pils[:15]]

    latency = {
        "ssdlite512_v16_full": benchmark_latency(det_ssd_v16, bench_pils),
        "yolo11s_v16_s2_full": benchmark_latency(det_y11_v16, bench_pils),
        "yolo11s_p2_v16_full": benchmark_latency(det_p2_v16, bench_pils),
        "wbf_v16_full": benchmark_latency(det_wbf_v16, bench_pils),
        "wbf_v16_twostage_full": benchmark_latency(det_wbf_ts_v16, bench_pils),
        "wbf_v16_adaptive_sahi_640x480": benchmark_latency(det_wbf_sahi_v16, sahi_pils),
        "wbf_v16_adaptive_sahi_twostage_640x480": benchmark_latency(det_wbf_sahi_ts_v16, sahi_pils),
        "wbf_v15_legacy_full": benchmark_latency(det_wbf_v15, bench_pils[:15]),
    }
    for k, v in latency.items():
        print(f"  Latency [{k:38s}]: mean={v['mean_ms']}ms p50={v['p50_ms']}ms p95={v['p95_ms']}ms", flush=True)

    # 3. Real-World Vietnamese Street Field Comparison (D:\Hinh_Anh_Rac, 152 unseen photos) + Visual Before/After
    print("3/4 Running V15 vs V16 comparison on D:\\Hinh_Anh_Rac (152 unseen VN street photos)...", flush=True)
    vn_dir = Path("D:/Hinh_Anh_Rac")
    vn_summary = {}
    if vn_dir.is_dir():
        vn_imgs = sorted(p for p in vn_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for name, det in (
            ("wbf_v15_legacy", det_wbf_v15),
            ("wbf_v16_per_class", det_wbf_v16),
            ("wbf_v16_twostage", det_wbf_ts_v16),
        ):
            det_imgs = total_boxes = 0
            cls_counts: Counter[str] = Counter()
            t_vn = time.perf_counter()
            for p in vn_imgs:
                with Image.open(p) as opened:
                    rgb = ImageOps.exif_transpose(opened).convert("RGB")
                res = det.detect_pil(rgb)
                if res.detections:
                    det_imgs += 1
                    total_boxes += len(res.detections)
                    for d in res.detections:
                        cls_counts[d.class_id] += 1
            vn_summary[name] = {
                "num_images": len(vn_imgs),
                "detected_images": det_imgs,
                "detected_rate": round(det_imgs / max(1, len(vn_imgs)), 4),
                "total_boxes": total_boxes,
                "avg_boxes_per_image": round(total_boxes / max(1, len(vn_imgs)), 2),
                "trash_boxes": cls_counts.get("trash", 0),
                "classes_found": len(cls_counts),
                "per_class_boxes": dict(sorted(cls_counts.items())),
                "avg_ms": round((time.perf_counter() - t_vn) * 1000.0 / max(1, len(vn_imgs)), 1),
            }
            print(
                f"  VN 152 [{name:18s}]: {det_imgs}/{len(vn_imgs)} ({det_imgs/len(vn_imgs):.1%}), "
                f"boxes={total_boxes}, trash={cls_counts.get('trash', 0)}, {vn_summary[name]['avg_ms']}ms/img",
                flush=True,
            )

    # Save side-by-side Before (V15) vs After (V16) visual proof panels
    ba_dir = REPO / "reports/v16_recovery/final_before_after"
    ba_dir.mkdir(parents=True, exist_ok=True)
    user_shot = Path(
        r"C:\Users\ad\.gemini\antigravity\brain\2e0cdf8e-0ff3-4c01-95ad-3ee39144a066\.user_uploaded\media_1795932533618_8ee315ab.jpg"
    )
    before_after_items: list[tuple[str, Image.Image]] = []
    if user_shot.is_file():
        with Image.open(user_shot) as im:
            crop = ImageOps.exif_transpose(im).convert("RGB").crop((322, 205, 560, 444))
            before_after_items.append(("dan_anh_130836_712", crop))
    cal20_dir = REPO / "data/benchmark_gold_v16_draft/calibration_20/images"
    for tag in ("kho_19", "kho_20"):
        matches = sorted(p for p in cal20_dir.iterdir() if tag in p.name) if cal20_dir.is_dir() else []
        if matches:
            with Image.open(matches[0]) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.thumbnail((960, 960), Image.Resampling.LANCZOS)
                before_after_items.append((tag, rgb))
    if vn_dir.is_dir():
        vn_imgs = sorted(p for p in vn_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for idx in (0, 15, 42, 88):
            if idx < len(vn_imgs):
                with Image.open(vn_imgs[idx]) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    rgb.thumbnail((800, 800), Image.Resampling.LANCZOS)
                    before_after_items.append((f"vn_field_{idx:03d}", rgb))

    before_after_stats = {}
    for tag, rgb in before_after_items:
        r15 = det_wbf_v15.detect_pil(rgb)
        r16 = det_wbf_ts_v16.detect_pil(rgb)
        img15 = draw_detections(rgb, r15, style="highlight")
        img16 = draw_detections(rgb, r16, style="highlight")
        panel = make_side_by_side(
            img15,
            img16,
            f"BEFORE V15 ({len(r15.detections)} boxes, {r15.inference_ms or 0:.0f}ms)",
            f"AFTER V16 WBF+TwoStage ({len(r16.detections)} boxes, {r16.inference_ms or 0:.0f}ms)",
        )
        out_p = ba_dir / f"{tag}_before_after.jpg"
        panel.save(out_p, quality=92)
        before_after_stats[tag] = {
            "panel": str(out_p),
            "v15_boxes": len(r15.detections),
            "v15_classes": sorted({d.class_id for d in r15.detections}),
            "v16_boxes": len(r16.detections),
            "v16_classes": sorted({d.class_id for d in r16.detections}),
        }

    # 4. Legacy Locked Test 363 Historical Thesis Comparison Table (READ-ONLY)
    print("4/4 Evaluating V16 models on Legacy Locked Test 363 (historical thesis table)...", flush=True)
    # Use low input threshold (0.04) so 101-point COCO AP is full-curve, operating point @ 0.28
    det_ssd_363 = build_pipeline_from_settings(replace(s_ssd_v16, confidence_threshold=0.04, per_class_thresholds=()))
    det_y11_363 = build_pipeline_from_settings(replace(s_y11_v16, confidence_threshold=0.04, per_class_thresholds=()))
    det_wbf_363 = build_pipeline_from_settings(replace(s_wbf_v16, confidence_threshold=0.04, per_class_thresholds=()))
    det_wbf_ts_363 = build_pipeline_from_settings(
        replace(s_wbf_ts_v16, confidence_threshold=0.04, per_class_thresholds=()), classifier=adapter_v16
    )

    locked_363 = {
        "ssdlite512_v16": eval_dir_coco(det_ssd_363, locked_dir, locked_lbl, conf_thr=0.28),
        "yolo11s_v16_s2": eval_dir_coco(det_y11_363, locked_dir, locked_lbl, conf_thr=0.28),
        "wbf_v16": eval_dir_coco(det_wbf_363, locked_dir, locked_lbl, conf_thr=0.28),
        "wbf_v16_twostage": eval_dir_coco(det_wbf_ts_363, locked_dir, locked_lbl, conf_thr=0.28),
    }
    for k, m in locked_363.items():
        print(
            f"  Locked Test 363 [{k:18s}]: mAP@0.5={m['map50']:.4f} mAP@50:95={m['map50_95']:.4f} "
            f"F1={m['macro_f1']:.4f} zr={m['zero_recall_classes']} ({m['avg_ms_per_image']}ms/img)",
            flush=True,
        )

    out_path = REPO / "reports/v16_recovery/final_acceptance_metrics.json"
    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "protected_sha256": sha_records,
        "latency_rtx2050": latency,
        "vn_real_field_152": vn_summary,
        "before_after_panels": before_after_stats,
        "legacy_locked_test_363": locked_363,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved full acceptance metrics to {out_path} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
