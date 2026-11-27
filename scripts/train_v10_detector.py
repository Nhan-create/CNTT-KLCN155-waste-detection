"""Train V10 waste detector on balanced real-world dataset, stamp metadata, and evaluate."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.detection.schema import DETECTION_CLASS_NAMES

V10_YAML = REPO / "data" / "detection_v10_balanced" / "dataset.yaml"
V9_YAML = REPO / "data" / "detection_v9_quality_improved" / "dataset.yaml"
LOCKED_TEST_YAML = REPO / "data" / "detection_v8_working_task2_v2_rc" / "dataset.yaml"
HARD_NEG_DIR = REPO / "data" / "benchmarks" / "independent_v4g"
OUT_PROJECT = REPO / "artifacts" / "v10_upgrade"


def stamp_checkpoint_metadata(ckpt_path: Path, backend: str, run_name: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = {
        "schema_version": 2,
        "run_name": run_name,
        "backend": backend,
        "dataset_version": "detection_v10_balanced",
        "trained": True,
        "class_names": list(DETECTION_CLASS_NAMES),
    }
    ckpt["phase2_metadata"] = meta
    if "model" in ckpt and ckpt["model"] is not None:
        ckpt["model"].phase2_metadata = meta
    torch.save(ckpt, ckpt_path)


def extract_ultralytics_metrics(val_res) -> dict:
    box = val_res.box
    per_class = {}
    ap_indices = list(getattr(box, "ap_class_index", []))
    for pos, cls_idx in enumerate(ap_indices):
        name = DETECTION_CLASS_NAMES[int(cls_idx)]
        p = float(box.p[pos])
        r = float(box.r[pos])
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[name] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "ap50": round(float(box.ap50[pos]), 4),
            "map50_95": round(float(box.ap[pos]), 4),
        }
    mp = float(box.mp)
    mr = float(box.mr)
    macro_f1 = (2 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
    zero_recall = [name for name, m in per_class.items() if m["recall"] <= 0.0]
    return {
        "precision": round(mp, 4),
        "recall": round(mr, 4),
        "macro_f1": round(macro_f1, 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "zero_recall_classes": zero_recall,
        "per_class": per_class,
    }


def prepare_clean_warmstart(src_ckpt: Path, dst_ckpt: Path) -> Path:
    """Create a clean weight-only copy without stale optimizer/train_args."""
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    clean = {
        "epoch": -1,
        "best_fitness": None,
        "model": ckpt.get("ema") or ckpt.get("model"),
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": {},
    }
    torch.save(clean, dst_ckpt)
    return dst_ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=("yolov8n", "yolov8s"), default="yolov8n")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=0.00075)
    args = parser.parse_args()

    from PIL import Image
    from ultralytics import YOLO
    from src.detection.yolo import WasteDetector

    t0 = time.perf_counter()
    backend = args.arch
    run_name = f"{backend}_v10"
    print(
        f"Training {run_name} (epochs={args.epochs}, batch={args.batch}, lr0={args.lr0}) | "
        f"CUDA={torch.cuda.is_available()} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})",
        flush=True,
    )

    if backend == "yolov8n":
        warm_src = (
            REPO / "artifacts" / "autonomous_v9" / "task5b" / "stage3_best_extended"
            / "S3_yolov8n_v9_extended_85ep" / "weights" / "best.pt"
        )
        fallback = REPO / "artifacts" / "detection_v4_expanded" / "E4_yolov8n_10cls" / "weights" / "best.pt"
    else:
        warm_src = (
            REPO / "artifacts" / "autonomous_v9" / "task5b" / "stage2"
            / "S2_yolov8s_v9" / "weights" / "best.pt"
        )
        fallback = REPO / "yolov8s.pt"

    if warm_src.is_file():
        base_weights = prepare_clean_warmstart(
            warm_src, OUT_PROJECT / "_clean_inits" / f"{backend}_warm_clean.pt"
        )
        print(f"Using clean warm-start from {warm_src} -> {base_weights}", flush=True)
    elif fallback.is_file():
        base_weights = fallback
    else:
        raise FileNotFoundError(f"Missing warm-start and fallback weights for {backend}")

    run_dir = OUT_PROJECT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(base_weights))
    model.train(
        data=str(V10_YAML),
        epochs=args.epochs,
        patience=8,
        imgsz=640,
        batch=args.batch,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=4,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.03,
        weight_decay=0.0005,
        warmup_epochs=2.0,
        cos_lr=True,
        amp=True,
        mosaic=1.0,
        close_mosaic=max(4, args.epochs // 4),
        mixup=0.08,
        copy_paste=0.12,
        degrees=0.0,
        translate=0.10,
        scale=0.55,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        erasing=0.15,
        seed=42,
        project=str(OUT_PROJECT),
        name=run_name,
        save_dir=str(run_dir),
        exist_ok=True,
        plots=True,
        save=True,
        val=True,
    )

    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Training finished without producing {best_pt}")

    stamp_checkpoint_metadata(best_pt, backend=backend, run_name=run_name)
    if last_pt.is_file():
        stamp_checkpoint_metadata(last_pt, backend=backend, run_name=run_name)

    detector = WasteDetector(
        best_pt, device="auto", confidence_threshold=0.28, iou_threshold=0.55, expected_backend=backend
    )
    _ = detector.detect_pil(Image.new("RGB", (64, 64)))
    print(f"Strict WasteDetector load OK -> backend={detector.loaded_backend}", flush=True)

    eval_model = YOLO(str(best_pt))
    val_res = eval_model.val(
        data=str(V9_YAML), split="val", imgsz=640, batch=8,
        device=0 if torch.cuda.is_available() else "cpu", verbose=False,
    )
    test_res = eval_model.val(
        data=str(LOCKED_TEST_YAML), split="test", imgsz=640, batch=8,
        device=0 if torch.cuda.is_available() else "cpu", verbose=False,
    )

    hn_imgs = sorted(
        p for p in HARD_NEG_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and "hardneg" in p.name.lower()
    )
    fp_imgs = 0
    fp_boxes = 0
    for img_p in hn_imgs:
        with Image.open(img_p) as im:
            res = detector.detect_pil(im)
        if res.detections:
            fp_imgs += 1
            fp_boxes += len(res.detections)

    summary = {
        "run_name": run_name,
        "backend": backend,
        "checkpoint": str(best_pt),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "validation_259": extract_ultralytics_metrics(val_res),
        "locked_test_363": extract_ultralytics_metrics(test_res),
        "hard_negatives_independent": {
            "num_images": len(hn_imgs),
            "images_with_fp": fp_imgs,
            "total_fp_boxes": fp_boxes,
            "fp_images_rate": round(fp_imgs / max(1, len(hn_imgs)), 4),
            "fp_boxes_per_image": round(fp_boxes / max(1, len(hn_imgs)), 4),
        },
    }
    out_json = run_dir / "v10_eval_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== V10 EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
