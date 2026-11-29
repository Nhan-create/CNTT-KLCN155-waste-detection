"""Train YOLOv8n & YOLO11s V14 on Mac M1 Pro (MPS) with sharp-box augmentation, boosted classification gain, and strict metadata stamping."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from PIL import Image
import torch

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.yolo import WasteDetector

DATA_YAML = REPO / "data" / "v14_mac" / "detection" / "dataset.yaml"
HN_BENCH_DIR = REPO / "data" / "v14_mac" / "hard_negatives_eval"
RAW_YOLO11S = REPO / "data" / "_raw_sources" / "yolo11s.pt"
E4_YOLOV8N = REPO / "artifacts" / "detection_v4_expanded" / "E4_yolov8n_10cls" / "weights" / "best.pt"
OUT_PROJECT = REPO / "artifacts" / "v14_mac"
COMPAT_V11 = REPO / "artifacts" / "v11_upgrade"


def stamp_checkpoint_metadata(ckpt_path: Path, backend: str, run_name: str, dataset_version: str = "v14_mac") -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = {
        "schema_version": 2,
        "run_name": run_name,
        "backend": backend,
        "dataset_version": dataset_version,
        "trained": True,
        "class_names": list(DETECTION_CLASS_NAMES),
    }
    ckpt["phase2_metadata"] = meta
    if "model" in ckpt and ckpt["model"] is not None:
        ckpt["model"].phase2_metadata = meta
    torch.save(ckpt, ckpt_path)


def prepare_clean_warmstart(src_ckpt: Path, dst_ckpt: Path) -> Path:
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    model_obj = ckpt.get("ema") or ckpt.get("model")
    clean = {
        "epoch": -1,
        "best_fitness": None,
        "model": model_obj,
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": {},
    }
    torch.save(clean, dst_ckpt)
    return dst_ckpt


def extract_metrics(val_res) -> dict:
    box = val_res.box
    per_class = {}
    for pos, cls_idx in enumerate(getattr(box, "ap_class_index", [])):
        name = DETECTION_CLASS_NAMES[int(cls_idx)]
        p, r = float(box.p[pos]), float(box.r[pos])
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[name] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "ap50": round(float(box.ap50[pos]), 4),
            "map50_95": round(float(box.ap[pos]), 4),
        }
    mp, mr = float(box.mp), float(box.mr)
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


def resolve_yolo_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=("yolov8n", "yolo11s"), required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=0.0)
    parser.add_argument("--data-yaml", type=Path, default=DATA_YAML)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default="")
    args = parser.parse_args()

    from ultralytics import YOLO

    t0 = time.perf_counter()
    dev = resolve_yolo_device()
    run_name = args.run_name or f"{args.arch}_v14"
    lr0 = args.lr0 if args.lr0 > 0 else (0.00065 if args.arch == "yolov8n" else 0.00080)

    if args.warm_start is not None:
        base_weights = prepare_clean_warmstart(
            args.warm_start, OUT_PROJECT / "_clean_inits" / f"{run_name}_init.pt"
        )
    elif args.arch == "yolov8n":
        base_weights = prepare_clean_warmstart(
            E4_YOLOV8N, OUT_PROJECT / "_clean_inits" / f"{run_name}_e4_init.pt"
        )
    else:
        base_weights = RAW_YOLO11S

    run_dir = OUT_PROJECT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[YOLO V14] Training {run_name} ({args.arch}) on device={dev} | imgsz={args.imgsz} bs={args.batch} epochs={args.epochs}", flush=True)

    model = YOLO(str(base_weights))
    model.train(
        data=str(args.data_yaml),
        epochs=args.epochs,
        patience=max(8, args.epochs // 2),
        imgsz=args.imgsz,
        batch=args.batch,
        device=dev,
        workers=4,
        optimizer="AdamW",
        lr0=lr0,
        lrf=0.03,
        weight_decay=0.0005,
        warmup_epochs=2.0,
        warmup_bias_lr=0.0,
        cos_lr=True,
        amp= (dev == "0"),
        box=8.0,
        cls=0.80,
        dfl=1.6,
        mosaic=1.0,
        close_mosaic=max(5, args.epochs // 4),
        mixup=0.04,
        copy_paste=0.05,
        degrees=0.0,
        perspective=0.0,
        translate=0.10,
        scale=0.50,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.55,
        hsv_v=0.45,
        erasing=0.10,
        deterministic=False,
        seed=42,
        project=str(OUT_PROJECT),
        name=run_name,
        save_dir=str(run_dir),
        exist_ok=True,
        plots=False,
        save=True,
        val=True,
    )

    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    stamp_checkpoint_metadata(best_pt, backend=args.arch, run_name=run_name)
    if last_pt.is_file():
        stamp_checkpoint_metadata(last_pt, backend=args.arch, run_name=run_name)

    # Copy into compatibility paths expected by detection_settings.py
    if args.arch == "yolov8n":
        compat_paths = [COMPAT_V11 / "yolov8n_v11_sharp" / "weights" / "best.pt"]
    else:
        compat_paths = [
            COMPAT_V11 / "yolo11s_v13" / "weights" / "best.pt",
            COMPAT_V11 / "yolo11s_v12" / "weights" / "best.pt",
        ]
    for cp in compat_paths:
        cp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, cp)

    det = WasteDetector(best_pt, device="auto", confidence_threshold=0.30, iou_threshold=0.55, expected_backend=args.arch)
    _ = det.detect_pil(Image.new("RGB", (64, 64)))

    eval_m = YOLO(str(best_pt))
    val_res = eval_m.val(
        data=str(args.data_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=dev,
        project=str(run_dir),
        name="eval_val",
        save_dir=str(run_dir / "eval_val"),
        exist_ok=True,
        verbose=False,
    )
    test_res = eval_m.val(
        data=str(args.data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=dev,
        project=str(run_dir),
        name="eval_test",
        save_dir=str(run_dir / "eval_test"),
        exist_ok=True,
        verbose=False,
    )

    hn_imgs = sorted(HN_BENCH_DIR.glob("*.jpg"))
    fp_boxes = 0
    for hp in hn_imgs:
        with Image.open(hp) as im:
            fp_boxes += len(det.detect_pil(im).detections)

    summary = {
        "run_name": run_name,
        "backend": args.arch,
        "checkpoint": str(best_pt),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "val": extract_metrics(val_res),
        "test": extract_metrics(test_res),
        "hard_neg_fp_per_img_at_030": round(fp_boxes / max(1, len(hn_imgs)), 4),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== {run_name.upper()} SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
