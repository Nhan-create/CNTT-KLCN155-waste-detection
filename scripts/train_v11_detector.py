"""Train V11 YOLO detectors (YOLOv8n / YOLOv8s) on V11 balanced dataset with top-down & glare augmentation, stamp metadata, and evaluate."""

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

V11_YAML = REPO / "data" / "detection_v11_balanced" / "dataset.yaml"
V11_SHARP_YAML = REPO / "data" / "detection_v11_balanced" / "dataset_sharp.yaml"
V9_YAML = REPO / "data" / "detection_v9_quality_improved" / "dataset.yaml"
LOCKED_TEST_YAML = REPO / "data" / "detection_v8_working_task2_v2_rc" / "dataset.yaml"
HARD_NEG_DIR = REPO / "data" / "benchmarks" / "independent_v4g"
OUT_PROJECT = REPO / "artifacts" / "v11_upgrade"


def stamp_checkpoint_metadata(ckpt_path: Path, backend: str, run_name: str, dataset_version: str = "detection_v11_balanced") -> None:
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


def prepare_clean_warmstart(src_ckpt: Path, dst_ckpt: Path, *, reset_cls_bias_uniform: bool = False) -> Path:
    """Create a clean weight-only copy without stale optimizer/train_args."""
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    model_obj = ckpt.get("ema") or ckpt.get("model")
    if reset_cls_bias_uniform and model_obj is not None:
        det_head = model_obj.model[-1]
        with torch.no_grad():
            for cv3 in det_head.cv3:
                bias = cv3[-1].bias
                med = float(bias.detach().float().median().item())
                bias.fill_(med)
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


def resolve_safe_batch(arch: str, requested_batch: int) -> int:
    if requested_batch > 0:
        return requested_batch
    if not torch.cuda.is_available():
        return 4
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_mib = free_bytes / (1024 * 1024)
    print(f"Detected GPU free VRAM: {free_mib:.0f} MiB / {total_bytes / (1024*1024):.0f} MiB", flush=True)
    if arch == "yolo11m":
        return 4 if free_mib >= 2200 else 2
    if arch in ("yolov8s", "yolo11s"):
        return 8 if free_mib >= 2450 else 4
    return 16 if free_mib >= 3000 else (8 if free_mib >= 1500 else 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=("yolov8n", "yolov8s", "yolo11n", "yolo11s", "yolo11m"), required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=0, help="0 = auto-select based on free VRAM")
    parser.add_argument("--lr0", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=("AdamW", "SGD"), default="AdamW")
    parser.add_argument("--data-yaml", type=Path, default=None, help="Optional explicit dataset yaml")
    parser.add_argument("--sharp", action="store_true", help="Use sharp-box upright V11 dataset with degrees=0, flipud=0")
    parser.add_argument("--tight-box", action="store_true", help="High-res 800px box-tightening fine-tune (box=10.5, dfl=2.2, mixup=0)")
    parser.add_argument("--imgsz", type=int, default=0, help="Override image size (default 640, or 800 for --tight-box)")
    parser.add_argument("--box-gain", type=float, default=0.0)
    parser.add_argument("--cls-gain", type=float, default=0.0)
    parser.add_argument("--dfl-gain", type=float, default=0.0)
    parser.add_argument("--close-mosaic", type=int, default=0)
    parser.add_argument("--mosaic", type=float, default=-1.0)
    parser.add_argument("--copy-paste", type=float, default=-1.0)
    parser.add_argument("--scale", type=float, default=-1.0)
    parser.add_argument("--nbs", type=int, default=64)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--warm-start", type=Path, default=None, help="Optional explicit warm-start checkpoint")
    parser.add_argument("--reset-cls-bias", action="store_true", help="Reset Detect head class biases uniformly before fine-tuning")
    parser.add_argument("--run-name", type=str, default="")
    args = parser.parse_args()

    from PIL import Image
    from ultralytics import YOLO
    from src.detection.yolo import WasteDetector

    t0 = time.perf_counter()
    backend = args.arch
    run_name = args.run_name or f"{backend}_v11"
    data_yaml = args.data_yaml or (V11_SHARP_YAML if args.sharp else V11_YAML)
    imgsz = args.imgsz if args.imgsz > 0 else (800 if args.tight_box else 640)
    batch = resolve_safe_batch(backend, args.batch)
    if args.lr0 > 0:
        lr0 = args.lr0
    elif args.optimizer == "SGD":
        lr0 = 0.01
    else:
        lr0 = 0.00055 if backend in ("yolov8n", "yolo11n") else 0.00075

    print(
        f"Training {run_name} (arch={backend}, opt={args.optimizer}, sharp={args.sharp}, tight_box={args.tight_box}, "
        f"imgsz={imgsz}, epochs={args.epochs}, batch={batch}, lr0={lr0}) | "
        f"CUDA={torch.cuda.is_available()} "
        f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})",
        flush=True,
    )

    if args.warm_start is not None:
        warm_src = args.warm_start
        fallback = warm_src
    elif backend == "yolov8n":
        warm_src = REPO / "artifacts" / "v10_upgrade" / "yolov8n_v10" / "weights" / "best.pt"
        fallback = (
            REPO / "artifacts" / "autonomous_v9" / "task5b" / "stage3_best_extended"
            / "S3_yolov8n_v9_extended_85ep" / "weights" / "best.pt"
        )
    elif backend == "yolov8s":
        warm_src = (
            REPO / "artifacts" / "autonomous_v9" / "task5b" / "stage2"
            / "S2_yolov8s_v9" / "weights" / "best.pt"
        )
        fallback = REPO / "yolov8s.pt"
    else:
        warm_src = REPO / f"{backend}.pt"
        fallback = warm_src

    if warm_src.is_file():
        if warm_src.name in ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolov8n.pt", "yolov8s.pt"):
            base_weights = warm_src
            print(f"Using official COCO pretrained weights: {base_weights}", flush=True)
        else:
            base_weights = prepare_clean_warmstart(
                warm_src,
                OUT_PROJECT / "_clean_inits" / f"{run_name}_warm_clean.pt",
                reset_cls_bias_uniform=args.reset_cls_bias,
            )
            print(
                f"Using clean warm-start from {warm_src} (reset_cls_bias={args.reset_cls_bias}) -> {base_weights}",
                flush=True,
            )
    elif fallback.is_file():
        base_weights = prepare_clean_warmstart(
            fallback, OUT_PROJECT / "_clean_inits" / f"{backend}_v11_fallback_clean.pt"
        )
        print(f"Using fallback warm-start from {fallback}", flush=True)
    else:
        raise FileNotFoundError(f"Missing warm-start and fallback weights for {backend}")

    run_dir = OUT_PROJECT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    box_gain = args.box_gain if args.box_gain > 0 else (10.5 if args.tight_box else 7.5)
    cls_gain = args.cls_gain if args.cls_gain > 0 else 0.5
    dfl_gain = args.dfl_gain if args.dfl_gain > 0 else (2.2 if args.tight_box else 1.5)
    close_mosaic = (
        args.close_mosaic
        if args.close_mosaic > 0
        else (
            max(8, args.epochs // 4)
            if args.epochs >= 30
            else (max(7, args.epochs // 2) if args.tight_box else max(5, args.epochs // 4))
        )
    )
    copy_paste = args.copy_paste if args.copy_paste >= 0.0 else (0.0 if args.tight_box else 0.06)
    mosaic = args.mosaic if args.mosaic >= 0.0 else (0.6 if args.tight_box else 1.0)
    patience = args.patience if args.patience > 0 else (15 if args.epochs >= 35 else 10)
    model = YOLO(str(base_weights))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=patience,
        imgsz=imgsz,
        batch=batch,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=args.workers,
        optimizer=args.optimizer,
        lr0=lr0,
        lrf=0.01 if args.optimizer == "SGD" else 0.03,
        weight_decay=0.0005,
        warmup_epochs=3.0 if args.optimizer == "SGD" else (1.5 if args.tight_box else 2.0),
        warmup_bias_lr=0.0 if args.optimizer == "AdamW" else 0.05,
        cos_lr=True,
        amp=True,
        box=box_gain,
        cls=cls_gain,
        dfl=dfl_gain,
        mosaic=mosaic,
        close_mosaic=close_mosaic,
        mixup=0.0 if args.tight_box else 0.05,
        copy_paste=copy_paste,
        degrees=0.0 if (args.sharp or args.tight_box) else 15.0,
        perspective=0.0 if (args.sharp or args.tight_box) else 0.0005,
        translate=0.08 if args.tight_box else 0.10,
        scale=args.scale if args.scale >= 0.0 else (0.35 if args.tight_box else 0.55),
        nbs=args.nbs,
        fliplr=0.5,
        flipud=0.0 if (args.sharp or args.tight_box) else 0.15,
        hsv_h=0.015,
        hsv_s=0.55 if args.tight_box else 0.6,
        hsv_v=0.45 if (args.sharp or args.tight_box) else 0.5,
        erasing=0.08 if args.tight_box else 0.15,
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

    ds_ver = data_yaml.parent.name
    stamp_checkpoint_metadata(best_pt, backend=backend, run_name=run_name, dataset_version=ds_ver)
    if last_pt.is_file():
        stamp_checkpoint_metadata(last_pt, backend=backend, run_name=run_name, dataset_version=ds_ver)

    detector = WasteDetector(
        best_pt, device="auto", confidence_threshold=0.28, iou_threshold=0.55, expected_backend=backend
    )
    _ = detector.detect_pil(Image.new("RGB", (64, 64)))
    print(f"Strict WasteDetector load OK -> backend={detector.loaded_backend}", flush=True)

    # Explicit save_dir on val() too so Ultralytics never writes into default.yaml save_dir
    eval_model = YOLO(str(best_pt))
    val_dir = run_dir / "eval_val_259"
    test_dir = run_dir / "eval_locked_test_363"
    val_res = eval_model.val(
        data=str(V9_YAML),
        split="val",
        imgsz=imgsz,
        batch=batch,
        workers=args.workers,
        device=0 if torch.cuda.is_available() else "cpu",
        project=str(run_dir),
        name="eval_val_259",
        save_dir=str(val_dir),
        exist_ok=True,
        verbose=False,
    )
    test_res = eval_model.val(
        data=str(LOCKED_TEST_YAML),
        split="test",
        imgsz=imgsz,
        batch=batch,
        workers=args.workers,
        device=0 if torch.cuda.is_available() else "cpu",
        project=str(run_dir),
        name="eval_locked_test_363",
        save_dir=str(test_dir),
        exist_ok=True,
        verbose=False,
    )

    # Evaluate 40 independent Hard Negatives at both 0.28 and 0.35
    hn_imgs = sorted(
        p for p in HARD_NEG_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and "hardneg" in p.name.lower()
    )
    hn_stats = {}
    for thr in (0.28, 0.35):
        det_t = WasteDetector(
            best_pt, device="auto", confidence_threshold=thr, iou_threshold=0.55, expected_backend=backend
        )
        fp_imgs = 0
        fp_boxes = 0
        for img_p in hn_imgs:
            with Image.open(img_p) as im:
                res = det_t.detect_pil(im)
            if res.detections:
                fp_imgs += 1
                fp_boxes += len(res.detections)
        hn_stats[f"conf_{thr:.2f}"] = {
            "num_images": len(hn_imgs),
            "images_with_fp": fp_imgs,
            "total_fp_boxes": fp_boxes,
            "fp_images_rate": round(fp_imgs / max(1, len(hn_imgs)), 4),
            "fp_boxes_per_image": round(fp_boxes / max(1, len(hn_imgs)), 4),
        }

    summary = {
        "run_name": run_name,
        "backend": backend,
        "checkpoint": str(best_pt),
        "epochs": args.epochs,
        "batch": batch,
        "lr0": lr0,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "validation_259": extract_ultralytics_metrics(val_res),
        "locked_test_363": extract_ultralytics_metrics(test_res),
        "hard_negatives_independent": hn_stats,
    }
    out_json = run_dir / "v11_eval_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== {run_name.upper()} EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
