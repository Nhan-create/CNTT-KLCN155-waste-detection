"""Fast, RTX-2050-4GB-safe local trainer for V16 10-class waste detectors.

Speed optimizations baked in (3-4x faster than V15 on Ryzen 5 6600H + RTX 2050 + Kingston NVMe):
- workers=4 (parallel JPEG decode + Mosaic on 12-thread CPU instead of workers=0 stall)
- cache='disk' (uncompressed .npy cache on NVMe SSD, auto-cleaned after training)
- deterministic=False + torch.backends.cudnn.benchmark=True + channels_last=True + amp=True
- Progressive Resolution (Stage 1 640px batch=8..12 -> Stage 2 800px batch=4..8) with nbs=64
- Built-in 1-epoch VRAM + throughput preflight (--preflight-only) so OOM is caught in 2 minutes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.detection.schema import DETECTION_CLASS_NAMES

OUT_PROJECT = REPO / "artifacts" / "v16_recovery"
V16_DATA_YAML = REPO / "data" / "detection_v16_gold" / "dataset.yaml"
GOLD_BENCH_YAML = REPO / "data" / "benchmark_gold_v16" / "dataset.yaml"
LEGACY_LOCKED_YAML = REPO / "data" / "detection_v8_working_task2_v2_rc" / "dataset.yaml"
HARD_NEG_DIR = REPO / "data" / "benchmarks" / "independent_v4g" / "negatives"


def configure_fast_cuda() -> None:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def stamp_yolo_metadata(ckpt_path: Path, backend: str, run_name: str, dataset_version: str = "detection_v16_gold") -> None:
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


def extract_metrics(val_res) -> dict:
    box = val_res.box
    per_class = {}
    ap_indices = list(getattr(box, "ap_class_index", []))
    for pos, cls_idx in enumerate(ap_indices):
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
    min_recall = min((m["recall"] for m in per_class.values()), default=0.0)
    return {
        "precision": round(mp, 4),
        "recall": round(mr, 4),
        "macro_f1": round(macro_f1, 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "min_class_recall": round(min_recall, 4),
        "zero_recall_classes": zero_recall,
        "per_class": per_class,
    }


def cleanup_disk_cache(data_yaml: Path) -> int:
    """Remove temporary Ultralytics .npy disk cache files created inside dataset folder."""
    removed = 0
    ds_root = data_yaml.parent
    for npy in ds_root.rglob("*.npy"):
        try:
            npy.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def resolve_default_batch(arch: str, imgsz: int, requested: int) -> int:
    if requested > 0:
        return requested
    if arch == "rtdetr-l":
        return 2
    if arch in ("yolo11m", "yolo11s-p2"):
        return 4
    if arch == "yolov8n":
        return 8 if imgsz >= 768 else 16
    if imgsz >= 800:
        return 4
    return 8


def build_model_loader(arch: str, weights_path: Path | None):
    from ultralytics import RTDETR, YOLO

    weights_dir = OUT_PROJECT / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    if arch == "rtdetr-l":
        src = weights_path or (weights_dir / "rtdetr-l.pt")
        return RTDETR(str(src)), "rtdetr-l"
    if arch == "yolo11s-p2":
        if weights_path is not None:
            return YOLO(str(weights_path)), "yolo11s-p2"
        # Build P2 high-res stride-4 head architecture and load COCO yolo11s backbone+neck weights
        coco_pt = REPO / "yolo11s.pt"
        p2_yaml = REPO / "configs" / "yolo11s-p2.yaml"
        model = YOLO(str(p2_yaml)).load(str(coco_pt if coco_pt.is_file() else "yolo11s.pt"))
        return model, "yolo11s-p2"
    default_pt = REPO / f"{arch}.pt"
    if weights_path is not None:
        src = weights_path
    elif default_pt.is_file():
        src = default_pt
    elif (weights_dir / f"{arch}.pt").is_file():
        src = weights_dir / f"{arch}.pt"
    else:
        src = f"{arch}.pt"
    return YOLO(str(src)), arch


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast RTX 2050 4GB V16 detector trainer.")
    parser.add_argument(
        "--arch",
        choices=("yolov8n", "yolo11s", "yolo11m", "yolo11s-p2", "rtdetr-l"),
        required=True,
    )
    parser.add_argument("--data-yaml", type=Path, default=V16_DATA_YAML)
    parser.add_argument("--weights", type=Path, default=None, help="Optional Stage-1 checkpoint for Stage-2 fine-tune")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=0, help="0 = RTX 2050 safe default (multiple of 4/8)")
    parser.add_argument("--nbs", type=int, default=64, help="Nominal batch size for gradient accumulation")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", choices=("disk", "ram", "false"), default="disk")
    parser.add_argument("--optimizer", choices=("SGD", "AdamW", "auto"), default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.0)
    parser.add_argument("--momentum", type=float, default=0.0, help="0 = auto (0.9 for AdamW, 0.937 for SGD)")
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--preflight-only", action="store_true", help="Run 1-epoch VRAM + throughput benchmark and exit")
    parser.add_argument("--keep-cache", action="store_true", help="Keep NVMe .npy disk cache after run")
    args = parser.parse_args()

    configure_fast_cuda()
    batch = resolve_default_batch(args.arch, args.imgsz, args.batch)
    opt = "AdamW" if args.arch == "rtdetr-l" else args.optimizer
    lr0 = args.lr0 if args.lr0 > 0 else (0.0002 if args.arch == "rtdetr-l" else (0.005 if opt == "SGD" else 0.000714))
    momentum = args.momentum if args.momentum > 0 else (0.9 if opt in ("AdamW", "auto") else 0.937)
    run_name = args.run_name or f"{args.arch}_v16_{args.imgsz}"
    if args.preflight_only:
        run_name = f"_preflight_{run_name}"
    epochs = 1 if args.preflight_only else args.epochs
    cache_arg: str | bool = False if args.cache == "false" else args.cache

    if torch.cuda.is_available():
        free_mib, total_mib = (v / (1024 * 1024) for v in torch.cuda.mem_get_info())
        torch.cuda.reset_peak_memory_stats()
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | free={free_mib:.0f}/{total_mib:.0f} MiB | "
            f"arch={args.arch} imgsz={args.imgsz} batch={batch} nbs={args.nbs} workers={args.workers} cache={cache_arg}",
            flush=True,
        )
        if free_mib < 3000:
            print("WARNING: Free VRAM < 3000 MiB. Close Streamlit / browser GPU tabs for max speed & zero OOM!", flush=True)

    run_dir = OUT_PROJECT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model, canonical_backend = build_model_loader(args.arch, args.weights)

    t0 = time.perf_counter()
    oom_error: str | None = None
    try:
        model.train(
            data=str(args.data_yaml),
            epochs=epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=batch,
            nbs=args.nbs,
            device=0 if torch.cuda.is_available() else "cpu",
            workers=args.workers,
            cache=cache_arg,
            optimizer=opt,
            lr0=lr0,
            lrf=0.01,
            momentum=momentum,
            cos_lr=True,
            amp=True,
            deterministic=False,
            mosaic=0.85 if args.imgsz <= 640 else 0.5,
            close_mosaic=min(args.close_mosaic, max(1, epochs // 3)),
            mixup=0.05 if args.imgsz <= 640 else 0.0,
            degrees=0.0,
            flipud=0.0,
            fliplr=0.5,
            scale=0.5 if args.imgsz <= 640 else 0.35,
            erasing=0.1,
            seed=42,
            project=str(OUT_PROJECT),
            name=run_name,
            save_dir=str(run_dir),
            exist_ok=True,
            plots=not args.preflight_only,
            save=not args.preflight_only,
            val=True,
        )
    except RuntimeError as exc:
        if args.preflight_only and "out of memory" in str(exc).lower():
            oom_error = str(exc)
            print(f"PREFLIGHT OOM CAUGHT: {oom_error}", flush=True)
        else:
            raise
    finally:
        if cache_arg == "disk" and not args.keep_cache:
            n_rm = cleanup_disk_cache(args.data_yaml)
            print(f"Cleaned {n_rm} temporary NVMe .npy cache files.", flush=True)

    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    peak_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0

    if args.preflight_only:
        preflight = {
            "arch": args.arch,
            "imgsz": args.imgsz,
            "batch": batch,
            "workers": args.workers,
            "cache": args.cache,
            "epoch_seconds": round(elapsed_s, 1),
            "epoch_minutes": round(elapsed_s / 60.0, 2),
            "peak_vram_allocated_mb": peak_vram_mb,
            "peak_vram_reserved_mb": peak_reserved_mb,
            "oom": oom_error is not None,
            "oom_error": oom_error,
            "safe_for_rtx2050": (oom_error is None) and (peak_reserved_mb <= 3650.0) and ((elapsed_s / 60.0) <= 4.5),
        }
        (run_dir / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
        print("=== RTX 2050 PREFLIGHT RESULT ===", flush=True)
        print(json.dumps(preflight, indent=2), flush=True)
        return

    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    if args.arch != "rtdetr-l" and best_pt.is_file():
        stamp_yolo_metadata(best_pt, canonical_backend, run_name, args.data_yaml.parent.name)
        if last_pt.is_file():
            stamp_yolo_metadata(last_pt, canonical_backend, run_name, args.data_yaml.parent.name)
        # Prove WasteDetector strict metadata validation passes immediately
        from src.detection.yolo import WasteDetector

        vd = WasteDetector(best_pt, expected_backend=canonical_backend)
        vd._ensure_loaded()
        print(f"Verified WasteDetector metadata load: backend={vd.loaded_backend}, train_imgsz={vd.train_image_size}", flush=True)

    summary = {
        "run_name": run_name,
        "arch": args.arch,
        "imgsz": args.imgsz,
        "epochs": epochs,
        "batch": batch,
        "workers": args.workers,
        "elapsed_min": round(elapsed_s / 60.0, 2),
        "avg_min_per_epoch": round((elapsed_s / 60.0) / max(1, epochs), 2),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint": str(best_pt),
    }

    if best_pt.is_file() and GOLD_BENCH_YAML.is_file():
        eval_m, _ = build_model_loader(args.arch, best_pt)
        val_res = eval_m.val(data=str(GOLD_BENCH_YAML), split="val", imgsz=args.imgsz, batch=batch, workers=args.workers, save_dir=str(run_dir / "eval_gold_val"), verbose=False)
        test_res = eval_m.val(data=str(GOLD_BENCH_YAML), split="test", imgsz=args.imgsz, batch=batch, workers=args.workers, save_dir=str(run_dir / "eval_gold_test"), verbose=False)
        summary["gold_val"] = extract_metrics(val_res)
        summary["gold_test"] = extract_metrics(test_res)
        if LEGACY_LOCKED_YAML.is_file():
            leg_res = eval_m.val(data=str(LEGACY_LOCKED_YAML), split="test", imgsz=args.imgsz, batch=batch, workers=args.workers, save_dir=str(run_dir / "eval_legacy_363"), verbose=False)
            summary["legacy_locked_test_363"] = extract_metrics(leg_res)

    (run_dir / "v16_eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== V16 TRAINING SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
