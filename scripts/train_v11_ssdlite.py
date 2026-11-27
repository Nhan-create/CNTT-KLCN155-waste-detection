"""Train SSDLite320-MobileNetV3-Large (Small-Anchor) V11 on V11 balanced dataset with ZoomOut, photometric augmentation, and background hard-negative loss."""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.detection_manifest import read_yolo_labels
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.ssdlite import ARCHITECTURE, SSDLiteWasteDetector, build_ssdlite, resolve_device
from src.detection.training import (
    _atomic_checkpoint,
    _atomic_json,
    collate_detection_batch,
    configure_background_loss,
    evaluate_detector,
)

V11_RECORDS = REPO / "data" / "detection_v11_balanced" / "manifests" / "v11_ssdlite_train_records.json"
V9_VAL_IMG_DIR = REPO / "data" / "detection_v9_quality_improved" / "images" / "val"
V9_VAL_LBL_DIR = REPO / "data" / "detection_v9_quality_improved" / "labels" / "val"
LOCKED_TEST_IMG_DIR = REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test"
LOCKED_TEST_LBL_DIR = REPO / "data" / "detection_v8_working_task2_v2_rc" / "labels" / "test"
HARD_NEG_DIR = REPO / "data" / "benchmarks" / "independent_v4g"
S2_INIT_PATH = REPO / "artifacts" / "autonomous_v9" / "task5b" / "stage2" / "S2_ssdlite320_smallanchor_20ep" / "weights" / "best.pt"
OUT_DIR = REPO / "artifacts" / "v11_upgrade" / "ssdlite320_v11"


def collect_split_records(img_dir: Path, lbl_dir: Path, source: str) -> list[dict]:
    records = []
    for img in sorted(img_dir.iterdir()):
        if not img.is_file() or img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.is_file():
            lbl.write_text("", encoding="utf-8")
        objs = read_yolo_labels(lbl)
        records.append(
            {
                "image": str(img.resolve()),
                "labels": str(lbl.resolve()),
                "source": source,
                "object_count": len(objs),
            }
        )
    return records


class SSDLiteV11Dataset(Dataset):
    """SSDLite dataset with SSD ZoomOut, horizontal flip, and photometric jitter."""

    def __init__(self, records: list[dict], *, augment: bool = False) -> None:
        self.records = records
        self.augment = augment
        self.color_jitter = v2.ColorJitter(brightness=0.28, contrast=0.28, saturation=0.25, hue=0.04)

    def __len__(self) -> int:
        return len(self.records)

    def _apply_zoom_out(self, image: Image.Image, boxes: list[list[float]]) -> tuple[Image.Image, list[list[float]]]:
        """Classic SSD ZoomOut: embed image into a 1.15x-1.75x padded neutral canvas to teach small objects."""
        w, h = image.size
        scale = random.uniform(1.15, 1.75)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        ox = random.randint(0, max(0, nw - w))
        oy = random.randint(0, max(0, nh - h))
        # Neutral background tone sampled near image edge mean (gray/off-white/indoor floor)
        fill = (random.randint(90, 210), random.randint(90, 210), random.randint(90, 210))
        canvas = Image.new("RGB", (nw, nh), fill)
        canvas.paste(image, (ox, oy))
        shifted = [[x1 + ox, y1 + oy, x2 + ox, y2 + oy] for x1, y1, x2, y2 in boxes]
        return canvas, shifted

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record["image"]) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        # SSDLite320 resizes internally to 320x320; capping train decode at 400px speeds I/O without loss
        if self.augment and max(image.size) > 400:
            image.thumbnail((400, 400), Image.Resampling.BILINEAR)
        width, height = image.size
        boxes: list[list[float]] = []
        labels: list[int] = []
        for class_id, x, y, bw, bh in read_yolo_labels(Path(record["labels"])):
            x1 = max(0.0, (x - bw / 2.0) * width)
            y1 = max(0.0, (y - bh / 2.0) * height)
            x2 = min(float(width), (x + bw / 2.0) * width)
            y2 = min(float(height), (y + bh / 2.0) * height)
            if (x2 - x1) >= 2.0 and (y2 - y1) >= 2.0:
                boxes.append([x1, y1, x2, y2])
                labels.append(class_id + 1)

        if self.augment:
            # Random ZoomOut (helps small objects & glossy-floor scale variance)
            if boxes and random.random() < 0.35:
                image, boxes = self._apply_zoom_out(image, boxes)
                width, height = image.size
            # Horizontal flip
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
                boxes = [[width - x2, y1, width - x1, y2] for x1, y1, x2, y2 in boxes]

        tensor = pil_to_tensor(image).to(dtype=torch.float32).div_(255.0)
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels_tensor = torch.tensor(labels, dtype=torch.int64)
        return tensor, {"boxes": boxes_tensor, "labels": labels_tensor}, record


def _gpu_color_jitter(img: torch.Tensor) -> torch.Tensor:
    if random.random() >= 0.75:
        return img
    x = img * random.uniform(0.76, 1.26)
    c_mean = x.mean(dim=(1, 2), keepdim=True)
    x = (x - c_mean) * random.uniform(0.80, 1.22) + c_mean
    gray = 0.299 * x[0:1] + 0.587 * x[1:2] + 0.114 * x[2:3]
    x = (x - gray) * random.uniform(0.80, 1.22) + gray
    return x.clamp_(0.0, 1.0)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    freeze_bn: bool = False,
) -> dict[str, float]:
    model.train()
    if freeze_bn:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    totals: collections.Counter[str] = collections.Counter()
    image_count = 0
    for batch_idx, (images, targets, _) in enumerate(loader, 1):
        images = [_gpu_color_jitter(img.to(device, non_blocking=True)) for img in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        optimizer.zero_grad(set_to_none=True)
        losses = model(images, targets)
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            print(f"  Warning: non-finite loss at batch {batch_idx}, skipping batch", flush=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        bs = len(images)
        image_count += bs
        for k, v in losses.items():
            totals[k] += float(v.detach()) * bs
    return {k: round(v / max(1, image_count), 5) for k, v in totals.items()}


def count_zero_recall_classes(val_report: dict) -> list[str]:
    out = []
    for cls_name, stats in val_report.get("per_class", {}).items():
        if stats.get("objects", 0) > 0 and stats.get("recall", 0.0) <= 0.0:
            out.append(cls_name)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0004)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=9)
    parser.add_argument("--minimum-background-samples", type=int, default=48)
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device("auto")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "weights").mkdir(parents=True, exist_ok=True)

    train_records = json.loads(V11_RECORDS.read_text(encoding="utf-8"))
    val_records = collect_split_records(V9_VAL_IMG_DIR, V9_VAL_LBL_DIR, "v9_val")
    test_records = collect_split_records(LOCKED_TEST_IMG_DIR, LOCKED_TEST_LBL_DIR, "locked_test")
    print(
        f"Training SSDLite320 Small-Anchor V11 on {device} | "
        f"train={len(train_records)}, val={len(val_records)}, test={len(test_records)} | "
        f"epochs={args.epochs}, bs={args.batch_size}, lr={args.lr}",
        flush=True,
    )

    train_loader = DataLoader(
        SSDLiteV11Dataset(train_records, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_detection_batch,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        SSDLiteV11Dataset(val_records, augment=False),
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_detection_batch,
    )
    test_loader = DataLoader(
        SSDLiteV11Dataset(test_records, augment=False),
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_detection_batch,
    )

    # Load S2 Small-Anchor warm-start
    init_ckpt = torch.load(S2_INIT_PATH, map_location="cpu", weights_only=True)
    init_meta = init_ckpt.get("metadata", {})
    anchor_min_ratio = float(init_meta.get("anchor_min_ratio", 0.07))
    matcher_iou = float(init_meta.get("matcher_iou_threshold", 0.40))

    model = build_ssdlite(
        pretrained=False,
        anchor_min_ratio=anchor_min_ratio,
        matcher_iou_threshold=matcher_iou,
    )
    model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
    model = configure_background_loss(model, minimum_background_samples=args.minimum_background_samples)
    model.score_thresh = 0.001
    model.nms_thresh = 0.55
    model.detections_per_img = 100
    model = model.to(device)
    print(
        f"Warm-started from {S2_INIT_PATH.name} (anchor_min_ratio={anchor_min_ratio}, matcher_iou={matcher_iou})",
        flush=True,
    )

    run_metadata = {
        "architecture": ARCHITECTURE,
        "backend": "ssdlite",
        "class_names": list(DETECTION_CLASS_NAMES),
        "background_index": 0,
        "trained": True,
        "image_size": 320,
        "anchor_min_ratio": anchor_min_ratio,
        "matcher_iou_threshold": matcher_iou,
        "dataset_version": "detection_v11_balanced",
        "initial_checkpoint": str(S2_INIT_PATH),
        "minimum_background_samples": args.minimum_background_samples,
        "version": "v11",
    }

    # Epoch 0 baseline eval on V9 Val
    base_val = evaluate_detector(model, val_loader, device, confidence_threshold=0.35)
    base_zr = count_zero_recall_classes(base_val)
    print(
        f"Baseline (Ep 0) V9 Val: mAP@0.5={base_val['map50']:.4f} mAP@0.5:0.95={base_val['map50_95']:.4f} "
        f"P={base_val['precision']:.4f} R={base_val['recall']:.4f} zero_recall={base_zr}",
        flush=True,
    )

    # Differential LR: backbone slower, detection head faster
    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.45},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.04
    )

    # Selection metric: balanced combination of mAP@0.5 and mAP@0.5:0.95 (with penalty if any dead class)
    def selection_score(rep: dict) -> float:
        zr = len(count_zero_recall_classes(rep))
        return 0.55 * rep["map50"] + 0.45 * rep["map50_95"] - 0.05 * zr

    best_score = selection_score(base_val)
    best_epoch = 0
    stale = 0
    best_val = base_val
    best_path = OUT_DIR / "weights" / "best.pt"
    last_path = OUT_DIR / "weights" / "last.pt"
    history = [{"epoch": 0, "validation": base_val, "score": round(best_score, 4), "zero_recall": base_zr}]

    # Save initial baseline as initial best so crashes always leave a valid checkpoint
    _atomic_checkpoint(
        best_path,
        {
            "epoch": max(1, int(init_ckpt.get("epoch", 20))),
            "training_epoch": 0,
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "metadata": run_metadata,
            "validation": base_val,
        },
    )

    for epoch in range(1, args.epochs + 1):
        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs)", flush=True)
            break
        ep_t0 = time.perf_counter()
        # Freeze BN stats during final 25% of epochs for crisp calibration
        freeze_bn = epoch > int(args.epochs * 0.75)
        train_losses = train_one_epoch(model, train_loader, optimizer, device, freeze_bn=freeze_bn)
        val_rep = evaluate_detector(model, val_loader, device, confidence_threshold=0.35)
        scheduler.step()
        zr = count_zero_recall_classes(val_rep)
        sc = selection_score(val_rep)
        elapsed = time.perf_counter() - ep_t0

        stale += 1
        tag = ""
        payload = {
            "epoch": epoch,
            "training_epoch": epoch,
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "metadata": run_metadata,
            "validation": val_rep,
        }
        if sc > best_score:
            best_score = sc
            best_epoch = epoch
            best_val = val_rep
            stale = 0
            _atomic_checkpoint(best_path, payload)
            tag = " *BEST*"
        _atomic_checkpoint(last_path, payload)

        history.append(
            {
                "epoch": epoch,
                "sec": round(elapsed, 1),
                "train": train_losses,
                "validation": val_rep,
                "score": round(sc, 4),
                "zero_recall": zr,
            }
        )
        _atomic_json(OUT_DIR / "history.json", history)
        print(
            f"Ep {epoch:02d}/{args.epochs} ({elapsed:.1f}s) cls={train_losses.get('classification',0):.3f} "
            f"reg={train_losses.get('bbox_regression',0):.3f} | "
            f"Val mAP50={val_rep['map50']:.4f} mAP50_95={val_rep['map50_95']:.4f} "
            f"P={val_rep['precision']:.4f} R={val_rep['recall']:.4f} zr={len(zr)}{tag}",
            flush=True,
        )

    # Strict load check via production SSDLiteWasteDetector
    det = SSDLiteWasteDetector(best_path, device="auto", confidence_threshold=0.35, iou_threshold=0.55)
    _ = det.detect_pil(Image.new("RGB", (64, 64)))
    print(f"Strict SSDLiteWasteDetector load OK (best_epoch={best_epoch})", flush=True)

    # Post-selection Locked Test & 40 Independent Hard Negatives eval
    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    test_rep = evaluate_detector(model, test_loader, device, confidence_threshold=0.35)

    hn_imgs = sorted(
        p for p in HARD_NEG_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and "hardneg" in p.name.lower()
    )
    fp_imgs = 0
    fp_boxes = 0
    for img_p in hn_imgs:
        with Image.open(img_p) as im:
            res = det.detect_pil(im)
        if res.detections:
            fp_imgs += 1
            fp_boxes += len(res.detections)

    summary = {
        "checkpoint": str(best_path),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "best_epoch": best_epoch,
        "anchor_min_ratio": anchor_min_ratio,
        "baseline_val_259": {
            "map50": round(base_val["map50"], 4),
            "map50_95": round(base_val["map50_95"], 4),
            "precision": round(base_val["precision"], 4),
            "recall": round(base_val["recall"], 4),
            "zero_recall_classes": base_zr,
        },
        "v11_val_259": best_val,
        "v11_val_zero_recall_classes": count_zero_recall_classes(best_val),
        "v11_locked_test_363": test_rep,
        "hard_negatives_40_at_035": {
            "num_images": len(hn_imgs),
            "images_with_fp": fp_imgs,
            "total_fp_boxes": fp_boxes,
            "fp_images_rate": round(fp_imgs / max(1, len(hn_imgs)), 4),
            "fp_boxes_per_image": round(fp_boxes / max(1, len(hn_imgs)), 4),
        },
    }
    _atomic_json(OUT_DIR / "v11_ssdlite_summary.json", summary)
    print("=== SSDLITE320 V11 SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "checkpoint": summary["checkpoint"],
                "elapsed_min": summary["elapsed_min"],
                "best_epoch": summary["best_epoch"],
                "baseline_val_259": summary["baseline_val_259"],
                "v11_val_259_headline": {
                    k: round(best_val[k], 4) for k in ("map50", "map50_95", "precision", "recall")
                },
                "v11_val_zero_recall_classes": summary["v11_val_zero_recall_classes"],
                "v11_locked_test_headline": {
                    k: round(test_rep[k], 4) for k in ("map50", "map50_95", "precision", "recall")
                },
                "hard_negatives_40_at_035": summary["hard_negatives_40_at_035"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
