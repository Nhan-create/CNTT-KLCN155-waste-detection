"""Train SSDLite320-MobileNetV3-Large (Small-Anchor) V11 fast on RTX 2050: RAM-buffered 360px JPEGs, AMP bs=16 (817MB VRAM), frozen BN, EMA, mild ZoomOut, and hard-negative background loss."""

from __future__ import annotations

import argparse
import collections
import copy
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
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


def build_ram_cache(records: list[dict], max_side: int = 360) -> dict[str, tuple[bytes, int, int, list[tuple]]]:
    """Encode each unique training image once to <=360px JPEG bytes + parsed YOLO labels (~85 MB RAM)."""
    cache: dict[str, tuple[bytes, int, int, list[tuple]]] = {}
    for rec in records:
        key = rec["image"]
        if key in cache:
            continue
        with Image.open(key) as opened:
            im = ImageOps.exif_transpose(opened).convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            w, h = im.size
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=88)
        labels = read_yolo_labels(Path(rec["labels"]))
        cache[key] = (buf.getvalue(), w, h, labels)
    return cache


class SSDLiteRamTrainDataset(Dataset):
    """Zero-disk-I/O SSDLite train dataset with mild SSD ZoomOut & horizontal flip."""

    def __init__(
        self,
        records: list[dict],
        ram_cache: dict[str, tuple[bytes, int, int, list[tuple]]],
        *,
        zoom_out_prob: float = 0.12,
    ) -> None:
        self.records = records
        self.ram_cache = ram_cache
        self.zoom_out_prob = zoom_out_prob

    def __len__(self) -> int:
        return len(self.records)

    def _apply_zoom_out(self, image: Image.Image, boxes: list[list[float]]) -> tuple[Image.Image, list[list[float]]]:
        w, h = image.size
        scale = random.uniform(1.10, 1.45)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        ox = random.randint(0, max(0, nw - w))
        oy = random.randint(0, max(0, nh - h))
        fill = (random.randint(105, 215), random.randint(105, 215), random.randint(105, 215))
        canvas = Image.new("RGB", (nw, nh), fill)
        canvas.paste(image, (ox, oy))
        shifted = [[x1 + ox, y1 + oy, x2 + ox, y2 + oy] for x1, y1, x2, y2 in boxes]
        return canvas, shifted

    def __getitem__(self, index: int):
        record = self.records[index]
        raw_bytes, width, height, raw_labels = self.ram_cache[record["image"]]
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            image = opened.convert("RGB")
        boxes: list[list[float]] = []
        labels: list[int] = []
        for class_id, x, y, bw, bh in raw_labels:
            x1 = max(0.0, (x - bw / 2.0) * width)
            y1 = max(0.0, (y - bh / 2.0) * height)
            x2 = min(float(width), (x + bw / 2.0) * width)
            y2 = min(float(height), (y + bh / 2.0) * height)
            if (x2 - x1) >= 2.0 and (y2 - y1) >= 2.0:
                boxes.append([x1, y1, x2, y2])
                labels.append(class_id + 1)

        # Mild ZoomOut + Horizontal flip (p=0.5)
        if boxes and random.random() < self.zoom_out_prob:
            image, boxes = self._apply_zoom_out(image, boxes)
            width, height = image.size
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
            boxes = [[width - x2, y1, width - x1, y2] for x1, y1, x2, y2 in boxes]

        tensor = pil_to_tensor(image).to(dtype=torch.float32).div_(255.0)
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels_tensor = torch.tensor(labels, dtype=torch.int64)
        return tensor, {"boxes": boxes_tensor, "labels": labels_tensor}, record


class SSDLiteEvalDataset(Dataset):
    """Exact original-resolution evaluation dataset matching runtime SSDLiteWasteDetector."""

    def __init__(self, records: list[dict]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record["image"]) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            tensor = pil_to_tensor(image).to(dtype=torch.float32).div_(255.0)
        width, height = image.size
        boxes: list[list[float]] = []
        labels: list[int] = []
        for class_id, x, y, bw, bh in read_yolo_labels(Path(record["labels"])):
            x1 = max(0.0, (x - bw / 2.0) * width)
            y1 = max(0.0, (y - bh / 2.0) * height)
            x2 = min(float(width), (x + bw / 2.0) * width)
            y2 = min(float(height), (y + bh / 2.0) * height)
            if (x2 - x1) >= 1.0 and (y2 - y1) >= 1.0:
                boxes.append([x1, y1, x2, y2])
                labels.append(class_id + 1)
        return (
            tensor,
            {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "labels": torch.tensor(labels, dtype=torch.int64)},
            record,
        )


def _gpu_color_jitter(img: torch.Tensor) -> torch.Tensor:
    if random.random() >= 0.65:
        return img
    x = img * random.uniform(0.80, 1.22)
    c_mean = x.mean(dim=(1, 2), keepdim=True)
    x = (x - c_mean) * random.uniform(0.82, 1.20) + c_mean
    gray = 0.299 * x[0:1] + 0.587 * x[1:2] + 0.114 * x[2:3]
    x = (x - gray) * random.uniform(0.82, 1.20) + gray
    return x.clamp_(0.0, 1.0)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.992) -> None:
    for ep, mp in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
    for eb, mb in zip(ema_model.buffers(), model.buffers()):
        eb.data.copy_(mb.data)


def train_one_epoch(
    model: nn.Module,
    ema_model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    # Keep BatchNorm stats frozen (critical for small-batch fine-tuning stability on MobileNetV3 backbone)
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    totals: collections.Counter[str] = collections.Counter()
    image_count = 0
    use_amp = device.type == "cuda"
    for batch_idx, (images, targets, _) in enumerate(loader, 1):
        images = [_gpu_color_jitter(img.to(device, non_blocking=True)) for img in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            losses = model(images, targets)
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            print(f"  Warning: non-finite loss at batch {batch_idx}, skipping", flush=True)
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.update()
        update_ema(ema_model, model, decay=0.992)
        bs = len(images)
        image_count += bs
        for k, v in losses.items():
            totals[k] += float(v.detach()) * bs
        if batch_idx % 80 == 0 or batch_idx == len(loader):
            print(f"    batch {batch_idx}/{len(loader)} ({image_count} imgs)", flush=True)
    return {k: round(v / max(1, image_count), 5) for k, v in totals.items()}


def count_zero_recall_classes(val_report: dict) -> list[str]:
    out = []
    for cls_name, stats in val_report.get("per_class", {}).items():
        if stats.get("objects", 0) > 0 and stats.get("recall", 0.0) <= 0.0:
            out.append(cls_name)
    return out


def collect_records_from_train_txt(train_txt: Path, source: str) -> list[dict]:
    records = []
    for raw in train_txt.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        img = Path(line)
        if not img.is_file():
            continue
        lbl = img.parents[2] / "labels" / img.parent.name / f"{img.stem}.txt"
        if not lbl.is_file():
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("", encoding="utf-8")
        records.append(
            {
                "image": str(img.resolve()),
                "labels": str(lbl.resolve()),
                "source": source,
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.00022)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=14)
    parser.add_argument("--zoom-out-prob", type=float, default=0.10)
    parser.add_argument("--init-checkpoint", type=Path, default=S2_INIT_PATH)
    parser.add_argument("--train-txt", type=Path, default=None, help="Optional YOLO train .txt list (e.g. detection_v13_dense_real/train_v13.txt)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--version", type=str, default="v11")
    parser.add_argument("--minimum-background-samples", type=int, default=32)
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device("auto")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights").mkdir(parents=True, exist_ok=True)

    if args.train_txt is not None:
        train_records = collect_records_from_train_txt(args.train_txt, args.train_txt.parent.name)
        dataset_ver = args.train_txt.parent.name
    else:
        train_records = json.loads(V11_RECORDS.read_text(encoding="utf-8"))
        dataset_ver = "detection_v11_balanced"
    val_records = collect_split_records(V9_VAL_IMG_DIR, V9_VAL_LBL_DIR, "v9_val")
    test_records = collect_split_records(LOCKED_TEST_IMG_DIR, LOCKED_TEST_LBL_DIR, "locked_test")
    print(
        f"Training SSDLite320 Small-Anchor V11 (RAM-buffered + AMP bs={args.batch_size} + frozen BN + EMA) on {device} | "
        f"train={len(train_records)}, val={len(val_records)}, test={len(test_records)} | epochs={args.epochs}, lr={args.lr}",
        flush=True,
    )

    c_t0 = time.perf_counter()
    ram_cache = build_ram_cache(train_records, max_side=360)
    print(f"RAM cache built for {len(ram_cache)} unique images in {time.perf_counter()-c_t0:.1f}s", flush=True)

    train_loader = DataLoader(
        SSDLiteRamTrainDataset(train_records, ram_cache, zoom_out_prob=args.zoom_out_prob),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_detection_batch,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        SSDLiteEvalDataset(val_records),
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_detection_batch,
    )
    test_loader = DataLoader(
        SSDLiteEvalDataset(test_records),
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_detection_batch,
    )

    init_ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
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
    ema_model = copy.deepcopy(model).eval()

    run_metadata = {
        "architecture": ARCHITECTURE,
        "backend": "ssdlite",
        "class_names": list(DETECTION_CLASS_NAMES),
        "background_index": 0,
        "trained": True,
        "image_size": 320,
        "anchor_min_ratio": anchor_min_ratio,
        "matcher_iou_threshold": matcher_iou,
        "dataset_version": dataset_ver,
        "initial_checkpoint": str(args.init_checkpoint),
        "minimum_background_samples": args.minimum_background_samples,
        "freeze_batch_norm_statistics": True,
        "version": args.version,
    }

    base_val = evaluate_detector(model, val_loader, device, confidence_threshold=0.35)
    base_zr = count_zero_recall_classes(base_val)
    print(
        f"Baseline (Ep 0) V9 Val: mAP@0.5={base_val['map50']:.4f} mAP@0.5:0.95={base_val['map50_95']:.4f} "
        f"P={base_val['precision']:.4f} R={base_val['recall']:.4f} zero_recall={base_zr}",
        flush=True,
    )

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.35},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    # 1-epoch linear warmup + cosine decay
    def lr_lambda(ep_idx: int) -> float:
        if ep_idx == 0:
            return 0.4
        prog = (ep_idx - 1) / max(1, args.epochs - 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler(device=device.type, enabled=device.type == "cuda")

    def selection_score(rep: dict) -> float:
        zr = len(count_zero_recall_classes(rep))
        return 0.45 * rep["map50"] + 0.55 * rep["map50_95"] - 0.02 * zr

    best_score = selection_score(base_val)
    best_epoch = 0
    best_src = "init"
    stale = 0
    best_val = base_val
    best_path = out_dir / "weights" / "best.pt"
    last_path = out_dir / "weights" / "last.pt"
    history = [{"epoch": 0, "src": "init", "validation": base_val, "score": round(best_score, 4), "zero_recall": base_zr}]

    _atomic_checkpoint(
        best_path,
        {
            "epoch": max(1, int(init_ckpt.get("epoch", 14))),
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
        train_losses = train_one_epoch(model, ema_model, train_loader, optimizer, scaler, device)
        scheduler.step()

        # Evaluate live & EMA on V9 Val (takes ~6s each)
        best_ep_sc = -1e9
        best_ep = None
        for tag_src, cand in (("live", model), ("ema", ema_model)):
            vr = evaluate_detector(cand, val_loader, device, confidence_threshold=0.35)
            zr = count_zero_recall_classes(vr)
            sc = selection_score(vr)
            if sc > best_ep_sc:
                best_ep_sc = sc
                best_ep = (tag_src, cand, vr, zr, sc)

        tag_src, cand, val_rep, zr, sc = best_ep
        elapsed = time.perf_counter() - ep_t0

        stale += 1
        tag = ""
        payload = {
            "epoch": epoch,
            "training_epoch": epoch,
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()},
            "metadata": {**run_metadata, "selected_weights": tag_src},
            "validation": val_rep,
        }
        if sc > best_score:
            best_score = sc
            best_epoch = epoch
            best_src = tag_src
            best_val = val_rep
            stale = 0
            _atomic_checkpoint(best_path, payload)
            tag = f" *BEST({tag_src})*"
        _atomic_checkpoint(last_path, payload)

        history.append(
            {
                "epoch": epoch,
                "src": tag_src,
                "sec": round(elapsed, 1),
                "train": train_losses,
                "validation": val_rep,
                "score": round(sc, 4),
                "zero_recall": zr,
            }
        )
        _atomic_json(out_dir / "history.json", history)
        print(
            f"Ep {epoch:02d}/{args.epochs} ({elapsed:.1f}s) [{tag_src}] cls={train_losses.get('classification',0):.3f} "
            f"reg={train_losses.get('bbox_regression',0):.3f} | "
            f"Val mAP50={val_rep['map50']:.4f} mAP50_95={val_rep['map50_95']:.4f} "
            f"P={val_rep['precision']:.4f} R={val_rep['recall']:.4f} zr={zr}{tag}",
            flush=True,
        )

    det = SSDLiteWasteDetector(best_path, device="auto", confidence_threshold=0.35, iou_threshold=0.55)
    _ = det.detect_pil(Image.new("RGB", (64, 64)))
    print(f"Strict SSDLiteWasteDetector load OK (best_epoch={best_epoch}, src={best_src})", flush=True)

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
        "best_source": best_src,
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
    _atomic_json(out_dir / "v11_ssdlite_summary.json", summary)
    print("=== SSDLITE320 V11 SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "checkpoint": summary["checkpoint"],
                "elapsed_min": summary["elapsed_min"],
                "best_epoch": summary["best_epoch"],
                "best_source": summary["best_source"],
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
