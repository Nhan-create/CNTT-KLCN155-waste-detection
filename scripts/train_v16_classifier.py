"""Train 11-class MobileNetV3-Large V16 (10 canonical waste classes + background_not_waste).

Trains cleanly from official_run/best_model.pt (clean 10-class studio waste features,
zero V9/V14/V15 label poisoning) -> 11-class head on:
  - Clean V16 Gold field GT crops (0..9, min_box_px>=32, excluding synthetic segcp cutouts)
  - Clean single-object Studio samples (0..9) from data/processed_v2/train
  - Pure 0-box Vietnamese street Hard Negative crops (class 10: background_not_waste):
      * Real low-conf detector FPs mined ONLY on verified 0-box HN images using
        YOLO11s V16 S2 (0.04) + YOLO11s-P2 V16 (0.04) + SSDLite512 V16 (0.08) — ZERO posfp noise
      * Deterministic multi-scale street/background patches from verified 0-box HN images

Applies post-hoc Temperature Scaling (T*) on Gold Val 11-class logits, saves a
canonical CheckpointMetadata envelope with CLASS_NAMES_WITH_BACKGROUND, and verifies
strict loading in both MobileNetClassifier (Tab 1 stays strictly 10-class) and WastePredictor.
"""

from __future__ import annotations

import argparse
import collections
import copy
import io
import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
from torchvision.transforms import v2

warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.app.classifier_service import MobileNetClassifier
from src.data.schema import CLASS_NAMES
from src.detection.checkpoint import (
    BACKGROUND_CLASS_NAME,
    CLASS_NAMES_WITH_BACKGROUND,
    FORMAT_VERSION,
    CheckpointMetadata,
    load_checkpoint,
    save_checkpoint,
)
from src.detection.coordinates import padded_crop_box
from src.detection.mobilenetv3 import MODEL_ID, build_model
from src.detection.predict import WastePredictor
from src.detection.ssdlite import SSDLiteWasteDetector
from src.detection.types import BoundingBox
from src.detection.yolo import WasteDetector

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES_WITH_BACKGROUND)}
BG_IDX = CLASS_TO_IDX[BACKGROUND_CLASS_NAME]


def load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        im = ImageOps.exif_transpose(opened)
        if im.mode == "P":
            im = im.convert("RGBA").convert("RGB")
        elif im.mode != "RGB":
            im = im.convert("RGB")
        else:
            im = im.copy()
    return im


def encode_jpeg_ram(path: Path, max_side: int = 256) -> bytes:
    im = load_rgb_image(path)
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def collect_image_label_pairs(
    img_dir: Path,
    lbl_dir: Path,
    *,
    exclude_substrings: tuple[str, ...] = (),
) -> tuple[list[tuple[Path, Path]], list[Path]]:
    pos_pairs: list[tuple[Path, Path]] = []
    hn_images: list[Path] = []
    for img in sorted(img_dir.iterdir()):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        low = img.stem.lower()
        if exclude_substrings and any(sub in low for sub in exclude_substrings):
            continue
        lbl = lbl_dir / f"{img.stem}.txt"
        lines = (
            [ln.strip() for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if lbl.is_file()
            else []
        )
        if lines:
            pos_pairs.append((img, lbl))
        else:
            hn_images.append(img)
    return pos_pairs, hn_images


def extract_waste_crops(
    pairs: list[tuple[Path, Path]],
    out_dir: Path,
    *,
    pad_ratio: float = 0.14,
    min_box_px: int = 32,
    max_side: int = 288,
) -> list[tuple[Path, int]]:
    marker = out_dir / "_done.json"
    if marker.is_file():
        rows: list[tuple[Path, int]] = []
        for cls_name in CLASS_NAMES:
            cdir = out_dir / cls_name
            if cdir.is_dir():
                for f in sorted(cdir.glob("*.jpg")):
                    rows.append((f, CLASS_TO_IDX[cls_name]))
        if rows:
            return rows

    out_dir.mkdir(parents=True, exist_ok=True)
    for cls_name in CLASS_NAMES:
        (out_dir / cls_name).mkdir(parents=True, exist_ok=True)

    rows = []
    idx = 0
    for img_path, lbl_path in pairs:
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if not lines:
            continue
        im = load_rgb_image(img_path)
        w, h = im.size
        for box_i, ln in enumerate(lines):
            parts = ln.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            if not (0 <= cls_id < len(CLASS_NAMES)):
                continue
            xc, yc, bw, bh = (float(v) for v in parts[1:5])
            x1, y1 = (xc - bw / 2.0) * w, (yc - bh / 2.0) * h
            x2, y2 = (xc + bw / 2.0) * w, (yc + bh / 2.0) * h
            if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
                continue
            bbox = BoundingBox(x1, y1, x2, y2).clip(w, h)
            if bbox is None:
                continue
            cbox = padded_crop_box(bbox, w, h, pad_ratio)
            if cbox is None:
                continue
            crop = im.crop(cbox)
            if min(crop.size) < min_box_px:
                continue
            if max(crop.size) > max_side:
                crop.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            cls_name = CLASS_NAMES[cls_id]
            dst = out_dir / cls_name / f"{idx:06d}_{img_path.stem[:24]}_{box_i}.jpg"
            crop.save(dst, format="JPEG", quality=92)
            rows.append((dst, cls_id))
            idx += 1

    marker.write_text(json.dumps({"count": len(rows)}), encoding="utf-8")
    return rows


def extract_pure_hn_crops(
    hn_images: list[Path],
    detectors: list,
    out_dir: Path,
    *,
    patches_per_hn: int = 6,
    pad_ratio: float = 0.12,
    min_box_px: int = 24,
    max_side: int = 288,
    seed: int = 42,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Mine detector FPs + multi-scale background patches strictly on verified 0-box HN images."""
    marker = out_dir / "_done.json"
    fp_dir = out_dir / "mined_fp"
    patch_dir = out_dir / "street_patch"
    if marker.is_file():
        fp_rows = [(p, BG_IDX) for p in sorted(fp_dir.glob("*.jpg"))] if fp_dir.is_dir() else []
        patch_rows = [(p, BG_IDX) for p in sorted(patch_dir.glob("*.jpg"))] if patch_dir.is_dir() else []
        if fp_rows or patch_rows:
            return fp_rows, patch_rows

    fp_dir.mkdir(parents=True, exist_ok=True)
    patch_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    fp_rows: list[tuple[Path, int]] = []
    patch_rows: list[tuple[Path, int]] = []
    fp_idx = 0
    patch_idx = 0

    for img_path in hn_images:
        im = load_rgb_image(img_path)
        w, h = im.size
        seen_boxes: list[tuple[float, float, float, float]] = []
        for det in detectors:
            res = det.detect_pil(im)
            for d in res.detections:
                box_t = (d.box.x1, d.box.y1, d.box.x2, d.box.y2)
                if (box_t[2] - box_t[0]) < min_box_px or (box_t[3] - box_t[1]) < min_box_px:
                    continue
                if any(_box_iou_xyxy(box_t, prev) > 0.65 for prev in seen_boxes):
                    continue
                seen_boxes.append(box_t)
                cbox = padded_crop_box(d.box, w, h, pad_ratio)
                if cbox is None:
                    continue
                crop = im.crop(cbox)
                if min(crop.size) < min_box_px:
                    continue
                if max(crop.size) > max_side:
                    crop.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                dst = fp_dir / f"hnfp_{fp_idx:06d}_{img_path.stem[:20]}.jpg"
                crop.save(dst, format="JPEG", quality=92)
                fp_rows.append((dst, BG_IDX))
                fp_idx += 1

        for p_i in range(patches_per_hn):
            scale = rng.uniform(0.14, 0.48)
            aspect = rng.uniform(0.65, 1.55)
            pw = max(64, min(w, int(round(w * scale * (aspect**0.5)))))
            ph = max(64, min(h, int(round(h * scale / (aspect**0.5)))))
            left = rng.randint(0, max(0, w - pw))
            top = rng.randint(0, max(0, h - ph))
            crop = im.crop((left, top, left + pw, top + ph))
            if min(crop.size) < min_box_px:
                continue
            if max(crop.size) > max_side:
                crop.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            dst = patch_dir / f"patch_{patch_idx:06d}_{img_path.stem[:20]}_{p_i}.jpg"
            crop.save(dst, format="JPEG", quality=92)
            patch_rows.append((dst, BG_IDX))
            patch_idx += 1

    marker.write_text(
        json.dumps({"mined_fp": len(fp_rows), "street_patch": len(patch_rows)}),
        encoding="utf-8",
    )
    return fp_rows, patch_rows


def collect_studio_split(split_dir: Path) -> list[tuple[Path, int]]:
    rows: list[tuple[Path, int]] = []
    if not split_dir.is_dir():
        return rows
    for cls_name in CLASS_NAMES:
        cdir = split_dir / cls_name
        if not cdir.is_dir():
            continue
        cls_id = CLASS_TO_IDX[cls_name]
        for p in sorted(cdir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rows.append((p, cls_id))
    return rows


def build_11cls_from_10cls_init(init_ckpt_path: Path | None, device: torch.device) -> tuple[nn.Module, str]:
    """Build 11-class MobileNetV3-Large initialized cleanly from 10-class official_run or ImageNet."""
    model = build_model(MODEL_ID, num_classes=len(CLASS_NAMES_WITH_BACKGROUND), pretrained=True)
    if init_ckpt_path is None or not init_ckpt_path.is_file():
        return model.to(device), "ImageNet1K_V2"

    loaded = load_checkpoint(init_ckpt_path, torch.device("cpu"))
    src_sd = loaded.model_state
    dst_sd = model.state_dict()
    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k] = v.clone()
        elif k == "classifier.3.weight" and v.shape[0] == len(CLASS_NAMES):
            w = dst_sd[k].clone()
            w[: len(CLASS_NAMES)] = v
            nn.init.normal_(w[BG_IDX : BG_IDX + 1], mean=0.0, std=0.02)
            dst_sd[k] = w
        elif k == "classifier.3.bias" and v.shape[0] == len(CLASS_NAMES):
            b = dst_sd[k].clone()
            b[: len(CLASS_NAMES)] = v
            b[BG_IDX] = float(v.mean().item())
            dst_sd[k] = b
    model.load_state_dict(dst_sd, strict=True)
    return model.to(device), str(init_ckpt_path)


class RamBufferedDataset(Dataset):
    """Stores compact JPEG bytes in RAM for fast zero-I/O epochs."""

    def __init__(self, entries: list[tuple[bytes, int, bool]], cpu_tf) -> None:
        self.entries = entries
        self.cpu_tf = cpu_tf

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int):
        raw, label, allow_rot90 = self.entries[index]
        with Image.open(io.BytesIO(raw)) as opened:
            tensor = self.cpu_tf(opened)
        if allow_rot90 and random.random() < 0.12:
            tensor = torch.rot90(tensor, random.choice((1, 3)), dims=(-2, -1))
        return tensor, label


def preload_eval_dataset(samples: list[tuple[Path, int]], eval_tf) -> TensorDataset:
    xs = [eval_tf(load_rgb_image(path)) for path, _ in samples]
    ys = [label for _, label in samples]
    return TensorDataset(torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long))


class EvalDiskDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], eval_tf) -> None:
        self.samples = samples
        self.eval_tf = eval_tf

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        return self.eval_tf(load_rgb_image(path)), label


def gpu_augment_and_normalize(
    x_uint8: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    training: bool,
) -> torch.Tensor:
    x = x_uint8.to(dtype=torch.float32).div_(255.0)
    if training:
        b = x.shape[0]
        bright = torch.empty((b, 1, 1, 1), device=x.device).uniform_(0.78, 1.24)
        x = x * bright
        c_mean = x.mean(dim=(2, 3), keepdim=True)
        contrast = torch.empty((b, 1, 1, 1), device=x.device).uniform_(0.80, 1.22)
        x = (x - c_mean) * contrast + c_mean
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        sat = torch.empty((b, 1, 1, 1), device=x.device).uniform_(0.80, 1.22)
        x = (x - gray) * sat + gray
        x = x.clamp_(0.0, 1.0)
    return (x - mean) / std


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs > lo) & (confs <= hi)
        if not np.any(mask):
            continue
        ece += (mask.sum() / max(1, n)) * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)


def compute_metrics_11cls(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    waste_only_10cls: bool = False,
) -> dict:
    scaled = logits / float(temperature)
    probs_11 = torch.softmax(scaled, dim=1).cpu().numpy()
    y_true = labels.cpu().numpy()

    if waste_only_10cls:
        waste_probs = probs_11[:, : len(CLASS_NAMES)]
        y_pred = waste_probs.argmax(axis=1)
        scaled_10 = scaled[:, : len(CLASS_NAMES)]
        probs_eval = torch.softmax(scaled_10, dim=1).cpu().numpy()
        nll = float(nn.functional.cross_entropy(scaled_10, labels).item())
        names = CLASS_NAMES
    else:
        y_pred = probs_11.argmax(axis=1)
        probs_eval = probs_11
        nll = float(nn.functional.cross_entropy(scaled, labels).item())
        names = CLASS_NAMES_WITH_BACKGROUND

    acc = float((y_pred == y_true).mean()) if len(y_true) else 0.0
    per_class_f1: dict[str, float] = {}
    f1s: list[float] = []
    for idx, name in enumerate(names):
        tp = int(((y_pred == idx) & (y_true == idx)).sum())
        fp = int(((y_pred == idx) & (y_true != idx)).sum())
        fn = int(((y_pred != idx) & (y_true == idx)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class_f1[name] = round(f1, 4)
        if (tp + fn) > 0:
            f1s.append(f1)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    ece = compute_ece(probs_eval, y_true) if len(y_true) else 0.0
    out = {
        "n": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "ece": round(ece, 4),
        "nll": round(nll, 4),
        "per_class_f1": per_class_f1,
    }
    if not waste_only_10cls:
        bg_mask = y_true == BG_IDX
        waste_mask = y_true < BG_IDX
        if np.any(bg_mask):
            out["bg_rejection_acc"] = round(float((y_pred[bg_mask] == BG_IDX).mean()), 4)
            out["bg_mean_prob_on_hn"] = round(float(probs_11[bg_mask, BG_IDX].mean()), 4)
            out["bg_reject_at_035"] = round(float((probs_11[bg_mask, BG_IDX] >= 0.35).mean()), 4)
            out["bg_reject_at_050"] = round(float((probs_11[bg_mask, BG_IDX] >= 0.50).mean()), 4)
        if np.any(waste_mask):
            out["waste_11cls_acc"] = round(float((y_pred[waste_mask] == y_true[waste_mask]).mean()), 4)
            out["waste_false_reject_rate"] = round(float((y_pred[waste_mask] == BG_IDX).mean()), 4)
    return out


@torch.inference_mode()
def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)
        all_logits.append(out.float().cpu())
        all_labels.append(y.long().cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    best_t = 1.0
    best_obj = float("inf")
    y_np = labels.cpu().numpy()
    for t in np.linspace(0.5, 3.5, 121):
        scaled = logits / float(t)
        nll = float(nn.functional.cross_entropy(scaled, labels).item())
        probs = torch.softmax(scaled, dim=1).cpu().numpy()
        ece = compute_ece(probs, y_np)
        obj = nll + 1.0 * ece
        if obj < best_obj:
            best_obj = obj
            best_t = float(t)
    for t in np.linspace(max(0.25, best_t - 0.1), best_t + 0.1, 81):
        scaled = logits / float(t)
        nll = float(nn.functional.cross_entropy(scaled, labels).item())
        probs = torch.softmax(scaled, dim=1).cpu().numpy()
        ece = compute_ece(probs, y_np)
        obj = nll + 1.0 * ece
        if obj < best_obj:
            best_obj = obj
            best_t = float(t)
    return round(best_t, 4)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.985) -> None:
    for ep, mp in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
    for eb, mb in zip(ema_model.buffers(), model.buffers()):
        eb.data.copy_(mb.data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO / "data" / "detection_v16_gold")
    parser.add_argument("--gold-dir", type=Path, default=REPO / "data" / "benchmark_gold_v16")
    parser.add_argument("--studio-dir", type=Path, default=REPO / "data" / "processed_v2")
    parser.add_argument("--init-checkpoint", type=Path, default=REPO / "artifacts" / "official_run" / "best_model.pt")
    parser.add_argument(
        "--detector-primary",
        type=Path,
        default=REPO / "artifacts" / "v16_recovery" / "yolo11s_v16_s2" / "weights" / "best.pt",
    )
    parser.add_argument(
        "--detector-secondary",
        type=Path,
        default=REPO / "artifacts" / "v16_recovery" / "yolo11s_p2_v16_640" / "weights" / "best.pt",
    )
    parser.add_argument(
        "--detector-tertiary",
        type=Path,
        default=REPO / "artifacts" / "v16_recovery" / "ssdlite512_v16" / "weights" / "best.pt",
    )
    parser.add_argument(
        "--crop-cache-dir",
        type=Path,
        default=REPO / "data" / "detection_v16_gold" / "classifier_crops_cache_v16_clean",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO / "artifacts" / "v16_recovery" / "mobilenetv3_v16")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epoch-samples", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training MobileNetV3-Large V16 (11-class clean HN mining + Temp Scaling) on {device}", flush=True)

    # 1. Collect image/label pairs (exclude synthetic segcp cutouts from classifier training crops)
    tr_pos, tr_hn = collect_image_label_pairs(
        args.data_dir / "images" / "train",
        args.data_dir / "labels" / "train",
        exclude_substrings=("segcp",),
    )
    gv_pos, gv_hn = collect_image_label_pairs(args.gold_dir / "images" / "val", args.gold_dir / "labels" / "val")
    gt_pos, gt_hn = collect_image_label_pairs(args.gold_dir / "images" / "test", args.gold_dir / "labels" / "test")
    indep_hn_dir = REPO / "data" / "benchmarks" / "independent_v4g"
    indep_hn = (
        sorted(
            p
            for p in indep_hn_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "hardneg" in p.name.lower()
        )
        if indep_hn_dir.is_dir()
        else []
    )

    if args.smoke_test:
        tr_pos = tr_pos[:60]
        tr_hn = tr_hn[:20]
        gv_pos = gv_pos[:20]
        gv_hn = gv_hn[:8]
        gt_pos = gt_pos[:20]
        gt_hn = gt_hn[:8]
        indep_hn = indep_hn[:8]
        args.epochs = 2
        args.epoch_samples = 256

    print(
        f"Splits: train=({len(tr_pos)} clean pos, {len(tr_hn)} pure hn) | "
        f"gold_val=({len(gv_pos)} pos, {len(gv_hn)} hn) | "
        f"gold_test=({len(gt_pos)} pos, {len(gt_hn)} hn) | indep_hn={len(indep_hn)}",
        flush=True,
    )

    # 2. Extract clean waste crops (min_box_px=32 for train to avoid tiny unreadable fragments)
    cache_root = args.crop_cache_dir if not args.smoke_test else (args.out_dir / "_smoke_crops")
    tr_field_crops = extract_waste_crops(tr_pos, cache_root / "train_field_waste", pad_ratio=0.14, min_box_px=32)
    gv_waste_crops = extract_waste_crops(gv_pos, cache_root / "gold_val_waste", pad_ratio=0.10, min_box_px=20)
    gt_waste_crops = extract_waste_crops(gt_pos, cache_root / "gold_test_waste", pad_ratio=0.10, min_box_px=20)

    # 3. Mine pure 0-box HN FPs at low thresholds across all 3 V16 detectors (ZERO posfp contamination!)
    need_mining = any(
        not (cache_root / sub / "_done.json").is_file()
        for sub in ("train_hn", "gold_val_hn", "gold_test_hn", "indep_hn")
    )
    detectors: list = []
    if need_mining:
        if args.detector_primary.is_file():
            detectors.append(
                WasteDetector(
                    args.detector_primary,
                    device="auto",
                    confidence_threshold=0.04,
                    iou_threshold=0.55,
                    expected_backend="yolo11s",
                )
            )
        if args.detector_secondary.is_file():
            detectors.append(
                WasteDetector(
                    args.detector_secondary,
                    device="auto",
                    confidence_threshold=0.04,
                    iou_threshold=0.55,
                    expected_backend="yolo11s-p2",
                )
            )
        if args.detector_tertiary.is_file():
            detectors.append(
                SSDLiteWasteDetector(
                    args.detector_tertiary,
                    device="auto",
                    confidence_threshold=0.08,
                    iou_threshold=0.55,
                )
            )
        print(f"Mining pure 0-box Hard Negative FPs with {len(detectors)} V16 detectors...", flush=True)

    tr_hn_fp, tr_hn_patch = extract_pure_hn_crops(
        tr_hn, detectors, cache_root / "train_hn", patches_per_hn=6, seed=args.seed
    )
    gv_hn_fp, gv_hn_patch = extract_pure_hn_crops(
        gv_hn, detectors, cache_root / "gold_val_hn", patches_per_hn=6, seed=args.seed + 1
    )
    gt_hn_fp, gt_hn_patch = extract_pure_hn_crops(
        gt_hn, detectors, cache_root / "gold_test_hn", patches_per_hn=6, seed=args.seed + 2
    )
    indep_hn_fp, indep_hn_patch = extract_pure_hn_crops(
        indep_hn, detectors, cache_root / "indep_hn", patches_per_hn=6, seed=args.seed + 3
    )

    detectors.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gv_hn_crops = gv_hn_fp + gv_hn_patch
    gt_hn_crops = gt_hn_fp + gt_hn_patch
    indep_hn_crops = indep_hn_fp + indep_hn_patch

    studio_train_all = collect_studio_split(args.studio_dir / "train")
    studio_val = collect_studio_split(args.studio_dir / "val")
    studio_test = collect_studio_split(args.studio_dir / "test")
    if args.smoke_test:
        studio_val = studio_val[:80]
        studio_test = studio_test[:80]

    rng_s = random.Random(args.seed)
    by_cls: dict[int, list[tuple[Path, int]]] = collections.defaultdict(list)
    for p, y in studio_train_all:
        by_cls[y].append((p, y))
    studio_train_sub: list[tuple[Path, int]] = []
    cap_studio = 24 if args.smoke_test else 650
    for y in range(len(CLASS_NAMES)):
        items = list(by_cls[y])
        rng_s.shuffle(items)
        studio_train_sub.extend(items[:cap_studio])

    # Optional reporting-only V9 Val 259 field crops (apples-to-apples vs V11 69.33%, NEVER used for selection/T*)
    v9_val_cache = REPO / "data" / "detection_v11_balanced" / "field_crops_cache" / "val_v9"
    v9_val_crops: list[tuple[Path, int]] = []
    if v9_val_cache.is_dir() and not args.smoke_test:
        for cls_name in CLASS_NAMES:
            cdir = v9_val_cache / cls_name
            if cdir.is_dir():
                for f in sorted(cdir.glob("*.jpg")):
                    v9_val_crops.append((f, CLASS_TO_IDX[cls_name]))

    print(
        f"Crop inventory: train_field={len(tr_field_crops)} | train_studio={len(studio_train_sub)} | "
        f"train_hn=(fp={len(tr_hn_fp)}, patch={len(tr_hn_patch)}) | "
        f"gold_val=(waste={len(gv_waste_crops)}, hn_fp={len(gv_hn_fp)}, hn_patch={len(gv_hn_patch)}) | "
        f"gold_test=(waste={len(gt_waste_crops)}, hn={len(gt_hn_crops)}) | "
        f"indep_hn=(fp={len(indep_hn_fp)}, patch={len(indep_hn_patch)})",
        flush=True,
    )

    # 4. Buffer training JPEGs in RAM
    b_t0 = time.perf_counter()
    ram_entries: list[tuple[bytes, int, bool]] = []
    for p, y in tr_field_crops:
        ram_entries.append((p.read_bytes(), y, True))
    for p, y in studio_train_sub:
        ram_entries.append((encode_jpeg_ram(p, max_side=256), y, False))
    for p, y in tr_hn_fp:
        ram_entries.append((p.read_bytes(), y, False))
    for p, y in tr_hn_patch:
        ram_entries.append((p.read_bytes(), y, False))
    print(f"RAM buffer ready in {time.perf_counter()-b_t0:.1f}s ({len(ram_entries)} crops)", flush=True)

    # Balanced sampling: 40% clean field waste, 28% clean studio waste, 32% pure 0-box HN (fp 1.6x patch)
    f_counts = collections.Counter(y for _, y in tr_field_crops)
    s_counts = collections.Counter(y for _, y in studio_train_sub)
    f_raw = [1.0 / (max(1, f_counts[y]) ** 0.30) for _, y in tr_field_crops]
    s_raw = [1.0 / (max(1, s_counts[y]) ** 0.25) for _, y in studio_train_sub]
    hn_raw = [1.6] * len(tr_hn_fp) + [1.0] * len(tr_hn_patch)

    f_sum = max(1e-9, sum(f_raw))
    s_sum = max(1e-9, sum(s_raw))
    hn_sum = max(1e-9, sum(hn_raw))
    w_field = 0.40 if studio_train_sub else 0.68
    w_studio = 0.28 if studio_train_sub else 0.0
    w_hn = 0.32
    weights = (
        [w_field * (w / f_sum) for w in f_raw]
        + [w_studio * (w / s_sum) for w in s_raw]
        + [w_hn * (w / hn_sum) for w in hn_raw]
    )

    cpu_train_tf = v2.Compose(
        [
            v2.ToImage(),
            v2.RandomResizedCrop(224, scale=(0.78, 1.0), ratio=(0.84, 1.18), antialias=True),
            v2.RandomHorizontalFlip(0.5),
        ]
    )
    eval_tf = v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((224, 224), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ]
    )

    train_ds = RamBufferedDataset(ram_entries, cpu_train_tf)
    sampler = WeightedRandomSampler(weights, num_samples=args.epoch_samples, replacement=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    gv_waste_loader = DataLoader(preload_eval_dataset(gv_waste_crops, eval_tf), batch_size=64, shuffle=False)
    gv_hn_loader = DataLoader(preload_eval_dataset(gv_hn_crops, eval_tf), batch_size=64, shuffle=False)
    gv_hn_fp_loader = DataLoader(preload_eval_dataset(gv_hn_fp, eval_tf), batch_size=64, shuffle=False) if gv_hn_fp else None
    gv_hn_patch_loader = DataLoader(preload_eval_dataset(gv_hn_patch, eval_tf), batch_size=64, shuffle=False) if gv_hn_patch else None
    gt_waste_loader = DataLoader(preload_eval_dataset(gt_waste_crops, eval_tf), batch_size=64, shuffle=False)
    gt_hn_loader = DataLoader(preload_eval_dataset(gt_hn_crops, eval_tf), batch_size=64, shuffle=False)
    indep_hn_loader = DataLoader(preload_eval_dataset(indep_hn_crops, eval_tf), batch_size=64, shuffle=False) if indep_hn_crops else None
    indep_hn_fp_loader = DataLoader(preload_eval_dataset(indep_hn_fp, eval_tf), batch_size=64, shuffle=False) if indep_hn_fp else None
    indep_hn_patch_loader = DataLoader(preload_eval_dataset(indep_hn_patch, eval_tf), batch_size=64, shuffle=False) if indep_hn_patch else None
    v9_val_loader = DataLoader(preload_eval_dataset(v9_val_crops, eval_tf), batch_size=64, shuffle=False) if v9_val_crops else None

    studio_val_sub = rng_s.sample(studio_val, min(600, len(studio_val))) if studio_val else []
    studio_val_sub_loader = DataLoader(preload_eval_dataset(studio_val_sub, eval_tf), batch_size=64, shuffle=False) if studio_val_sub else None
    studio_val_full_loader = DataLoader(EvalDiskDataset(studio_val, eval_tf), batch_size=64, shuffle=False) if studio_val else None
    studio_test_loader = DataLoader(EvalDiskDataset(studio_test, eval_tf), batch_size=64, shuffle=False) if studio_test else None

    # 5. Clean transfer from official_run 10-class MobileNetV3 -> 11-class head
    model, init_src = build_11cls_from_10cls_init(args.init_checkpoint, device)
    ema_model = copy.deepcopy(model).eval()
    print(f"Initialized 11-class MobileNetV3-Large from: {init_src}", flush=True)

    mean_t = torch.tensor(NORM_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(NORM_STD, device=device).view(1, 3, 1, 1)

    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("classifier.")]
    head_params = [p for n, p in model.named_parameters() if n.startswith("classifier.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1.0e-4},
            {"params": head_params, "lr": 5.5e-4},
        ],
        weight_decay=2.0e-4,
    )

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx == 0:
            return 0.50
        prog = (ep_idx - 1) / max(1, args.epochs - 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, max(0.0, prog)))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    scaler = torch.amp.GradScaler(device=device.type, enabled=device.type == "cuda")

    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    best_src = "init"
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        if epoch > args.epochs - 4:
            for m in model.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()

        running_loss = 0.0
        seen = 0
        for x_u8, y in train_loader:
            x_u8 = x_u8.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x = gpu_augment_and_normalize(x_u8, mean_t, std_t, training=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, model, decay=0.985)
            running_loss += float(loss.detach()) * len(y)
            seen += len(y)
        scheduler.step()

        best_ep_sc = -1.0
        best_ep_cand = None
        for tag_src, cand_m in (("live", model), ("ema", ema_model)):
            w_l, w_y = collect_logits(cand_m, gv_waste_loader, device)
            h_l, h_y = collect_logits(cand_m, gv_hn_loader, device)
            comb_l = torch.cat([w_l, h_l], dim=0)
            comb_y = torch.cat([w_y, h_y], dim=0)
            m_11 = compute_metrics_11cls(comb_l, comb_y, temperature=1.0, waste_only_10cls=False)
            m_10 = compute_metrics_11cls(w_l, w_y, temperature=1.0, waste_only_10cls=True)
            if studio_val_sub_loader is not None:
                sv_l, sv_y = collect_logits(cand_m, studio_val_sub_loader, device)
                m_sv = compute_metrics_11cls(sv_l, sv_y, temperature=1.0, waste_only_10cls=True)
                sv_acc = m_sv["accuracy"]
            else:
                sv_acc = m_10["accuracy"]
            sc = (
                0.30 * m_10["accuracy"]
                + 0.25 * m_11.get("waste_11cls_acc", m_10["accuracy"])
                + 0.25 * m_11.get("bg_rejection_acc", 0.0)
                + 0.20 * sv_acc
            )
            if sc > best_ep_sc:
                best_ep_sc = sc
                best_ep_cand = (tag_src, cand_m, m_11, m_10, sv_acc, sc)

        assert best_ep_cand is not None
        tag_src, cand_m, m_11, m_10, sv_acc, sc = best_ep_cand
        elapsed = time.perf_counter() - ep_t0
        tag = ""
        if sc > best_score and (studio_val_sub_loader is None or sv_acc >= 0.90):
            best_score = sc
            best_epoch = epoch
            best_src = tag_src
            best_state = {k: v.detach().cpu().clone() for k, v in cand_m.state_dict().items()}
            tag = f" *BEST({tag_src})*"
        history.append(
            {
                "epoch": epoch,
                "src": tag_src,
                "train_loss": round(running_loss / max(1, seen), 4),
                "gold_val_waste_10cls_acc": m_10["accuracy"],
                "gold_val_waste_11cls_acc": m_11.get("waste_11cls_acc", 0.0),
                "gold_val_hn_reject_acc": m_11.get("bg_rejection_acc", 0.0),
                "studio_val_sub_acc": sv_acc,
                "score": round(sc, 4),
                "sec": round(elapsed, 1),
            }
        )
        print(
            f"Ep {epoch:02d}/{args.epochs} ({elapsed:.1f}s) [{tag_src}] loss={running_loss/max(1,seen):.4f} | "
            f"ValWaste10={m_10['accuracy']:.4f} ValWaste11={m_11.get('waste_11cls_acc', 0.0):.4f} "
            f"ValHNRej={m_11.get('bg_rejection_acc', 0.0):.4f} Studio={sv_acc:.4f} | sc={sc:.4f}{tag}",
            flush=True,
        )

    # 6. Restore best weights & fit Temperature Scaling T* strictly on Gold Val 11-class combined
    model.load_state_dict(best_state, strict=True)
    w_l, w_y = collect_logits(model, gv_waste_loader, device)
    h_l, h_y = collect_logits(model, gv_hn_loader, device)
    gv_comb_l = torch.cat([w_l, h_l], dim=0)
    gv_comb_y = torch.cat([w_y, h_y], dim=0)

    gv_uncal_11 = compute_metrics_11cls(gv_comb_l, gv_comb_y, temperature=1.0, waste_only_10cls=False)
    opt_temp = fit_temperature(gv_comb_l, gv_comb_y)
    gv_cal_11 = compute_metrics_11cls(gv_comb_l, gv_comb_y, temperature=opt_temp, waste_only_10cls=False)
    gv_cal_waste_10 = compute_metrics_11cls(w_l, w_y, temperature=opt_temp, waste_only_10cls=True)

    gv_hn_fp_m = (
        compute_metrics_11cls(*collect_logits(model, gv_hn_fp_loader, device), temperature=opt_temp)
        if gv_hn_fp_loader
        else None
    )
    gv_hn_patch_m = (
        compute_metrics_11cls(*collect_logits(model, gv_hn_patch_loader, device), temperature=opt_temp)
        if gv_hn_patch_loader
        else None
    )

    # 7. Save checkpoint & verify strict loaders (Tab 1 strictly 10-class)
    best_path = args.out_dir / "best_model.pt"
    metadata = CheckpointMetadata(
        format_version=FORMAT_VERSION,
        model_name=MODEL_ID,
        num_classes=len(CLASS_NAMES_WITH_BACKGROUND),
        class_names=CLASS_NAMES_WITH_BACKGROUND,
        input_size=224,
        normalization={"mean": NORM_MEAN, "std": NORM_STD},
        epoch=max(1, best_epoch),
        metrics={
            "val_loss": gv_cal_11["nll"],
            "val_accuracy": gv_cal_11["accuracy"],
            "val_macro_f1": gv_cal_11["macro_f1"],
            "val_waste_10cls_accuracy": gv_cal_waste_10["accuracy"],
            "val_hn_rejection_accuracy": gv_cal_11.get("bg_rejection_acc", 0.0),
            "val_ece": gv_cal_11["ece"],
        },
        dataset_fingerprint="detection_v16_gold_clean+pure_0box_vn_hn+processed_v2",
        training_config={
            "version": "v16",
            "temperature": opt_temp,
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "best_source": best_src,
            "init_source": init_src,
            "has_background_class": True,
            "background_class_name": BACKGROUND_CLASS_NAME,
            "sampling_mix": "40_field_28_studio_32_pure_hn",
            "label_smoothing": 0.04,
        },
    )
    save_checkpoint(best_path, metadata, best_state, resume_state=None)

    clf = MobileNetClassifier(best_path, device="auto", prefer_onnx=False)
    smoke_img = Image.new("RGB", (64, 64), (180, 180, 180))
    smoke_clf = clf.classify_pil(smoke_img)
    assert clf.has_background_class is True
    assert smoke_clf.class_id in CLASS_NAMES
    assert BACKGROUND_CLASS_NAME not in {cid for cid, _, _ in smoke_clf.top_probabilities}

    pred_wrap = WastePredictor(best_path, device="cpu")
    smoke_pred = pred_wrap.predict_pil(smoke_img, top_k=3)
    assert pred_wrap.has_background_class is True
    assert smoke_pred.top1.class_id in CLASS_NAMES
    print(
        f"Strict load OK (T={clf.temperature}, 11-cls internal, Tab1 strictly 10-cls: "
        f"{smoke_clf.class_id} {smoke_clf.confidence:.3f}, p_bg={smoke_clf.background_probability:.3f})",
        flush=True,
    )

    # 8. Unbiased reporting evaluations (Gold Test, Independent VN HNs, Studio Val/Test, V9 Val 259)
    tw_l, tw_y = collect_logits(model, gt_waste_loader, device)
    th_l, th_y = collect_logits(model, gt_hn_loader, device)
    gt_comb_l = torch.cat([tw_l, th_l], dim=0)
    gt_comb_y = torch.cat([tw_y, th_y], dim=0)
    gt_cal_11 = compute_metrics_11cls(gt_comb_l, gt_comb_y, temperature=opt_temp, waste_only_10cls=False)
    gt_cal_waste_10 = compute_metrics_11cls(tw_l, tw_y, temperature=opt_temp, waste_only_10cls=True)

    indep_hn_m = compute_metrics_11cls(*collect_logits(model, indep_hn_loader, device), temperature=opt_temp) if indep_hn_loader else None
    indep_fp_m = compute_metrics_11cls(*collect_logits(model, indep_hn_fp_loader, device), temperature=opt_temp) if indep_hn_fp_loader else None
    indep_patch_m = compute_metrics_11cls(*collect_logits(model, indep_hn_patch_loader, device), temperature=opt_temp) if indep_hn_patch_loader else None
    v9_val_m = compute_metrics_11cls(*collect_logits(model, v9_val_loader, device), temperature=opt_temp, waste_only_10cls=True) if v9_val_loader else None
    sv_full = compute_metrics_11cls(*collect_logits(model, studio_val_full_loader, device), temperature=opt_temp, waste_only_10cls=True) if studio_val_full_loader else None
    st_full = compute_metrics_11cls(*collect_logits(model, studio_test_loader, device), temperature=opt_temp, waste_only_10cls=True) if studio_test_loader else None

    summary = {
        "checkpoint": str(best_path),
        "version": "v16",
        "num_classes": len(CLASS_NAMES_WITH_BACKGROUND),
        "class_names": list(CLASS_NAMES_WITH_BACKGROUND),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "best_epoch": best_epoch,
        "best_source": best_src,
        "init_source": init_src,
        "optimal_temperature": opt_temp,
        "crop_counts": {
            "train_field_waste": len(tr_field_crops),
            "train_studio_waste": len(studio_train_sub),
            "train_hn_mined_fp": len(tr_hn_fp),
            "train_hn_street_patch": len(tr_hn_patch),
            "gold_val_waste": len(gv_waste_crops),
            "gold_val_hn_fp": len(gv_hn_fp),
            "gold_val_hn_patch": len(gv_hn_patch),
            "gold_test_waste": len(gt_waste_crops),
            "gold_test_hn": len(gt_hn_crops),
            "indep_vn_hn_fp": len(indep_hn_fp),
            "indep_vn_hn_patch": len(indep_hn_patch),
        },
        "gold_val_11cls_uncalibrated": gv_uncal_11,
        "gold_val_11cls_calibrated": gv_cal_11,
        "gold_val_waste_10cls_calibrated": gv_cal_waste_10,
        "gold_val_hn_mined_fp": gv_hn_fp_m,
        "gold_val_hn_street_patch": gv_hn_patch_m,
        "gold_test_11cls_calibrated": gt_cal_11,
        "gold_test_waste_10cls_calibrated": gt_cal_waste_10,
        "indep_vn_hn_calibrated": indep_hn_m,
        "indep_vn_hn_mined_fp": indep_fp_m,
        "indep_vn_hn_street_patch": indep_patch_m,
        "v9_val_463_reporting_only": v9_val_m,
        "studio_val_10cls": sv_full,
        "studio_test_10cls": st_full,
        "history": history,
    }
    (args.out_dir / "v16_classifier_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("=== MOBILENETV3-LARGE V16 (11-CLASS CLEAN) SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "checkpoint": summary["checkpoint"],
                "elapsed_min": summary["elapsed_min"],
                "best_epoch": best_epoch,
                "best_source": best_src,
                "optimal_temperature": opt_temp,
                "gold_val_ece_before_after": [gv_uncal_11["ece"], gv_cal_11["ece"]],
                "gold_val_11cls_acc": gv_cal_11["accuracy"],
                "gold_val_waste_10cls_acc": gv_cal_waste_10["accuracy"],
                "gold_val_hn_reject_acc": gv_cal_11.get("bg_rejection_acc"),
                "gold_val_hn_fp_reject_acc": None if gv_hn_fp_m is None else gv_hn_fp_m.get("bg_rejection_acc"),
                "gold_val_hn_patch_reject_acc": None if gv_hn_patch_m is None else gv_hn_patch_m.get("bg_rejection_acc"),
                "gold_test_waste_10cls_acc": gt_cal_waste_10["accuracy"],
                "gold_test_hn_reject_acc": gt_cal_11.get("bg_rejection_acc"),
                "indep_vn_hn_reject_acc": None if indep_hn_m is None else indep_hn_m.get("bg_rejection_acc"),
                "indep_vn_hn_fp_reject_acc": None if indep_fp_m is None else indep_fp_m.get("bg_rejection_acc"),
                "indep_vn_hn_patch_reject_acc": None if indep_patch_m is None else indep_patch_m.get("bg_rejection_acc"),
                "v9_val_463_acc": None if v9_val_m is None else v9_val_m["accuracy"],
                "studio_val_10cls_acc": None if sv_full is None else sv_full["accuracy"],
                "studio_test_10cls_acc": None if st_full is None else st_full["accuracy"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
