"""Train 11-class EfficientNetV2-S V17 crop & single-object waste classifier on RTX 2050.

Key upgrades over MobileNetV3-Large V16 (5.4M params, 74.0% ImageNet Top-1):
  1. Backbone: EfficientNetV2-S (21.5M params, 84.2% ImageNet Top-1) at 256x256.
  2. Automatic Poison-Label Filtering: scores raw V16 field crops with both
     MobileNetV3-Official (clean studio) and MobileNetV3-V16, purging blatantly
     mislabeled auto-labels (where consensus assigns <3% to the GT label and >=72%
     to a conflicting class).
  3. Exact per-class balanced sampling (equal weight for all 10 waste classes,
     mixing ~47% clean studio + ~53% noise-filtered field crops + pure street HN).
  4. Field-bridge augmentations, AdamW differential LR, EMA weights, label smoothing,
     and post-hoc temperature scaling saved in canonical CheckpointMetadata format.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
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
    save_checkpoint,
)
from src.detection.coordinates import padded_crop_box
from src.detection.mobilenetv3 import EFFICIENTNET_V2_S_ID, build_model
from src.detection.types import BoundingBox

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES_WITH_BACKGROUND)}
BG_IDX = CLASS_TO_IDX[BACKGROUND_CLASS_NAME]


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        im = ImageOps.exif_transpose(opened)
        if im.mode == "P":
            im = im.convert("RGBA").convert("RGB")
        elif im.mode != "RGB":
            im = im.convert("RGB")
        else:
            im = im.copy()
    return im


def collect_pairs(
    img_dir: Path,
    lbl_dir: Path,
    *,
    exclude_substrings: tuple[str, ...] = (),
    include_prefix: str | None = None,
) -> tuple[list[tuple[Path, Path]], list[Path]]:
    pos: list[tuple[Path, Path]] = []
    hn: list[Path] = []
    for img in sorted(img_dir.iterdir()):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        low = img.stem.lower()
        if include_prefix and not low.startswith(include_prefix):
            continue
        if exclude_substrings and any(sub in low for sub in exclude_substrings):
            continue
        lbl = lbl_dir / f"{img.stem}.txt"
        lines = (
            [ln.strip() for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if lbl.is_file()
            else []
        )
        if lines:
            pos.append((img, lbl))
        else:
            hn.append(img)
    return pos, hn


def extract_crops(
    pairs: list[tuple[Path, Path]],
    out_dir: Path,
    *,
    pad_ratio: float = 0.16,
    min_box_px: int = 28,
    max_side: int = 320,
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
        try:
            im = load_rgb(img_path)
        except Exception:
            continue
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


def extract_hn_patches(
    hn_images: list[Path],
    out_dir: Path,
    *,
    patches_per_img: int = 5,
    max_side: int = 320,
    seed: int = 42,
) -> list[tuple[Path, int]]:
    marker = out_dir / "_done.json"
    if marker.is_file():
        rows = [(p, BG_IDX) for p in sorted(out_dir.glob("*.jpg"))]
        if rows:
            return rows

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows: list[tuple[Path, int]] = []
    idx = 0
    for img_path in hn_images:
        try:
            im = load_rgb(img_path)
        except Exception:
            continue
        w, h = im.size
        for _ in range(patches_per_img):
            scale = rng.uniform(0.15, 0.50)
            aspect = rng.uniform(0.65, 1.50)
            pw = max(64, min(w, int(round(w * scale * (aspect**0.5)))))
            ph = max(64, min(h, int(round(h * scale / (aspect**0.5)))))
            left = rng.randint(0, max(0, w - pw))
            top = rng.randint(0, max(0, h - ph))
            crop = im.crop((left, top, left + pw, top + ph))
            if max(crop.size) > max_side:
                crop.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            dst = out_dir / f"hn_{idx:06d}_{img_path.stem[:20]}.jpg"
            crop.save(dst, format="JPEG", quality=90)
            rows.append((dst, BG_IDX))
            idx += 1
    marker.write_text(json.dumps({"count": len(rows)}), encoding="utf-8")
    return rows


def collect_studio_split(studio_dir: Path, split: str) -> list[tuple[Path, int]]:
    rows: list[tuple[Path, int]] = []
    root = studio_dir / split
    for cls_name in CLASS_NAMES:
        cdir = root / cls_name
        if not cdir.is_dir():
            continue
        cid = CLASS_TO_IDX[cls_name]
        for f in sorted(cdir.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                rows.append((f, cid))
    return rows


class PathImageDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        im = load_rgb(path)
        return self.transform(im), label


@torch.inference_mode()
def filter_poisoned_field_crops(
    field_rows: list[tuple[Path, int]],
    *,
    v16_path: Path,
    official_path: Path,
    device: torch.device,
    cache_file: Path,
    gt_prob_floor: float = 0.03,
    conflict_prob_thr: float = 0.72,
) -> list[tuple[Path, int]]:
    """Drop blatantly mislabeled field crops where clean Studio + V16 consensus strongly rejects GT."""
    if cache_file.is_file():
        kept_set = set(json.loads(cache_file.read_text(encoding="utf-8")).get("kept", []))
        kept = [(p, y) for p, y in field_rows if str(p) in kept_set]
        if kept:
            print(f"[NoiseFilter] Loaded cached clean field list: {len(kept)}/{len(field_rows)} kept", flush=True)
            return kept

    if not (v16_path.is_file() and official_path.is_file()):
        print("[NoiseFilter] Reference checkpoints missing; keeping all field crops.", flush=True)
        return field_rows

    clf_v16 = MobileNetClassifier(v16_path, device=str(device), prefer_onnx=False)
    clf_off = MobileNetClassifier(official_path, device=str(device), prefer_onnx=False)

    tf = v2.Compose([
        v2.Resize((224, 224)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])
    ds = PathImageDataset(field_rows, tf)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    kept: list[tuple[Path, int]] = []
    dropped_per_cls = collections.Counter()
    kept_per_cls = collections.Counter()
    offset = 0
    for imgs, labels in dl:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p_v16 = torch.softmax(clf_v16.model(imgs) / clf_v16.temperature, dim=1)[:, :10]
            p_v16 = p_v16 / torch.clamp(p_v16.sum(dim=1, keepdim=True), min=1e-6)
            p_off = torch.softmax(clf_off.model(imgs) / clf_off.temperature, dim=1)[:, :10]
            p_ens = (0.5 * p_v16 + 0.5 * p_off).float().cpu().numpy()

        for i in range(len(labels)):
            path, y = field_rows[offset + i]
            probs = p_ens[i]
            top_c = int(np.argmax(probs))
            top_p = float(probs[top_c])
            gt_p = float(probs[y])
            if top_c != y and gt_p < gt_prob_floor and top_p >= conflict_prob_thr:
                dropped_per_cls[CLASS_NAMES[y]] += 1
            else:
                kept.append((path, y))
                kept_per_cls[CLASS_NAMES[y]] += 1
        offset += len(labels)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "kept": [str(p) for p, _ in kept],
                "kept_counts": dict(kept_per_cls),
                "dropped_counts": dict(dropped_per_cls),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[NoiseFilter] Kept {len(kept)}/{len(field_rows)} field crops "
        f"(purged {len(field_rows) - len(kept)} blatantly mislabeled: {dict(dropped_per_cls)})",
        flush=True,
    )
    del clf_v16, clf_off
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return kept


@torch.inference_mode()
def evaluate_10cls(
    model: nn.Module,
    rows: list[tuple[Path, int]],
    transform,
    device: torch.device,
    *,
    temperature: float = 1.0,
    batch_size: int = 32,
) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    ds = PathImageDataset(rows, transform)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    all_logits = []
    all_labels = []
    for imgs, labels in dl:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(imgs)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)

    # Conditional 10-class waste prediction
    waste_logits = logits_np[:, :10] / max(1e-4, float(temperature))
    preds = np.argmax(waste_logits, axis=1)
    acc = float((preds == labels_np).mean()) if len(labels_np) else 0.0
    per_cls_f1 = {}
    f1s = []
    for cid, name in enumerate(CLASS_NAMES):
        tp = int(((preds == cid) & (labels_np == cid)).sum())
        fp = int(((preds == cid) & (labels_np != cid)).sum())
        fn = int(((preds != cid) & (labels_np == cid)).sum())
        n = int((labels_np == cid).sum())
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        per_cls_f1[name] = round(f1, 4)
        if n > 0:
            f1s.append(f1)
    macro_f1 = float(sum(f1s) / len(f1s)) if f1s else 0.0
    return {
        "n": int(len(labels_np)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": per_cls_f1,
    }, logits_np, labels_np


def fit_temperature(logits_np: np.ndarray, labels_np: np.ndarray) -> float:
    logits_t = torch.from_numpy(logits_np[:, :10]).float()
    labels_t = torch.from_numpy(labels_np).long()
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)
    ce = nn.CrossEntropyLoss()

    def _closure():
        opt.zero_grad()
        t = torch.exp(log_t).clamp(0.5, 4.0)
        loss = ce(logits_t / t, labels_t)
        loss.backward()
        return loss

    opt.step(_closure)
    return round(float(torch.exp(log_t).clamp(0.5, 4.0).item()), 4)


def update_ema(ema_model: nn.Module, live_model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p_live in zip(ema_model.parameters(), live_model.parameters()):
            p_ema.data.mul_(decay).add_(p_live.data, alpha=1.0 - decay)
        for b_ema, b_live in zip(ema_model.buffers(), live_model.buffers()):
            b_ema.data.copy_(b_live.data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=REPO / "data" / "detection_v16_gold")
    parser.add_argument("--gold-dir", type=Path, default=REPO / "data" / "benchmark_gold_v16")
    parser.add_argument("--studio-dir", type=Path, default=REPO / "data" / "processed_v2")
    parser.add_argument(
        "--crop-cache-dir",
        type=Path,
        default=REPO / "data" / "detection_v16_gold" / "classifier_crops_cache_v17",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "artifacts" / "v17_classifier" / "efficientnetv2_s_v17",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--samples-per-class", type=int, default=700)
    parser.add_argument("--bg-samples-per-epoch", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Training EfficientNetV2-S V17 (11-class, {args.input_size}px) on {device} ===", flush=True)

    # 1. Extract & cache crops
    tr_pos, tr_hn = collect_pairs(
        args.data_dir / "images" / "train",
        args.data_dir / "labels" / "train",
        exclude_substrings=("segcp",),
    )
    discre_val_pos, _ = collect_pairs(
        args.gold_dir / "images" / "val",
        args.gold_dir / "labels" / "val",
        include_prefix="discre_",
    )
    gv_pos, _ = collect_pairs(args.gold_dir / "images" / "val", args.gold_dir / "labels" / "val")
    gt_pos, _ = collect_pairs(args.gold_dir / "images" / "test", args.gold_dir / "labels" / "test")

    cache = args.crop_cache_dir
    tr_field_raw = extract_crops(tr_pos, cache / "train_field_waste", pad_ratio=0.16, min_box_px=28)
    tr_hn_rows = extract_hn_patches(tr_hn, cache / "train_hn_patches", patches_per_img=5)
    discre_val_rows = extract_crops(discre_val_pos, cache / "discre_val_waste", pad_ratio=0.14, min_box_px=16)
    gv_rows = extract_crops(gv_pos, cache / "gold_val_waste", pad_ratio=0.14, min_box_px=20)
    gt_rows = extract_crops(gt_pos, cache / "gold_test_waste", pad_ratio=0.14, min_box_px=20)

    studio_train = collect_studio_split(args.studio_dir, "train")
    studio_val_all = collect_studio_split(args.studio_dir, "val")
    studio_test = collect_studio_split(args.studio_dir, "test")

    # Deterministic balanced 500-image studio val subset for fast per-epoch scoring
    rng_val = random.Random(123)
    studio_val_sub: list[tuple[Path, int]] = []
    by_cls = collections.defaultdict(list)
    for item in studio_val_all:
        by_cls[item[1]].append(item)
    for cid in range(10):
        pool = by_cls[cid]
        studio_val_sub.extend(rng_val.sample(pool, min(50, len(pool))))

    print(
        f"Data counts: studio_train={len(studio_train)}, field_raw={len(tr_field_raw)}, "
        f"hn_patches={len(tr_hn_rows)}, discre_val={len(discre_val_rows)}, "
        f"gold_val={len(gv_rows)}, gold_test={len(gt_rows)}, studio_test={len(studio_test)}",
        flush=True,
    )

    # 2. Automatic poison-label filter on field training crops
    tr_field_clean = filter_poisoned_field_crops(
        tr_field_raw,
        v16_path=REPO / "artifacts" / "v16_recovery" / "mobilenetv3_v16" / "best_model.pt",
        official_path=REPO / "artifacts" / "official_run" / "best_model.pt",
        device=device,
        cache_file=cache / "clean_field_filter.json",
    )

    # 3. Build balanced multi-domain sampling weights (47% studio + 53% clean field per waste class)
    train_samples: list[tuple[Path, int]] = []
    sample_weights: list[float] = []

    studio_counts = collections.Counter(y for _, y in studio_train)
    field_counts = collections.Counter(y for _, y in tr_field_clean)
    studio_quota = 0.47 * args.samples_per_class
    field_quota = 0.53 * args.samples_per_class

    for p, y in studio_train:
        train_samples.append((p, y))
        sample_weights.append(studio_quota / max(1, studio_counts[y]))
    for p, y in tr_field_clean:
        train_samples.append((p, y))
        sample_weights.append(field_quota / max(1, field_counts[y]))
    for p, y in tr_hn_rows:
        train_samples.append((p, y))
        sample_weights.append(args.bg_samples_per_epoch / max(1, len(tr_hn_rows)))

    epoch_total = 10 * args.samples_per_class + args.bg_samples_per_epoch
    print(
        f"Balanced epoch sampling: {epoch_total} samples/epoch "
        f"({args.samples_per_class}/waste class + {args.bg_samples_per_epoch} HN)",
        flush=True,
    )

    train_tf = v2.Compose([
        v2.RandomResizedCrop(args.input_size, scale=(0.58, 1.0), ratio=(0.75, 1.33), antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomRotation(degrees=18),
        v2.ColorJitter(brightness=0.28, contrast=0.28, saturation=0.25, hue=0.05),
        v2.RandomAutocontrast(p=0.20),
        v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.15),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=NORM_MEAN, std=NORM_STD),
        v2.RandomErasing(p=0.18, scale=(0.02, 0.14)),
    ])
    eval_tf = v2.Compose([
        v2.Resize((args.input_size, args.input_size), antialias=True),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

    train_ds = PathImageDataset(train_samples, train_tf)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=epoch_total,
        replacement=True,
    )
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        drop_last=True,
    )

    # 4. Build EfficientNetV2-S (11 classes) + EMA
    model = build_model(EFFICIENTNET_V2_S_ID, num_classes=len(CLASS_NAMES_WITH_BACKGROUND), pretrained=True).to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    head_params = list(model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1.8e-4},
            {"params": head_params, "lr": 1.2e-3},
        ],
        weight_decay=1e-2,
    )
    accum_steps = max(1, int(args.grad_accum))
    steps_per_epoch = max(1, len(train_dl) // accum_steps)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_state = None
    best_epoch = 0
    best_src = "ema"
    history = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, (imgs, labels) in enumerate(train_dl, start=1):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, labels) / float(accum_steps)
            scaler.scale(loss).backward()
            loss_sum += float(loss.item()) * float(accum_steps)
            n_batches += 1
            if step_idx % accum_steps == 0 or step_idx == len(train_dl):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                update_ema(ema_model, model, decay=0.992)

        avg_loss = loss_sum / max(1, n_batches)

        # Evaluate both live & EMA on held-out val sets
        best_ep_sc = -1.0
        best_ep_rec = None
        for src_name, cand_model in (("live", model), ("ema", ema_model)):
            d_m, _, _ = evaluate_10cls(cand_model, discre_val_rows, eval_tf, device)
            g_m, _, _ = evaluate_10cls(cand_model, gv_rows, eval_tf, device)
            s_m, _, _ = evaluate_10cls(cand_model, studio_val_sub, eval_tf, device)
            sc = 0.45 * d_m["macro_f1"] + 0.30 * g_m["macro_f1"] + 0.25 * s_m["macro_f1"]
            if sc > best_ep_sc:
                best_ep_sc = sc
                best_ep_rec = (src_name, cand_model, d_m, g_m, s_m)

        src_name, chosen_model, d_m, g_m, s_m = best_ep_rec
        ep_sec = time.perf_counter() - ep_t0
        rec = {
            "epoch": epoch,
            "src": src_name,
            "train_loss": round(avg_loss, 4),
            "discre_val_acc": d_m["accuracy"],
            "discre_val_f1": d_m["macro_f1"],
            "gold_val_acc": g_m["accuracy"],
            "gold_val_f1": g_m["macro_f1"],
            "studio_val_f1": s_m["macro_f1"],
            "score": round(best_ep_sc, 4),
            "sec": round(ep_sec, 1),
        }
        history.append(rec)
        marker = ""
        if best_ep_sc > best_score:
            best_score = best_ep_sc
            best_epoch = epoch
            best_src = src_name
            best_state = {k: v.detach().cpu().clone() for k, v in chosen_model.state_dict().items()}
            marker = " *BEST*"
            save_checkpoint(
                args.out_dir / "best_model.pt",
                CheckpointMetadata(
                    format_version=FORMAT_VERSION,
                    model_name=EFFICIENTNET_V2_S_ID,
                    num_classes=len(CLASS_NAMES_WITH_BACKGROUND),
                    class_names=CLASS_NAMES_WITH_BACKGROUND,
                    input_size=args.input_size,
                    normalization={"mean": NORM_MEAN, "std": NORM_STD},
                    epoch=best_epoch,
                    metrics={"score": round(best_score, 4)},
                    dataset_fingerprint="v17_effnetv2s_clean_field_studio_hn",
                    training_config={"architecture": EFFICIENTNET_V2_S_ID, "temperature": 1.0, "best_source": best_src},
                ),
                best_state,
            )
        print(
            f"Ep {epoch:02d}/{args.epochs} [{src_name:4s}] loss={avg_loss:.4f} | "
            f"discre_val={d_m['accuracy']:.4f} (F1={d_m['macro_f1']:.4f}) | "
            f"gold_val={g_m['accuracy']:.4f} (F1={g_m['macro_f1']:.4f}) | "
            f"studio_val_F1={s_m['macro_f1']:.4f} | score={best_ep_sc:.4f} ({ep_sec:.1f}s){marker}",
            flush=True,
        )

    assert best_state is not None
    final_model = build_model(EFFICIENTNET_V2_S_ID, num_classes=len(CLASS_NAMES_WITH_BACKGROUND), pretrained=False).to(device)
    final_model.load_state_dict(best_state, strict=True)

    # 5. Post-hoc Temperature Scaling on combined Gold Val + Studio Val
    _, gv_logits, gv_labels = evaluate_10cls(final_model, gv_rows, eval_tf, device)
    _, sv_logits, sv_labels = evaluate_10cls(final_model, studio_val_sub, eval_tf, device)
    opt_temp = fit_temperature(
        np.concatenate([gv_logits, sv_logits], axis=0),
        np.concatenate([gv_labels, sv_labels], axis=0),
    )

    # 6. Final held-out evaluations (Discre Val, Gold Val, Gold Test, Studio Test)
    discre_final, _, _ = evaluate_10cls(final_model, discre_val_rows, eval_tf, device, temperature=opt_temp)
    gv_final, _, _ = evaluate_10cls(final_model, gv_rows, eval_tf, device, temperature=opt_temp)
    gt_final, _, _ = evaluate_10cls(final_model, gt_rows, eval_tf, device, temperature=opt_temp)
    st_final, _, _ = evaluate_10cls(final_model, studio_test, eval_tf, device, temperature=opt_temp)

    best_path = args.out_dir / "best_model.pt"
    meta = CheckpointMetadata(
        format_version=FORMAT_VERSION,
        model_name=EFFICIENTNET_V2_S_ID,
        num_classes=len(CLASS_NAMES_WITH_BACKGROUND),
        class_names=CLASS_NAMES_WITH_BACKGROUND,
        input_size=args.input_size,
        normalization={"mean": NORM_MEAN, "std": NORM_STD},
        epoch=best_epoch,
        metrics={
            "discre_val_acc": discre_final["accuracy"],
            "discre_val_macro_f1": discre_final["macro_f1"],
            "gold_val_acc": gv_final["accuracy"],
            "gold_val_macro_f1": gv_final["macro_f1"],
            "gold_test_acc": gt_final["accuracy"],
            "gold_test_macro_f1": gt_final["macro_f1"],
            "studio_test_acc": st_final["accuracy"],
            "studio_test_macro_f1": st_final["macro_f1"],
        },
        dataset_fingerprint="v17_effnetv2s_clean_field_studio_hn",
        training_config={
            "architecture": EFFICIENTNET_V2_S_ID,
            "temperature": opt_temp,
            "best_source": best_src,
            "epochs": args.epochs,
            "input_size": args.input_size,
        },
    )
    save_checkpoint(best_path, meta, best_state)

    summary = {
        "checkpoint": str(best_path),
        "model_name": EFFICIENTNET_V2_S_ID,
        "input_size": args.input_size,
        "best_epoch": best_epoch,
        "best_source": best_src,
        "optimal_temperature": opt_temp,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "discre_val_10cls": discre_final,
        "gold_val_10cls": gv_final,
        "gold_test_10cls": gt_final,
        "studio_test_10cls": st_final,
        "history": history,
    }
    (args.out_dir / "v17_classifier_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== V17 EfficientNetV2-S FINAL HELD-OUT RESULTS ===", flush=True)
    print(f"  Checkpoint : {best_path} (best_ep={best_epoch}, T*={opt_temp}, elapsed={summary['elapsed_min']}m)", flush=True)
    print(f"  DISCRE VAL : Acc={discre_final['accuracy']:.4f}, Macro-F1={discre_final['macro_f1']:.4f}", flush=True)
    print(f"  GOLD VAL   : Acc={gv_final['accuracy']:.4f}, Macro-F1={gv_final['macro_f1']:.4f}", flush=True)
    print(f"  GOLD TEST  : Acc={gt_final['accuracy']:.4f}, Macro-F1={gt_final['macro_f1']:.4f}", flush=True)
    print(f"  STUDIO TEST: Acc={st_final['accuracy']:.4f}, Macro-F1={st_final['macro_f1']:.4f}", flush=True)
    print("  Gold Test per-class F1:", gt_final["per_class_f1"], flush=True)


if __name__ == "__main__":
    main()
