"""Train MobileNetV3-Large V11 fast on RTX 2050: RAM-buffered JPEGs, GPU-vectorized color jitter, bs=32 (no WDDM spillover), EMA, and Temperature Scaling."""

from __future__ import annotations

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
sys.path.insert(0, str(REPO))

from src.app.classifier_service import MobileNetClassifier
from src.data.schema import CLASS_NAMES
from src.detection.checkpoint import (
    FORMAT_VERSION,
    CheckpointMetadata,
    build_model_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from src.detection.coordinates import padded_crop_box
from src.detection.mobilenetv3 import MODEL_ID
from src.detection.types import BoundingBox

V11_ORIG_MANIFEST = REPO / "data" / "detection_v11_balanced" / "manifests" / "v11_original_positives.json"
V9_VAL_IMG_DIR = REPO / "data" / "detection_v9_quality_improved" / "images" / "val"
V9_VAL_LBL_DIR = REPO / "data" / "detection_v9_quality_improved" / "labels" / "val"
LOCKED_TEST_IMG_DIR = REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test"
LOCKED_TEST_LBL_DIR = REPO / "data" / "detection_v8_working_task2_v2_rc" / "labels" / "test"
STUDIO_DIR = REPO / "data" / "processed_v2"
INIT_CKPT = REPO / "artifacts" / "autonomous_v9" / "task5a" / "E5A_5_mobilenetv3_v9_field_calibrated" / "best_model.pt"
FALLBACK_CKPT = REPO / "artifacts" / "official_run" / "best_model.pt"
OUT_DIR = REPO / "artifacts" / "v11_upgrade" / "mobilenetv3_v11"
CROP_CACHE_DIR = REPO / "data" / "detection_v11_balanced" / "field_crops_cache"

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}


def extract_crops_from_pairs(
    pairs: list[tuple[Path, Path]],
    out_dir: Path,
    *,
    pad_ratio: float = 0.16,
    min_box_px: int = 16,
) -> list[tuple[Path, int]]:
    if out_dir.is_dir():
        existing = []
        for cls_name in CLASS_NAMES:
            cdir = out_dir / cls_name
            if cdir.is_dir():
                for f in sorted(cdir.glob("*.jpg")):
                    existing.append((f, CLASS_TO_IDX[cls_name]))
        if existing:
            return existing

    out_dir.mkdir(parents=True, exist_ok=True)
    for cls_name in CLASS_NAMES:
        (out_dir / cls_name).mkdir(parents=True, exist_ok=True)

    rows: list[tuple[Path, int]] = []
    idx = 0
    for img_path, lbl_path in pairs:
        if not img_path.is_file() or not lbl_path.is_file():
            continue
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if not lines:
            continue
        with Image.open(img_path) as opened:
            im = ImageOps.exif_transpose(opened).convert("RGB")
            w, h = im.size
            for box_i, ln in enumerate(lines):
                parts = ln.split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = (float(v) for v in parts[1:5])
                if not (0 <= cls_id < len(CLASS_NAMES)):
                    continue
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
                if max(crop.size) > 384:
                    crop.thumbnail((384, 384), Image.Resampling.LANCZOS)
                cls_name = CLASS_NAMES[cls_id]
                dst = out_dir / cls_name / f"{idx:06d}_{img_path.stem[:20]}_{box_i}.jpg"
                crop.save(dst, format="JPEG", quality=92)
                rows.append((dst, cls_id))
                idx += 1
    return rows


def collect_dir_pairs(img_dir: Path, lbl_dir: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for img in sorted(img_dir.iterdir()):
        if img.is_file() and img.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            lbl = lbl_dir / f"{img.stem}.txt"
            if lbl.is_file():
                pairs.append((img, lbl))
    return pairs


def collect_studio_split(split_dir: Path) -> list[tuple[Path, int]]:
    rows: list[tuple[Path, int]] = []
    for cls_name in CLASS_NAMES:
        cdir = split_dir / cls_name
        if not cdir.is_dir():
            continue
        cls_id = CLASS_TO_IDX[cls_name]
        for p in sorted(cdir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                rows.append((p, cls_id))
    return rows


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


def encode_jpeg_ram(path: Path, max_side: int = 288) -> bytes:
    im = load_rgb_image(path)
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class RamBufferedDataset(Dataset):
    """All samples stored as compact JPEG bytes in RAM (~110 MB total); zero disk I/O during epochs."""

    def __init__(self, entries: list[tuple[bytes, int, bool]], cpu_tf) -> None:
        self.entries = entries
        self.cpu_tf = cpu_tf

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int):
        raw, label, is_field = self.entries[index]
        with Image.open(io.BytesIO(raw)) as opened:
            tensor = self.cpu_tf(opened)
        if is_field and random.random() < 0.14:
            tensor = torch.rot90(tensor, random.choice((1, 3)), dims=(-2, -1))
        return tensor, label


def preload_eval_dataset(samples: list[tuple[Path, int]], eval_tf) -> TensorDataset:
    xs = []
    ys = []
    for path, label in samples:
        xs.append(eval_tf(load_rgb_image(path)))
        ys.append(label)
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
    """Vectorized GPU float conversion + brightness/contrast/saturation jitter + ImageNet normalize."""
    x = x_uint8.to(dtype=torch.float32).div_(255.0)
    if training:
        b = x.shape[0]
        # Random brightness (0.78..1.24)
        bright = torch.empty((b, 1, 1, 1), device=x.device).uniform_(0.78, 1.24)
        x = x * bright
        # Random contrast (0.80..1.22)
        c_mean = x.mean(dim=(2, 3), keepdim=True)
        contrast = torch.empty((b, 1, 1, 1), device=x.device).uniform_(0.80, 1.22)
        x = (x - c_mean) * contrast + c_mean
        # Random saturation (0.82..1.20)
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        sat = torch.empty((b, 1, 1, 1), device=x.device).uniform_(0.82, 1.20)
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


def compute_metrics_from_logits(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> dict:
    scaled = logits / float(temperature)
    probs = torch.softmax(scaled, dim=1).cpu().numpy()
    y_true = labels.cpu().numpy()
    y_pred = probs.argmax(axis=1)
    acc = float((y_pred == y_true).mean())
    per_class_f1 = {}
    f1s = []
    for idx, name in enumerate(CLASS_NAMES):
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
    ece = compute_ece(probs, y_true)
    nll = float(nn.functional.cross_entropy(scaled, labels).item())
    return {
        "n": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "ece": round(ece, 4),
        "nll": round(nll, 4),
        "per_class_f1": per_class_f1,
    }


@torch.inference_mode()
def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits = []
    all_labels = []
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
    for t in np.linspace(0.6, 3.5, 117):
        scaled = logits / float(t)
        nll = float(nn.functional.cross_entropy(scaled, labels).item())
        probs = torch.softmax(scaled, dim=1).cpu().numpy()
        ece = compute_ece(probs, y_np)
        obj = nll + 0.6 * ece
        if obj < best_obj:
            best_obj = obj
            best_t = float(t)
    for t in np.linspace(max(0.3, best_t - 0.1), best_t + 0.1, 81):
        scaled = logits / float(t)
        nll = float(nn.functional.cross_entropy(scaled, labels).item())
        probs = torch.softmax(scaled, dim=1).cpu().numpy()
        ece = compute_ece(probs, y_np)
        obj = nll + 0.6 * ece
        if obj < best_obj:
            best_obj = obj
            best_t = float(t)
    return round(best_t, 4)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.99) -> None:
    for ep, mp in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
    for eb, mb in zip(ema_model.buffers(), model.buffers()):
        eb.data.copy_(mb.data)


def main() -> None:
    t0 = time.perf_counter()
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Training MobileNetV3-Large V11 (GPU-aug + RAM-buffer + bs=32 + EMA) on {device}", flush=True)

    orig_records = json.loads(V11_ORIG_MANIFEST.read_text(encoding="utf-8"))
    train_pairs = [(Path(r["image"]), Path(r["labels"])) for r in orig_records]
    field_train = extract_crops_from_pairs(train_pairs, CROP_CACHE_DIR / "train_v11", pad_ratio=0.18)
    field_val = extract_crops_from_pairs(
        collect_dir_pairs(V9_VAL_IMG_DIR, V9_VAL_LBL_DIR), CROP_CACHE_DIR / "val_v9", pad_ratio=0.10
    )
    field_test = extract_crops_from_pairs(
        collect_dir_pairs(LOCKED_TEST_IMG_DIR, LOCKED_TEST_LBL_DIR), CROP_CACHE_DIR / "test_locked", pad_ratio=0.10
    )
    studio_train_all = collect_studio_split(STUDIO_DIR / "train")
    studio_val = collect_studio_split(STUDIO_DIR / "val")
    studio_test = collect_studio_split(STUDIO_DIR / "test")

    # Buffer all 5,991 field crops + stratified 3,000 studio images in RAM (~100 MB total)
    rng_s = random.Random(42)
    by_cls = collections.defaultdict(list)
    for p, y in studio_train_all:
        by_cls[y].append((p, y))
    studio_train_buf_items = []
    for y in range(len(CLASS_NAMES)):
        items = list(by_cls[y])
        rng_s.shuffle(items)
        studio_train_buf_items.extend(items[:320])

    print(
        f"Buffering {len(field_train)} field crops + {len(studio_train_buf_items)} studio samples to RAM...",
        flush=True,
    )
    ram_entries: list[tuple[bytes, int, bool]] = []
    for p, y in field_train:
        ram_entries.append((p.read_bytes(), y, True))
    for p, y in studio_train_buf_items:
        ram_entries.append((encode_jpeg_ram(p, max_side=288), y, False))
    print(f"RAM buffer ready in {time.perf_counter()-t0:.1f}s ({len(ram_entries)} items)", flush=True)

    cpu_train_tf = v2.Compose([
        v2.ToImage(),
        v2.RandomResizedCrop(224, scale=(0.82, 1.0), ratio=(0.86, 1.16), antialias=True),
        v2.RandomHorizontalFlip(0.5),
    ])
    eval_tf = v2.Compose([
        v2.ToImage(),
        v2.Resize((224, 224), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

    # 72% V11 field crops + 28% studio; boost weak field classes mildly (count^-0.25)
    f_counts = collections.Counter(y for _, y in field_train)
    s_counts = collections.Counter(y for _, y in studio_train_buf_items)
    f_raw = [1.0 / (max(1, f_counts[y]) ** 0.25) for _, y in field_train]
    s_raw = [1.0 / (max(1, s_counts[y]) ** 0.20) for _, y in studio_train_buf_items]
    f_sum, s_sum = sum(f_raw), sum(s_raw)
    weights = [0.72 * (w / f_sum) for w in f_raw] + [0.28 * (w / s_sum) for w in s_raw]

    epoch_samples = 3840  # 120 batches of 32 -> ~20s/epoch on RTX 2050!
    train_ds = RamBufferedDataset(ram_entries, cpu_train_tf)
    sampler = WeightedRandomSampler(weights, num_samples=epoch_samples, replacement=True)
    train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=0, pin_memory=device.type == "cuda")

    field_val_loader = DataLoader(preload_eval_dataset(field_val, eval_tf), batch_size=64, shuffle=False)
    field_test_loader = DataLoader(preload_eval_dataset(field_test, eval_tf), batch_size=64, shuffle=False)
    studio_val_sub = rng_s.sample(studio_val, min(600, len(studio_val)))
    studio_val_sub_loader = DataLoader(preload_eval_dataset(studio_val_sub, eval_tf), batch_size=64, shuffle=False)
    studio_val_full_loader = DataLoader(EvalDiskDataset(studio_val, eval_tf), batch_size=64, shuffle=False, num_workers=0)
    studio_test_loader = DataLoader(EvalDiskDataset(studio_test, eval_tf), batch_size=64, shuffle=False, num_workers=0)

    init_path = INIT_CKPT if INIT_CKPT.is_file() else FALLBACK_CKPT
    loaded = load_checkpoint(init_path, torch.device("cpu"))
    init_temp = float(loaded.metadata.training_config.get("temperature", 1.0))
    model = build_model_from_checkpoint(loaded, device)
    ema_model = copy.deepcopy(model).eval()
    print(f"Loaded warm-start classifier: {init_path.name} (init T={init_temp})", flush=True)

    mean_t = torch.tensor(NORM_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(NORM_STD, device=device).view(1, 3, 1, 1)

    fv_logits0, fv_y = collect_logits(model, field_val_loader, device)
    sv_logits0, sv_y = collect_logits(model, studio_val_sub_loader, device)
    base_fv = compute_metrics_from_logits(fv_logits0, fv_y, temperature=init_temp)
    base_sv = compute_metrics_from_logits(sv_logits0, sv_y, temperature=init_temp)
    print(
        f"Baseline (Ep 0): FieldVal acc={base_fv['accuracy']:.4f} f1={base_fv['macro_f1']:.4f} ece={base_fv['ece']:.4f} | "
        f"StudioValSub acc={base_sv['accuracy']:.4f}",
        flush=True,
    )

    epochs = 16
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("classifier.")]
    head_params = [p for n, p in model.named_parameters() if n.startswith("classifier.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 5.0e-5},
            {"params": head_params, "lr": 2.2e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
    scaler = torch.amp.GradScaler(device=device.type, enabled=device.type == "cuda")

    best_score = 0.50 * base_fv["accuracy"] + 0.30 * base_fv["macro_f1"] + 0.20 * base_sv["accuracy"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    best_tag_src = "init"
    history = [{"epoch": 0, "field_val": base_fv, "studio_val_sub": base_sv, "score": round(best_score, 4)}]

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        if epoch > epochs - 4:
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

        # Evaluate both live model and EMA model, keep whichever generalizes best
        best_ep_sc = -1.0
        best_ep_cand = None
        for tag_src, cand_m in (("live", model), ("ema", ema_model)):
            fv_l, _ = collect_logits(cand_m, field_val_loader, device)
            sv_l, _ = collect_logits(cand_m, studio_val_sub_loader, device)
            fv_m = compute_metrics_from_logits(fv_l, fv_y, temperature=1.0)
            sv_m = compute_metrics_from_logits(sv_l, sv_y, temperature=1.0)
            sc = 0.50 * fv_m["accuracy"] + 0.30 * fv_m["macro_f1"] + 0.20 * sv_m["accuracy"]
            if sc > best_ep_sc:
                best_ep_sc = sc
                best_ep_cand = (tag_src, cand_m, fv_m, sv_m, sc)

        tag_src, cand_m, fv_m, sv_m, score = best_ep_cand
        elapsed = time.perf_counter() - ep_t0
        tag = ""
        if score > best_score and sv_m["accuracy"] >= 0.935:
            best_score = score
            best_epoch = epoch
            best_tag_src = tag_src
            best_state = {k: v.detach().cpu().clone() for k, v in cand_m.state_dict().items()}
            tag = f" *BEST({tag_src})*"
        history.append(
            {
                "epoch": epoch,
                "src": tag_src,
                "train_loss": round(running_loss / max(1, seen), 4),
                "field_val": fv_m,
                "studio_val_sub": sv_m,
                "score": round(score, 4),
                "sec": round(elapsed, 1),
            }
        )
        print(
            f"Ep {epoch:02d}/{epochs} ({elapsed:.1f}s) [{tag_src}] loss={running_loss/max(1,seen):.4f} | "
            f"FieldVal acc={fv_m['accuracy']:.4f} f1={fv_m['macro_f1']:.4f} | "
            f"StudioValSub acc={sv_m['accuracy']:.4f} | score={score:.4f}{tag}",
            flush=True,
        )

    # Restore best state and fit Temperature T* strictly on V9 Val field crops
    model.load_state_dict(best_state, strict=True)
    fv_logits, fv_y = collect_logits(model, field_val_loader, device)
    sv_full_logits, sv_full_y = collect_logits(model, studio_val_full_loader, device)
    opt_temp = fit_temperature(fv_logits, fv_y)

    final_fv = compute_metrics_from_logits(fv_logits, fv_y, temperature=opt_temp)
    final_sv = compute_metrics_from_logits(sv_full_logits, sv_full_y, temperature=opt_temp)

    best_path = OUT_DIR / "best_model.pt"
    metadata = CheckpointMetadata(
        format_version=FORMAT_VERSION,
        model_name=MODEL_ID,
        num_classes=len(CLASS_NAMES),
        class_names=tuple(CLASS_NAMES),
        input_size=224,
        normalization={"mean": NORM_MEAN, "std": NORM_STD},
        epoch=max(1, best_epoch),
        metrics={
            "val_loss": final_fv["nll"],
            "val_accuracy": final_fv["accuracy"],
            "val_macro_f1": final_fv["macro_f1"],
            "studio_val_accuracy": final_sv["accuracy"],
            "field_val_ece": final_fv["ece"],
        },
        dataset_fingerprint="detection_v11_balanced+processed_v2",
        training_config={
            "version": "v11",
            "temperature": opt_temp,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "best_source": best_tag_src,
            "init_checkpoint": str(init_path),
            "field_studio_ratio": "72/28",
            "label_smoothing": 0.03,
        },
    )
    save_checkpoint(best_path, metadata, best_state, resume_state=None)

    clf = MobileNetClassifier(best_path, device="auto", prefer_onnx=False)
    smoke = clf.classify_pil(Image.new("RGB", (64, 64), (180, 180, 180)))
    print(f"MobileNetClassifier strict load OK (T={clf.temperature}, smoke={smoke.class_id} {smoke.confidence:.3f})", flush=True)

    ft_logits, ft_y = collect_logits(model, field_test_loader, device)
    st_logits, st_y = collect_logits(model, studio_test_loader, device)
    final_ft = compute_metrics_from_logits(ft_logits, ft_y, temperature=opt_temp)
    final_st = compute_metrics_from_logits(st_logits, st_y, temperature=opt_temp)

    summary = {
        "checkpoint": str(best_path),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "best_epoch": best_epoch,
        "best_source": best_tag_src,
        "optimal_temperature": opt_temp,
        "baseline_field_val": base_fv,
        "v11_field_val_calibrated": final_fv,
        "v11_studio_val_full_2223": final_sv,
        "v11_locked_test_field_crops": final_ft,
        "v11_studio_test_2223": final_st,
        "history": history,
    }
    (OUT_DIR / "v11_classifier_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== MOBILENETV3 V11 SUMMARY ===", flush=True)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "history"},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
