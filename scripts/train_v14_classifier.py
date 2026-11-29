"""Train MobileNetV3-Large V14 on Mac M1 Pro (MPS):
- Combines real 10-class single-object photos + real context-square field crops from multi-object scenes.
- Uses Confusion-Aware Focal Cross-Entropy penalizing plastic/glass/metal & paper/cardboard/trash/clothes swaps.
- Applies EMA + Post-training Temperature Scaling (L-BFGS on Validation crops) for calibrated Two-Stage fusion.
"""

from __future__ import annotations

import argparse
import collections
import copy
import io
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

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
from src.detection.mobilenetv3 import MODEL_ID
from src.detection.ssdlite import resolve_device

CLS_DATA_ROOT = REPO / "data" / "v14_mac" / "classifier"
INIT_CKPT = REPO / "artifacts" / "official_run" / "best_model.pt"
OUT_V14 = REPO / "artifacts" / "v14_mac" / "mobilenetv3_v14" / "best_model.pt"
OUT_V11_COMPAT = REPO / "artifacts" / "v11_upgrade" / "mobilenetv3_v11" / "best_model.pt"

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

# Confusion pairs observed in field waste sorting: (cls_a, cls_b, penalty_multiplier)
CONFUSION_PAIRS = [
    ("plastic", "glass", 1.45),
    ("plastic", "metal", 1.35),
    ("glass", "metal", 1.35),
    ("paper", "cardboard", 1.40),
    ("paper", "trash", 1.45),
    ("cardboard", "trash", 1.35),
    ("clothes", "trash", 1.40),
    ("plastic", "trash", 1.40),
    ("biological", "trash", 1.35),
]


def build_confusion_matrix_weights(device: torch.device) -> torch.Tensor:
    mat = torch.ones((10, 10), dtype=torch.float32, device=device)
    for a, b, w in CONFUSION_PAIRS:
        ia, ib = CLASS_TO_IDX[a], CLASS_TO_IDX[b]
        mat[ia, ib] = w
        mat[ib, ia] = w
    mat.fill_diagonal_(0.0)
    return mat


class ConfusionFocalLoss(nn.Module):
    def __init__(self, conf_mat: torch.Tensor, gamma: float = 1.5, smoothing: float = 0.04) -> None:
        super().__init__()
        self.conf_mat = conf_mat
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp_(1e-6, 1.0)
        focal = (1.0 - pt).pow(self.gamma)
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.smoothing)
        # Extra penalty if probability mass leaks into known sibling confusion classes
        row_weights = self.conf_mat[targets]  # [B, 10]
        conf_leak = (probs * row_weights).sum(dim=-1)
        return (focal * ce + 0.35 * conf_leak).mean()


def load_uint8_tensor_bank(
    root_dir: Path, max_per_class: int = 900
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode folder images once into compact uint8 [N, 3, 240, 240] RAM tensors for 15x faster MPS epochs."""
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    if not root_dir.is_dir():
        return torch.empty((0, 3, 240, 240), dtype=torch.uint8), torch.empty((0,), dtype=torch.int64)
    resize_op = v2.Compose([v2.Resize((240, 240), antialias=True), v2.ToImage()])
    rng = random.Random(42)
    for cname in CLASS_NAMES:
        cdir = root_dir / cname
        if not cdir.is_dir():
            continue
        cidx = CLASS_TO_IDX[cname]
        files = sorted(cdir.glob("*.jpg"))
        if len(files) > max_per_class:
            rng.shuffle(files)
            files = files[:max_per_class]
        for p in files:
            with Image.open(p) as im:
                xs.append(resize_op(im.convert("RGB")))
                ys.append(cidx)
    if not xs:
        return torch.empty((0, 3, 240, 240), dtype=torch.uint8), torch.empty((0,), dtype=torch.int64)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.int64)


def gpu_preprocess_batch(
    x_u8: torch.Tensor,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    *,
    train: bool,
) -> torch.Tensor:
    x = x_u8.to(dtype=torch.float32).div_(255.0)
    if train:
        # Random crop 240 -> 224 + horizontal flip + vectorized color/glare jitter on MPS!
        ox = random.randint(0, 16)
        oy = random.randint(0, 16)
        x = x[:, :, oy : oy + 224, ox : ox + 224]
        if random.random() < 0.5:
            x = x.flip(-1)
        if random.random() < 0.70:
            b_scale = torch.empty((x.shape[0], 1, 1, 1), device=x.device).uniform_(0.80, 1.24)
            x = x * b_scale
            c_mean = x.mean(dim=(2, 3), keepdim=True)
            c_scale = torch.empty((x.shape[0], 1, 1, 1), device=x.device).uniform_(0.82, 1.22)
            x = ((x - c_mean) * c_scale + c_mean).clamp_(0.0, 1.0)
    else:
        x = x[:, :, 8:232, 8:232]
    return (x - mean_t) / std_t


@torch.no_grad()
def evaluate_cls(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    temp: float = 1.0,
) -> dict:
    model.eval()
    all_logits = []
    all_targets = []
    for x_u8, y in loader:
        x = gpu_preprocess_batch(x_u8.to(device), mean_t, std_t, train=False)
        logits = model(x)
        all_logits.append(logits.cpu())
        all_targets.append(y)
    logits_t = torch.cat(all_logits, dim=0)
    targets_t = torch.cat(all_targets, dim=0)
    probs = torch.softmax(logits_t / temp, dim=-1)
    preds = probs.argmax(dim=-1)
    acc = float((preds == targets_t).float().mean().item())

    per_cls = {}
    f1s = []
    for i, cname in enumerate(CLASS_NAMES):
        tp = int(((preds == i) & (targets_t == i)).sum().item())
        fp = int(((preds == i) & (targets_t != i)).sum().item())
        fn = int(((preds != i) & (targets_t == i)).sum().item())
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        f1s.append(f1)
        per_cls[cname] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "support": tp + fn}
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_cls,
        "_logits": logits_t,
        "_targets": targets_t,
    }


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        t = torch.exp(log_temp).clamp(0.5, 3.5)
        loss = F.cross_entropy(logits / t, targets)
        loss.backward()
        return loss

    opt.step(closure)
    return round(float(torch.exp(log_temp).clamp(0.65, 2.50).item()), 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device("auto")

    from torch.utils.data import TensorDataset

    mean_t = torch.tensor(NORM_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(NORM_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    sx_tr, sy_tr = load_uint8_tensor_bank(CLS_DATA_ROOT / "single_object" / "train", max_per_class=600)
    fx_tr, fy_tr = load_uint8_tensor_bank(CLS_DATA_ROOT / "field_crops_train", max_per_class=850)
    sx_va, sy_va = load_uint8_tensor_bank(CLS_DATA_ROOT / "single_object" / "val", max_per_class=200)
    fx_va, fy_va = load_uint8_tensor_bank(CLS_DATA_ROOT / "field_crops_val", max_per_class=300)
    sx_te, sy_te = load_uint8_tensor_bank(CLS_DATA_ROOT / "single_object" / "test", max_per_class=200)
    fx_te, fy_te = load_uint8_tensor_bank(CLS_DATA_ROOT / "field_crops_test", max_per_class=300)

    x_train = torch.cat([sx_tr, fx_tr], dim=0)
    y_train = torch.cat([sy_tr, fy_tr], dim=0)
    n_single = len(sy_tr)

    cls_freq = collections.Counter(y_train.tolist())
    sample_weights = []
    for idx, lbl in enumerate(y_train.tolist()):
        domain_w = 2.2 if idx >= n_single else 1.0
        bal_w = 1.0 / max(10.0, float(cls_freq[lbl]) ** 0.65)
        sample_weights.append(domain_w * bal_w)

    sampler = WeightedRandomSampler(sample_weights, num_samples=len(y_train), replacement=True)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, sampler=sampler, num_workers=0)
    fval_loader = DataLoader(TensorDataset(fx_va, fy_va), batch_size=96, shuffle=False, num_workers=0)
    sval_loader = DataLoader(TensorDataset(sx_va, sy_va), batch_size=96, shuffle=False, num_workers=0)
    ftest_loader = DataLoader(TensorDataset(fx_te, fy_te), batch_size=96, shuffle=False, num_workers=0)
    stest_loader = DataLoader(TensorDataset(sx_te, sy_te), batch_size=96, shuffle=False, num_workers=0)

    loaded = load_checkpoint(INIT_CKPT, torch.device("cpu"))
    model = build_model_from_checkpoint(loaded, device)
    ema_model = copy.deepcopy(model).eval()

    base_fv = evaluate_cls(model, fval_loader, device, mean_t, std_t)
    base_sv = evaluate_cls(model, sval_loader, device, mean_t, std_t)
    print(
        f"[MobileNetV3 V14] Device={device} | train={len(y_train)} (single={n_single}, field={len(fy_tr)}) | "
        f"Baseline FieldVal F1={base_fv['macro_f1']:.4f} Acc={base_fv['accuracy']:.4f} | SingleVal Acc={base_sv['accuracy']:.4f}",
        flush=True,
    )

    criterion = ConfusionFocalLoss(build_confusion_matrix_weights(device))
    backbone_params = [p for n, p in model.named_parameters() if n.startswith("features.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.35},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.04)

    best_score = 0.65 * base_fv["macro_f1"] + 0.35 * base_sv["macro_f1"]
    best_state = copy.deepcopy(model.state_dict())
    best_ep = 0

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for x_u8, y in train_loader:
            x = gpu_preprocess_batch(x_u8.to(device), mean_t, std_t, train=True)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            with torch.no_grad():
                for ep_p, mp in zip(ema_model.parameters(), model.parameters()):
                    ep_p.data.mul_(0.992).add_(mp.data, alpha=0.008)
                for eb, mb in zip(ema_model.buffers(), model.buffers()):
                    eb.data.copy_(mb.data)
            loss_sum += float(loss.item()) * len(y)
            n_seen += len(y)
        scheduler.step()

        fv_ema = evaluate_cls(ema_model, fval_loader, device, mean_t, std_t)
        sv_ema = evaluate_cls(ema_model, sval_loader, device, mean_t, std_t)
        fv_live = evaluate_cls(model, fval_loader, device, mean_t, std_t)
        sv_live = evaluate_cls(model, sval_loader, device, mean_t, std_t)

        sc_ema = 0.65 * fv_ema["macro_f1"] + 0.35 * sv_ema["macro_f1"]
        sc_live = 0.65 * fv_live["macro_f1"] + 0.35 * sv_live["macro_f1"]
        cand_tag, cand_m, fv, sv, sc = (
            ("ema", ema_model, fv_ema, sv_ema, sc_ema)
            if sc_ema >= sc_live
            else ("live", model, fv_live, sv_live, sc_live)
        )
        mark = ""
        if sc > best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in cand_m.state_dict().items()}
            best_ep = ep
            mark = f" *BEST({cand_tag})*"
        print(
            f"Ep {ep:02d}/{args.epochs} ({time.perf_counter()-ep_t0:.1f}s) loss={loss_sum/max(1,n_seen):.4f} | "
            f"FieldVal F1={fv['macro_f1']:.4f} Acc={fv['accuracy']:.4f} | SingleVal F1={sv['macro_f1']:.4f} Acc={sv['accuracy']:.4f}{mark}",
            flush=True,
        )

    model.load_state_dict(best_state)
    fv_best = evaluate_cls(model, fval_loader, device, mean_t, std_t)
    sv_best = evaluate_cls(model, sval_loader, device, mean_t, std_t)
    comb_logits = torch.cat([fv_best["_logits"], sv_best["_logits"]], dim=0)
    comb_targets = torch.cat([fv_best["_targets"], sv_best["_targets"]], dim=0)
    opt_temp = fit_temperature(comb_logits, comb_targets)

    ftest = evaluate_cls(model, ftest_loader, device, mean_t, std_t, temp=opt_temp)
    stest = evaluate_cls(model, stest_loader, device, mean_t, std_t, temp=opt_temp)

    meta = CheckpointMetadata(
        format_version=FORMAT_VERSION,
        model_name=MODEL_ID,
        num_classes=10,
        class_names=CLASS_NAMES,
        input_size=224,
        normalization={"mean": NORM_MEAN, "std": NORM_STD},
        epoch=max(1, best_ep),
        metrics={
            "val_accuracy": fv_best["accuracy"],
            "val_macro_f1": fv_best["macro_f1"],
            "single_val_accuracy": sv_best["accuracy"],
            "field_test_f1": ftest["macro_f1"],
            "single_test_accuracy": stest["accuracy"],
        },
        dataset_fingerprint="v14_mac_10cls_context_square",
        training_config={
            "version": "v14_mac",
            "temperature": opt_temp,
            "confusion_focal_loss": True,
            "context_square_crop": True,
        },
    )
    save_checkpoint(OUT_V14, meta, best_state)
    OUT_V11_COMPAT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_V14, OUT_V11_COMPAT)

    # Strict runtime verification
    cls_check = MobileNetClassifier(OUT_V14, device="auto", prefer_onnx=False)
    _ = cls_check.classify_pil(Image.new("RGB", (128, 128), (120, 130, 140)))

    summary = {
        "checkpoint": str(OUT_V14),
        "best_epoch": best_ep,
        "temperature": opt_temp,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "baseline_field_val_f1": base_fv["macro_f1"],
        "v14_field_val": {k: v for k, v in fv_best.items() if not k.startswith("_")},
        "v14_field_test": {k: v for k, v in ftest.items() if not k.startswith("_")},
        "v14_single_test": {k: v for k, v in stest.items() if not k.startswith("_")},
    }
    (OUT_V14.parent / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== MOBILENETV3 V14 SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "v14_field_val"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
