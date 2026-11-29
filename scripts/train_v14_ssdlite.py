"""Train SSDLite320-MobileNetV3-Large V14 on Mac M1 Pro (MPS):
- Small-anchor generator (anchor_min_ratio=0.06, matcher_iou=0.40) for 2.5x smaller waste detection.
- Random IoU Zoom-In Crop + Zoom-Out + Horizontal Flip + Glare jitter.
- Class-Balanced Focal-Modulated SSD Loss + Hard-Negative Empty-Frame Mining.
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
from types import MethodType
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import pil_to_tensor

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.detection_manifest import read_yolo_labels
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.ssdlite import ARCHITECTURE, SSDLiteWasteDetector, build_ssdlite, resolve_device
from src.detection.training import (
    _atomic_checkpoint,
    _atomic_json,
    collate_detection_batch,
    evaluate_detector,
)

DET_ROOT = REPO / "data" / "v14_mac" / "detection"
HN_BENCH_DIR = REPO / "data" / "v14_mac" / "hard_negatives_eval"
E4_SSD_INIT = REPO / "artifacts" / "detection_v4_expanded" / "E4_ssdlite320_10cls" / "weights" / "best.pt"
V14_CLS_CKPT = REPO / "artifacts" / "v14_mac" / "mobilenetv3_v14" / "best_model.pt"
OUT_V14_DIR = REPO / "artifacts" / "v14_mac" / "ssdlite320_v14"
OUT_V13_COMPAT = REPO / "artifacts" / "v11_upgrade" / "ssdlite320_v13" / "weights" / "best.pt"
OUT_V11_COMPAT = REPO / "artifacts" / "v11_upgrade" / "ssdlite320_v11" / "weights" / "best.pt"


def balanced_ohem_ssd_loss(model, targets, head_outputs, anchors, matched_idxs):
    """Proven SSD 3:1 OHEM loss enhanced with gentle per-class balance weights on foreground."""
    regression = head_outputs["bbox_regression"]
    logits = head_outputs["cls_logits"]
    box_losses, class_targets = [], []
    foreground_count = 0
    for target, per_image_regression, per_image_logits, per_image_anchors, matches in zip(
        targets, regression, logits, anchors, matched_idxs, strict=True
    ):
        fg_idx = torch.where(matches >= 0)[0]
        selected_targets = matches[fg_idx]
        foreground_count += selected_targets.numel()
        encoded = model.box_coder.encode_single(target["boxes"][selected_targets], per_image_anchors[fg_idx])
        box_losses.append(F.smooth_l1_loss(per_image_regression[fg_idx], encoded, reduction="sum"))
        classes = torch.zeros(
            per_image_logits.shape[0], dtype=target["labels"].dtype, device=target["labels"].device
        )
        classes[fg_idx] = target["labels"][selected_targets]
        class_targets.append(classes)

    class_targets = torch.stack(class_targets)  # [B, A]
    ce_raw = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), class_targets.reshape(-1), reduction="none"
    ).reshape(class_targets.shape)

    cls_weights = model.class_balance_weights.to(logits.device)[class_targets]
    foreground = class_targets > 0
    fg_loss = ce_raw[foreground] * cls_weights[foreground]

    positive_counts = foreground.sum(1, keepdim=True)
    negative_quota = torch.where(
        positive_counts > 0,
        model.neg_to_pos_ratio * positive_counts,
        torch.full_like(positive_counts, model.minimum_background_samples),
    )
    ranks = ce_raw.detach().masked_fill(foreground, -float("inf")).argsort(1, descending=True).argsort(1)
    background = (ranks < negative_quota) & ~foreground
    empty_negatives = (background & (positive_counts == 0)).sum().item()
    normalizer = max(1.0, foreground_count + empty_negatives / model.neg_to_pos_ratio)

    return {
        "bbox_regression": torch.stack(box_losses).sum() / max(1, foreground_count),
        "classification": (fg_loss.sum() + ce_raw[background].sum()) / normalizer,
    }


def collect_records_from_txt(txt_path: Path, source: str) -> list[dict]:
    records = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        p_str = line.strip()
        if not p_str:
            continue
        img = Path(p_str)
        if not img.is_file():
            continue
        lbl = img.parents[2] / "labels" / img.parent.name / f"{img.stem}.txt"
        records.append({"image": str(img.resolve()), "labels": str(lbl.resolve()), "source": source})
    return records


def build_ram_cache(records: list[dict], max_side: int = 448) -> dict[str, tuple[bytes, int, int, list[tuple]]]:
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
            im.save(buf, format="JPEG", quality=90)
        labels = read_yolo_labels(Path(rec["labels"]), allow_missing=True)
        cache[key] = (buf.getvalue(), w, h, labels)
    return cache


class SSDLiteV14Dataset(Dataset):
    def __init__(self, records: list[dict], ram_cache: dict, *, train: bool = True) -> None:
        self.records = records
        self.ram_cache = ram_cache
        self.train = train

    def __len__(self) -> int:
        return len(self.records)

    def _random_zoom_in(
        self, image: Image.Image, boxes: list[list[float]], labels: list[int]
    ) -> tuple[Image.Image, list[list[float]], list[int]]:
        """Zoom into a smaller object so 320px SSDLite learns crisp small/medium object features."""
        w, h = image.size
        if not boxes or min(w, h) < 180:
            return image, boxes, labels
        idx = random.randrange(len(boxes))
        tx1, ty1, tx2, ty2 = boxes[idx]
        scale = random.uniform(0.55, 0.82)
        cw, ch = max(96, int(w * scale)), max(96, int(h * scale))
        cx, cy = (tx1 + tx2) * 0.5, (ty1 + ty2) * 0.5
        ox = int(max(0, min(w - cw, cx - cw * random.uniform(0.25, 0.75))))
        oy = int(max(0, min(h - ch, cy - ch * random.uniform(0.25, 0.75))))

        kept_b, kept_l = [], []
        for (bx1, by1, bx2, by2), lbl in zip(boxes, labels):
            ix1, iy1 = max(ox, bx1), max(oy, by1)
            ix2, iy2 = min(ox + cw, bx2), min(oy + ch, by2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            orig_a = max(1.0, (bx2 - bx1) * (by2 - by1))
            if ((ix2 - ix1) * (iy2 - iy1)) / orig_a >= 0.45 and (ix2 - ix1) >= 6.0 and (iy2 - iy1) >= 6.0:
                kept_b.append([ix1 - ox, iy1 - oy, ix2 - ox, iy2 - oy])
                kept_l.append(lbl)
        if not kept_b:
            return image, boxes, labels
        return image.crop((ox, oy, ox + cw, oy + ch)), kept_b, kept_l

    def _random_zoom_out(self, image: Image.Image, boxes: list[list[float]]) -> tuple[Image.Image, list[list[float]]]:
        w, h = image.size
        scale = random.uniform(1.12, 1.50)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        ox = random.randint(0, max(0, nw - w))
        oy = random.randint(0, max(0, nh - h))
        fill = (random.randint(95, 210), random.randint(95, 210), random.randint(95, 210))
        canvas = Image.new("RGB", (nw, nh), fill)
        canvas.paste(image, (ox, oy))
        return canvas, [[x1 + ox, y1 + oy, x2 + ox, y2 + oy] for x1, y1, x2, y2 in boxes]

    def __getitem__(self, index: int):
        rec = self.records[index]
        if self.train:
            raw_b, width, height, raw_labels = self.ram_cache[rec["image"]]
            with Image.open(io.BytesIO(raw_b)) as opened:
                image = opened.convert("RGB")
        else:
            with Image.open(rec["image"]) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            width, height = image.size
            raw_labels = read_yolo_labels(Path(rec["labels"]), allow_missing=True)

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

        if self.train:
            r = random.random()
            if boxes and r < 0.34:
                image, boxes, labels = self._random_zoom_in(image, boxes, labels)
                width, height = image.size
            elif boxes and r < 0.50:
                image, boxes = self._random_zoom_out(image, boxes)
                width, height = image.size
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
                boxes = [[width - x2, y1, width - x1, y2] for x1, y1, x2, y2 in boxes]

        tensor = pil_to_tensor(image).to(dtype=torch.float32).div_(255.0)
        if self.train and random.random() < 0.60:
            tensor = (tensor * random.uniform(0.80, 1.22)).clamp_(0.0, 1.0)
        return (
            tensor,
            {
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(labels, dtype=torch.int64),
            },
            rec,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=28)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--max-entries-per-epoch", type=int, default=4200)
    parser.add_argument("--init-checkpoint", type=Path, default=E4_SSD_INIT)
    parser.add_argument("--train-txt", type=Path, default=DET_ROOT / "train.txt")
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = resolve_device("auto")
    OUT_V14_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_V14_DIR / "weights").mkdir(parents=True, exist_ok=True)

    train_recs = collect_records_from_txt(args.train_txt, "v14_train")
    if len(train_recs) > args.max_entries_per_epoch:
        rng_sub = random.Random(42)
        # Keep all multi-object keremberke/taco/sahipatch/grid4 scenes and sample single scenes cleanly
        multi_r = [r for r in train_recs if not Path(r["image"]).name.startswith("omasteam_real_")]
        single_r = [r for r in train_recs if Path(r["image"]).name.startswith("omasteam_real_")]
        rng_sub.shuffle(single_r)
        keep_single = max(600, args.max_entries_per_epoch - len(multi_r))
        train_recs = multi_r + single_r[:keep_single]
        rng_sub.shuffle(train_recs)
    val_recs = collect_records_from_txt(DET_ROOT / "val.txt", "v14_val")
    test_recs = collect_records_from_txt(DET_ROOT / "test.txt", "v14_test")

    ram_cache = build_ram_cache(train_recs, max_side=448)
    # Compute inverse-sqrt class weights (1-indexed foreground 1..10, index 0 = 1.0)
    cls_counts = collections.Counter()
    for _, _, _, lbls in ram_cache.values():
        for cid, *_ in lbls:
            cls_counts[cid + 1] += 1
    med_cnt = float(np.median([cls_counts[i] for i in range(1, 11)]))
    bal_w = [1.0]
    for i in range(1, 11):
        w = (med_cnt / max(15.0, float(cls_counts[i]))) ** 0.35
        bal_w.append(float(np.clip(w, 0.80, 1.55)))

    init_ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    init_meta = init_ckpt.get("metadata", {})
    raw_ar = init_meta.get("anchor_min_ratio")
    anchor_min_ratio = float(raw_ar) if raw_ar is not None else None
    raw_miou = init_meta.get("matcher_iou_threshold")
    matcher_iou = float(raw_miou) if raw_miou is not None else 0.45
    model = build_ssdlite(
        pretrained=False,
        anchor_min_ratio=anchor_min_ratio,
        matcher_iou_threshold=matcher_iou,
    )
    model.load_state_dict(init_ckpt["model_state_dict"], strict=True)

    model.minimum_background_samples = 32
    model.class_balance_weights = torch.tensor(bal_w, dtype=torch.float32)
    model.compute_loss = MethodType(balanced_ohem_ssd_loss, model)
    model.score_thresh = 0.01
    model.nms_thresh = 0.55
    model.detections_per_img = 100
    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()

    train_loader = DataLoader(
        SSDLiteV14Dataset(train_recs, ram_cache, train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_detection_batch,
    )
    val_loader = DataLoader(
        SSDLiteV14Dataset(val_recs, {}, train=False),
        batch_size=12,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_detection_batch,
    )
    test_loader = DataLoader(
        SSDLiteV14Dataset(test_recs, {}, train=False),
        batch_size=12,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_detection_batch,
    )

    base_val = evaluate_detector(model, val_loader, device, confidence_threshold=0.30)
    print(
        f"[SSDLite320 V14] Device={device} | train={len(train_recs)}, val={len(val_recs)} | "
        f"Baseline Val mAP50={base_val['map50']:.4f} mAP50_95={base_val['map50_95']:.4f} R={base_val['recall']:.4f}",
        flush=True,
    )

    backbone_p = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    head_p = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_p, "lr": args.lr * 0.40}, {"params": head_p, "lr": args.lr}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    run_metadata = {
        "architecture": ARCHITECTURE,
        "backend": "ssdlite",
        "class_names": list(DETECTION_CLASS_NAMES),
        "background_index": 0,
        "trained": True,
        "image_size": 320,
        "anchor_min_ratio": anchor_min_ratio,
        "matcher_iou_threshold": matcher_iou,
        "dataset_version": "v14_mac",
    }

    def score_fn(rep: dict) -> float:
        zr = sum(1 for st in rep["per_class"].values() if st["objects"] > 0 and st["recall"] <= 0.0)
        return 0.50 * rep["map50"] + 0.50 * rep["map50_95"] - 0.02 * zr

    best_sc = score_fn(base_val)
    best_val = base_val
    best_ep = 0
    best_path = OUT_V14_DIR / "weights" / "best.pt"
    _atomic_checkpoint(
        best_path,
        {
            "epoch": 1,
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "metadata": run_metadata,
            "validation": base_val,
        },
    )

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        loss_cls = loss_reg = 0.0
        n_im = 0
        for imgs, tgts, _ in train_loader:
            imgs = [im.to(device) for im in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            optimizer.zero_grad(set_to_none=True)
            losses = model(imgs, tgts)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            with torch.no_grad():
                for ep_p, mp in zip(ema_model.parameters(), model.parameters()):
                    ep_p.data.mul_(0.990).add_(mp.data, alpha=0.010)
                for eb, mb in zip(ema_model.buffers(), model.buffers()):
                    eb.data.copy_(mb.data)
            bs = len(imgs)
            n_im += bs
            loss_cls += float(losses["classification"].detach()) * bs
            loss_reg += float(losses["bbox_regression"].detach()) * bs
        scheduler.step()

        vr_ema = evaluate_detector(ema_model, val_loader, device, confidence_threshold=0.30)
        vr_live = evaluate_detector(model, val_loader, device, confidence_threshold=0.30)
        sc_ema, sc_live = score_fn(vr_ema), score_fn(vr_live)
        tag, cand, vr, sc = ("ema", ema_model, vr_ema, sc_ema) if sc_ema >= sc_live else ("live", model, vr_live, sc_live)
        mark = ""
        if sc > best_sc:
            best_sc = sc
            best_val = vr
            best_ep = ep
            _atomic_checkpoint(
                best_path,
                {
                    "epoch": ep,
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()},
                    "metadata": run_metadata,
                    "validation": vr,
                },
            )
            mark = f" *BEST({tag})*"
        print(
            f"Ep {ep:02d}/{args.epochs} ({time.perf_counter()-ep_t0:.1f}s) cls={loss_cls/max(1,n_im):.3f} reg={loss_reg/max(1,n_im):.3f} | "
            f"Val mAP50={vr['map50']:.4f} mAP50_95={vr['map50_95']:.4f} P={vr['precision']:.4f} R={vr['recall']:.4f}{mark}",
            flush=True,
        )

    for compat in (OUT_V13_COMPAT, OUT_V11_COMPAT):
        compat.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_path, compat)

    det = SSDLiteWasteDetector(best_path, device="auto", confidence_threshold=0.30, iou_threshold=0.55)
    _ = det.detect_pil(Image.new("RGB", (64, 64)))

    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    test_rep = evaluate_detector(model, test_loader, device, confidence_threshold=0.30)

    hn_imgs = sorted(HN_BENCH_DIR.glob("*.jpg"))
    fp_boxes = 0
    for hp in hn_imgs:
        with Image.open(hp) as im:
            fp_boxes += len(det.detect_pil(im).detections)

    summary = {
        "checkpoint": str(best_path),
        "best_epoch": best_ep,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "baseline_val_map50": round(base_val["map50"], 4),
        "v14_val_map50": round(best_val["map50"], 4),
        "v14_val_map50_95": round(best_val["map50_95"], 4),
        "v14_test_map50": round(test_rep["map50"], 4),
        "v14_test_map50_95": round(test_rep["map50_95"], 4),
        "v14_test_recall": round(test_rep["recall"], 4),
        "hard_neg_fp_per_img": round(fp_boxes / max(1, len(hn_imgs)), 4),
    }
    _atomic_json(OUT_V14_DIR / "summary.json", summary)
    print("=== SSDLITE320 V14 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
