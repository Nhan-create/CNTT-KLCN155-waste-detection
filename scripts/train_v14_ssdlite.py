"""Train SSDLite512-MobileNetV3-Large V14 on leak-free detection_v14_clean.

Key upgrades over SSDLite320 V11/V13:
1. Native 512x512 resolution (32x32 finest grid, 8,190 anchors vs 3,234 at 320px; ~50ms GPU).
2. Data-matched geometric anchor scales [0.038, 0.095, 0.195, 0.36, 0.58, 0.80, 0.96] eliminating
   the 0.07->0.246 small/medium object dead zone.
3. Hybrid Smooth-L1 + CIoU box regression loss for tighter boxes and higher mAP@50:95.
4. Focal-modulated classification loss with FG label smoothing (0.03), gentle inverse-frequency
   class weights, stronger OHEM (4:1), and per-image hard-negative floor (>=24 on positive frames,
   48 on empty hard-negative frames).
5. Modern SSD augmentations: 2x2 Mosaic + SSD Random IoU Crop + ZoomOut + color jitter, followed
   by Stage-2 clean polish (Mosaic OFF, frozen BN, lower LR).
"""

from __future__ import annotations

import argparse
import collections
import copy
import io
import json
import math
import random
import sys
import time
from pathlib import Path
from types import MethodType

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import complete_box_iou_loss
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
    evaluate_detector,
)

V14_TRAIN_TXT = REPO / "data" / "detection_v14_clean" / "train_v14.txt"
V9_VAL_IMG_DIR = REPO / "data" / "detection_v9_quality_improved" / "images" / "val"
V9_VAL_LBL_DIR = REPO / "data" / "detection_v9_quality_improved" / "labels" / "val"
LOCKED_TEST_IMG_DIR = REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test"
LOCKED_TEST_LBL_DIR = REPO / "data" / "detection_v8_working_task2_v2_rc" / "labels" / "test"
HARD_NEG_DIR = REPO / "data" / "benchmarks" / "independent_v4g"
V11_INIT_PATH = REPO / "artifacts" / "v11_upgrade" / "ssdlite320_v11" / "weights" / "best.pt"
OUT_DIR = REPO / "artifacts" / "v11_upgrade" / "ssdlite512_v14"

DEFAULT_V14_SCALES = [0.038, 0.095, 0.195, 0.36, 0.58, 0.80, 0.96]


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
                "parsed_labels": objs,
            }
        )
    return records


def resolve_yolo_yaml(yaml_path: Path) -> tuple[Path, Path, Path, Path, str]:
    import yaml

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    train_img = root / cfg["train"]
    val_img = root / cfg["val"]
    train_lbl = root / "labels" / train_img.name
    val_lbl = root / "labels" / val_img.name
    return train_img, train_lbl, val_img, val_lbl, root.name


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
        objs = read_yolo_labels(lbl)
        records.append(
            {
                "image": str(img.resolve()),
                "labels": str(lbl.resolve()),
                "source": source,
                "object_count": len(objs),
                "parsed_labels": objs,
            }
        )
    return records


def build_ram_cache(
    records: list[dict], max_side: int = 544
) -> dict[str, tuple[bytes, int, int, list[tuple]]]:
    """Encode each unique image once into <=544px JPEG bytes + parsed YOLO labels."""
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
        labels = rec.get("parsed_labels")
        if labels is None:
            labels = read_yolo_labels(Path(rec["labels"]))
        cache[key] = (buf.getvalue(), w, h, labels)
    return cache


def compute_class_weights(
    records: list[dict],
    ram_cache: dict[str, tuple[bytes, int, int, list[tuple]]] | None,
    *,
    num_classes: int = 10,
    power: float = 0.25,
    min_w: float = 0.85,
    max_w: float = 1.35,
) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for rec in records:
        if ram_cache is not None:
            _, _, _, labels = ram_cache[rec["image"]]
        else:
            labels = rec.get("parsed_labels") or read_yolo_labels(Path(rec["labels"]))
        for cls_id, *_ in labels:
            if 0 <= cls_id < num_classes:
                counts[cls_id] += 1.0
    counts = np.maximum(counts, 1.0)
    inv = (counts.mean() / counts) ** power
    inv = np.clip(inv, min_w, max_w)
    inv = inv / inv.mean()
    # Index 0 is background (weight = 1.0)
    weights = np.ones(num_classes + 1, dtype=np.float32)
    weights[1:] = inv.astype(np.float32)
    return torch.tensor(weights, dtype=torch.float32)


def _box_iou_np(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    area_b = np.maximum(1e-6, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return inter / (area_a + area_b - inter + 1e-6)


class SSDLiteV14TrainDataset(Dataset):
    """RAM- or disk-backed dataset with 2x2 Mosaic, SSD Random IoU Crop, ZoomOut, and Flip."""

    def __init__(
        self,
        records: list[dict],
        ram_cache: dict[str, tuple[bytes, int, int, list[tuple]]] | None,
        *,
        image_size: int = 512,
        mosaic_prob: float = 0.35,
        crop_prob: float = 0.35,
        zoom_out_prob: float = 0.15,
    ) -> None:
        self.records = records
        self.ram_cache = ram_cache
        self.image_size = int(image_size)
        self.max_side = max(544, self.image_size + 32)
        self.mosaic_prob = float(mosaic_prob)
        self.crop_prob = float(crop_prob)
        self.zoom_out_prob = float(zoom_out_prob)
        if ram_cache is not None:
            self.positive_indices = [
                i for i, r in enumerate(records) if len(ram_cache[r["image"]][3]) > 0
            ]
        else:
            self.positive_indices = [
                i for i, r in enumerate(records) if len(r.get("parsed_labels", ())) > 0
            ]

    def __len__(self) -> int:
        return len(self.records)

    def _has_objects(self, index: int) -> bool:
        rec = self.records[index]
        if self.ram_cache is not None:
            return len(self.ram_cache[rec["image"]][3]) > 0
        return len(rec.get("parsed_labels", ())) > 0

    def _load_item(self, index: int) -> tuple[Image.Image, list[list[float]], list[int]]:
        record = self.records[index]
        if self.ram_cache is not None:
            raw_bytes, width, height, raw_labels = self.ram_cache[record["image"]]
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                image = opened.convert("RGB")
        else:
            with Image.open(record["image"]) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
                if max(image.size) > self.max_side:
                    image.thumbnail((self.max_side, self.max_side), Image.Resampling.BILINEAR)
            width, height = image.size
            raw_labels = record.get("parsed_labels", ())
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
        return image, boxes, labels

    def _apply_mosaic(self, first_index: int) -> tuple[Image.Image, list[list[float]], list[int]]:
        s = self.image_size
        cx = random.randint(int(s * 0.35), int(s * 0.65))
        cy = random.randint(int(s * 0.35), int(s * 0.65))
        fill = (random.randint(95, 165), random.randint(95, 165), random.randint(95, 165))
        canvas = Image.new("RGB", (s, s), fill)
        quads = [
            (0, 0, cx, cy),
            (cx, 0, s, cy),
            (0, cy, cx, s),
            (cx, cy, s, s),
        ]
        chosen = [first_index] + [random.choice(self.positive_indices) for _ in range(3)]
        out_boxes: list[list[float]] = []
        out_labels: list[int] = []

        for idx, (qx1, qy1, qx2, qy2) in zip(chosen, quads, strict=True):
            im, boxes, labels = self._load_item(idx)
            qw, qh = qx2 - qx1, qy2 - qy1
            iw, ih = im.size
            # Scale image to fit cleanly inside quadrant with slight zoom variation
            scale = min(qw / max(1, iw), qh / max(1, ih)) * random.uniform(0.95, 1.25)
            nw = max(16, int(round(iw * scale)))
            nh = max(16, int(round(ih * scale)))
            resized = im.resize((nw, nh), Image.Resampling.BILINEAR)

            # Random crop if resized exceeds quadrant, else center/jitter inside quadrant
            if nw > qw:
                sx = random.randint(0, nw - qw)
                dx = qx1
                cw = qw
            else:
                sx = 0
                dx = qx1 + random.randint(0, qw - nw)
                cw = nw
            if nh > qh:
                sy = random.randint(0, nh - qh)
                dy = qy1
                ch = qh
            else:
                sy = 0
                dy = qy1 + random.randint(0, qh - nh)
                ch = nh

            patch = resized.crop((sx, sy, sx + cw, sy + ch))
            canvas.paste(patch, (dx, dy))

            rx = nw / max(1.0, float(iw))
            ry = nh / max(1.0, float(ih))
            for box, lbl in zip(boxes, labels, strict=True):
                bx1 = box[0] * rx - sx + dx
                by1 = box[1] * ry - sy + dy
                bx2 = box[2] * rx - sx + dx
                by2 = box[3] * ry - sy + dy
                orig_area = max(1.0, (bx2 - bx1) * (by2 - by1))
                cx1 = max(float(qx1), bx1)
                cy1 = max(float(qy1), by1)
                cx2 = min(float(qx2), bx2)
                cy2 = min(float(qy2), by2)
                cw_b = cx2 - cx1
                ch_b = cy2 - cy1
                if cw_b >= 4.0 and ch_b >= 4.0 and (cw_b * ch_b) / orig_area >= 0.25:
                    out_boxes.append([cx1, cy1, cx2, cy2])
                    out_labels.append(lbl)
        return canvas, out_boxes, out_labels

    def _apply_ssd_crop(
        self, image: Image.Image, boxes: list[list[float]], labels: list[int]
    ) -> tuple[Image.Image, list[list[float]], list[int]]:
        if not boxes:
            return image, boxes, labels
        w, h = image.size
        boxes_np = np.asarray(boxes, dtype=np.float32)
        min_iou = random.choice((0.1, 0.3, 0.5, 0.7))
        for _ in range(18):
            scale = random.uniform(0.45, 0.95)
            aspect = random.uniform(0.68, 1.48)
            cw = int(round(w * scale * math.sqrt(aspect)))
            ch = int(round(h * scale / math.sqrt(aspect)))
            cw = max(32, min(w, cw))
            ch = max(32, min(h, ch))
            left = random.randint(0, w - cw)
            top = random.randint(0, h - ch)
            rect = np.array([left, top, left + cw, top + ch], dtype=np.float32)
            ious = _box_iou_np(rect, boxes_np)
            if ious.max() < min_iou:
                continue
            centers_x = 0.5 * (boxes_np[:, 0] + boxes_np[:, 2])
            centers_y = 0.5 * (boxes_np[:, 1] + boxes_np[:, 3])
            keep = (
                (centers_x >= left)
                & (centers_x <= left + cw)
                & (centers_y >= top)
                & (centers_y <= top + ch)
            )
            if not np.any(keep):
                continue
            new_boxes: list[list[float]] = []
            new_labels: list[int] = []
            for idx in np.where(keep)[0]:
                bx1, by1, bx2, by2 = boxes[int(idx)]
                orig_area = max(1.0, (bx2 - bx1) * (by2 - by1))
                nx1 = max(0.0, bx1 - left)
                ny1 = max(0.0, by1 - top)
                nx2 = min(float(cw), bx2 - left)
                ny2 = min(float(ch), by2 - top)
                if (nx2 - nx1) >= 4.0 and (ny2 - ny1) >= 4.0 and ((nx2 - nx1) * (ny2 - ny1)) / orig_area >= 0.35:
                    new_boxes.append([nx1, ny1, nx2, ny2])
                    new_labels.append(labels[int(idx)])
            if new_boxes:
                return image.crop((left, top, left + cw, top + ch)), new_boxes, new_labels
        return image, boxes, labels

    def _apply_zoom_out(
        self, image: Image.Image, boxes: list[list[float]]
    ) -> tuple[Image.Image, list[list[float]]]:
        w, h = image.size
        scale = random.uniform(1.15, 1.75)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        ox = random.randint(0, max(0, nw - w))
        oy = random.randint(0, max(0, nh - h))
        fill = (random.randint(95, 195), random.randint(95, 195), random.randint(95, 195))
        canvas = Image.new("RGB", (nw, nh), fill)
        canvas.paste(image, (ox, oy))
        shifted = [[x1 + ox, y1 + oy, x2 + ox, y2 + oy] for x1, y1, x2, y2 in boxes]
        return canvas, shifted

    def __getitem__(self, index: int):
        record = self.records[index]
        has_objects = self._has_objects(index)

        # Keep pure empty hard-negative frames clean so OHEM suppresses real backgrounds
        if has_objects and self.mosaic_prob > 0.0 and random.random() < self.mosaic_prob:
            image, boxes, labels = self._apply_mosaic(index)
        else:
            image, boxes, labels = self._load_item(index)
            if boxes:
                r = random.random()
                if r < self.crop_prob:
                    image, boxes, labels = self._apply_ssd_crop(image, boxes, labels)
                elif r < self.crop_prob + self.zoom_out_prob:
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
            {
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(labels, dtype=torch.int64),
            },
            record,
        )


def ssd_loss_v14(model, targets, head_outputs, anchors, matched_idxs):
    """Upgraded SSD loss: Smooth-L1 + CIoU regression, Focal-OHEM + FG label smoothing + min-neg floor."""
    regression = head_outputs["bbox_regression"]
    logits = head_outputs["cls_logits"]
    img_size = float(getattr(model, "v14_image_size", 512.0))
    l1_weight = float(getattr(model, "v14_l1_weight", 0.65))
    ciou_weight = float(getattr(model, "v14_ciou_weight", 1.50))
    focal_gamma = float(getattr(model, "v14_focal_gamma", 0.75))
    label_smoothing = float(getattr(model, "v14_label_smoothing", 0.03))
    min_neg_pos = int(getattr(model, "v14_min_neg_per_pos_image", 24))
    min_bg_empty = int(getattr(model, "minimum_background_samples", 48))
    cls_weights = getattr(model, "v14_class_weights", None)
    if cls_weights is not None and cls_weights.device != logits.device:
        cls_weights = cls_weights.to(logits.device)
        model.v14_class_weights = cls_weights

    box_losses = []
    class_targets = []
    foreground_count = 0

    for target, per_reg, per_logits, per_anchors, matches in zip(
        targets, regression, logits, anchors, matched_idxs, strict=True
    ):
        fg = torch.where(matches >= 0)[0]
        sel_t = matches[fg]
        foreground_count += sel_t.numel()
        if sel_t.numel() > 0:
            gt_boxes = target["boxes"][sel_t].float()
            fg_anchors = per_anchors[fg].float()
            fg_reg = per_reg[fg].float()

            encoded = model.box_coder.encode_single(gt_boxes, fg_anchors)
            l1 = F.smooth_l1_loss(fg_reg, encoded, reduction="sum")

            pred_raw = model.box_coder.decode_single(fg_reg.clamp(-10.0, 10.0), fg_anchors)
            px1 = pred_raw[:, 0].clamp(0.0, img_size)
            py1 = pred_raw[:, 1].clamp(0.0, img_size)
            px2 = pred_raw[:, 2].clamp(0.0, img_size).maximum(px1 + 1e-2)
            py2 = pred_raw[:, 3].clamp(0.0, img_size).maximum(py1 + 1e-2)
            pred_boxes = torch.stack((px1, py1, px2, py2), dim=1)
            ciou = complete_box_iou_loss(pred_boxes, gt_boxes, reduction="sum")
            ciou = torch.nan_to_num(ciou, nan=0.0, posinf=2.0 * sel_t.numel(), neginf=0.0)
            box_losses.append(l1_weight * l1 + ciou_weight * ciou)
        else:
            box_losses.append(per_reg.float().sum() * 0.0)

        classes = torch.zeros(
            per_logits.shape[0], dtype=target["labels"].dtype, device=target["labels"].device
        )
        classes[fg] = target["labels"][sel_t]
        class_targets.append(classes)

    class_targets = torch.stack(class_targets)  # [B, A]
    logits_f32 = logits.float()
    log_probs = F.log_softmax(logits_f32, dim=-1)
    probs = log_probs.exp()
    nll = -log_probs.gather(-1, class_targets.unsqueeze(-1)).squeeze(-1)
    pt = probs.gather(-1, class_targets.unsqueeze(-1)).squeeze(-1).clamp(1e-5, 1.0 - 1e-5)

    foreground = class_targets > 0
    if label_smoothing > 0.0:
        smooth_ce = (1.0 - label_smoothing) * nll + label_smoothing * (-log_probs.mean(dim=-1))
        base_loss = torch.where(foreground, smooth_ce, nll)
    else:
        base_loss = nll

    focal_mod = (1.0 - pt).pow(focal_gamma) if focal_gamma > 0.0 else 1.0
    weighted_loss = base_loss * focal_mod
    if cls_weights is not None:
        weighted_loss = weighted_loss * cls_weights[class_targets]

    # Hard Negative Mining ranked by raw background NLL with per-image floor
    positive_counts = foreground.sum(1, keepdim=True)
    pos_quota = torch.clamp(model.neg_to_pos_ratio * positive_counts, min=min_neg_pos)
    negative_quota = torch.where(
        positive_counts > 0,
        pos_quota,
        torch.full_like(positive_counts, min_bg_empty),
    )
    ranks = nll.detach().masked_fill(foreground, -float("inf")).argsort(1, descending=True).argsort(1)
    background = (ranks < negative_quota) & ~foreground

    # Scale-invariant normalization across batches with varying foreground/empty ratio
    expected_pos_negs = float(foreground_count) * float(model.neg_to_pos_ratio)
    actual_negs = float(background.sum().item())
    extra_negs = max(0.0, actual_negs - expected_pos_negs)
    normalizer = max(1.0, float(foreground_count) + extra_negs / float(model.neg_to_pos_ratio))

    return {
        "bbox_regression": torch.stack(box_losses).sum() / max(1, foreground_count),
        "classification": (weighted_loss[foreground].sum() + weighted_loss[background].sum()) / normalizer,
    }


def configure_v14_loss(
    model,
    *,
    image_size: int = 512,
    neg_to_pos_ratio: float = 4.0,
    min_neg_per_pos_image: int = 24,
    minimum_background_samples: int = 48,
    focal_gamma: float = 0.75,
    label_smoothing: float = 0.03,
    l1_weight: float = 0.65,
    ciou_weight: float = 1.50,
    class_weights: torch.Tensor | None = None,
):
    model.neg_to_pos_ratio = float(neg_to_pos_ratio)
    model.minimum_background_samples = int(minimum_background_samples)
    model.v14_image_size = float(image_size)
    model.v14_min_neg_per_pos_image = int(min_neg_per_pos_image)
    model.v14_focal_gamma = float(focal_gamma)
    model.v14_label_smoothing = float(label_smoothing)
    model.v14_l1_weight = float(l1_weight)
    model.v14_ciou_weight = float(ciou_weight)
    model.v14_class_weights = class_weights
    model.compute_loss = MethodType(ssd_loss_v14, model)
    return model


def _gpu_photometric_aug(img: torch.Tensor) -> torch.Tensor:
    if random.random() < 0.65:
        x = img * random.uniform(0.78, 1.24)
        c_mean = x.mean(dim=(1, 2), keepdim=True)
        x = (x - c_mean) * random.uniform(0.80, 1.22) + c_mean
        gray = 0.299 * x[0:1] + 0.587 * x[1:2] + 0.114 * x[2:3]
        x = (x - gray) * random.uniform(0.80, 1.22) + gray
        img = x.clamp_(0.0, 1.0)
    if random.random() < 0.06:
        gray = 0.299 * img[0:1] + 0.587 * img[1:2] + 0.114 * img[2:3]
        img = gray.expand_as(img).clone()
    return img


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.992) -> None:
    for ep, mp in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
    for eb, mb in zip(ema_model.buffers(), model.buffers()):
        eb.data.copy_(mb.data)


def set_batchnorm_mode(model: nn.Module, *, freeze: bool, momentum: float = 0.02) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.momentum = momentum
            if freeze:
                module.eval()
            else:
                module.train()


def train_one_epoch(
    model: nn.Module,
    ema_model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    freeze_bn: bool,
    ema_decay: float,
    grad_accum: int = 1,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.train()
    set_batchnorm_mode(model, freeze=freeze_bn, momentum=0.02)
    totals: collections.Counter[str] = collections.Counter()
    image_count = 0
    use_amp = device.type == "cuda"
    accum = max(1, int(grad_accum))
    optimizer.zero_grad(set_to_none=True)
    total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    for batch_idx, (images, targets, _) in enumerate(loader, 1):
        if max_batches is not None and batch_idx > max_batches:
            break
        images = [_gpu_photometric_aug(img.to(device, non_blocking=True)) for img in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            losses = model(images, targets)
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            print(f"  Warning: non-finite loss at batch {batch_idx}, skipping", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue
        scaler.scale(loss / accum).backward()
        if batch_idx % accum == 0 or batch_idx == total_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            update_ema(ema_model, model, decay=ema_decay)
        bs = len(images)
        image_count += bs
        for k, v in losses.items():
            totals[k] += float(v.detach()) * bs
        if batch_idx % 90 == 0 or batch_idx == total_batches:
            print(
                f"    batch {batch_idx}/{total_batches} ({image_count} imgs) "
                f"cls={totals['classification']/max(1,image_count):.3f} "
                f"reg={totals['bbox_regression']/max(1,image_count):.3f}",
                flush=True,
            )
    return {k: round(v / max(1, image_count), 5) for k, v in totals.items()}


def count_zero_recall_classes(val_report: dict) -> list[str]:
    return [
        cls_name
        for cls_name, stats in val_report.get("per_class", {}).items()
        if stats.get("objects", 0) > 0 and stats.get("recall", 0.0) <= 0.0
    ]


def selection_score(rep: dict) -> float:
    zr = len(count_zero_recall_classes(rep))
    return 0.45 * rep["map50"] + 0.55 * rep["map50_95"] - 0.015 * zr


def eval_hard_negatives(detector: SSDLiteWasteDetector, hn_imgs: list[Path]) -> dict:
    fp_imgs = 0
    fp_boxes = 0
    for img_p in hn_imgs:
        with Image.open(img_p) as im:
            res = detector.detect_pil(im)
        if res.detections:
            fp_imgs += 1
            fp_boxes += len(res.detections)
    return {
        "num_images": len(hn_imgs),
        "images_with_fp": fp_imgs,
        "total_fp_boxes": fp_boxes,
        "fp_images_rate": round(fp_imgs / max(1, len(hn_imgs)), 4),
        "fp_boxes_per_image": round(fp_boxes / max(1, len(hn_imgs)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None, help="Optional YOLO dataset.yaml (overrides --train-txt & val split)")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--stage1-epochs", type=int, default=14)
    parser.add_argument("--stage2-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr-stage1", type=float, default=3.2e-4)
    parser.add_argument("--lr-stage2", type=float, default=9.0e-5)
    parser.add_argument("--backbone-mult-stage1", type=float, default=0.38)
    parser.add_argument("--matcher-iou", type=float, default=0.42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-mode", choices=("checkpoint", "coco"), default="checkpoint")
    parser.add_argument("--init-checkpoint", type=Path, default=V11_INIT_PATH)
    parser.add_argument("--train-txt", type=Path, default=V14_TRAIN_TXT)
    parser.add_argument("--test-img-dir", type=Path, default=None)
    parser.add_argument("--test-lbl-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--version", type=str, default="v15")
    parser.add_argument("--max-batches", type=int, default=None, help="Cap batches per epoch (for speed/VRAM preflight)")
    parser.add_argument("--smoke-test", action="store_true", help="Run 3 batches + 1 val check to verify pipeline")
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device("auto")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights").mkdir(parents=True, exist_ok=True)

    if args.data is not None:
        train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir, dataset_name = resolve_yolo_yaml(args.data)
        train_records = collect_split_records(train_img_dir, train_lbl_dir, f"{dataset_name}_train")
        val_records = collect_split_records(val_img_dir, val_lbl_dir, f"{dataset_name}_val")
        gold_test_img = REPO / "data" / "benchmark_gold_v16" / "images" / "test"
        gold_test_lbl = REPO / "data" / "benchmark_gold_v16" / "labels" / "test"
        t_img = args.test_img_dir or (gold_test_img if gold_test_img.is_dir() else LOCKED_TEST_IMG_DIR)
        t_lbl = args.test_lbl_dir or (gold_test_lbl if gold_test_img.is_dir() and args.test_img_dir is None else LOCKED_TEST_LBL_DIR)
        test_records = collect_split_records(t_img, t_lbl, t_img.parents[1].name + "_test")
    else:
        dataset_name = args.train_txt.parent.name
        train_records = collect_records_from_train_txt(args.train_txt, dataset_name)
        val_records = collect_split_records(V9_VAL_IMG_DIR, V9_VAL_LBL_DIR, "v9_val")
        t_img = args.test_img_dir or LOCKED_TEST_IMG_DIR
        t_lbl = args.test_lbl_dir or LOCKED_TEST_LBL_DIR
        test_records = collect_split_records(t_img, t_lbl, "locked_test")
    if args.smoke_test:
        train_records = train_records[:96]
        val_records = val_records[:16]
        args.stage1_epochs = 1
        args.stage2_epochs = 1

    print(
        f"Training SSDLite{args.image_size} {args.version.upper()} (CIoU + Focal-OHEM + 2x2 Mosaic + SSD Crop) on {device}\n"
        f"  dataset={dataset_name} init={args.init_mode} workers={args.workers} bs={args.batch_size}x{args.grad_accum}\n"
        f"  train={len(train_records)}, val={len(val_records)}, test={len(test_records)} | "
        f"stage1={args.stage1_epochs}ep (lr={args.lr_stage1}), stage2={args.stage2_epochs}ep (lr={args.lr_stage2})",
        flush=True,
    )

    c_t0 = time.perf_counter()
    if args.workers == 0:
        ram_cache = build_ram_cache(train_records, max_side=max(544, args.image_size + 32))
        cache_msg = f"RAM cache built for {len(ram_cache)} unique images in {time.perf_counter()-c_t0:.1f}s"
    else:
        ram_cache = None
        cache_msg = f"NVMe streaming mode enabled (workers={args.workers}, persistent_workers=True)"
    cls_weights = compute_class_weights(train_records, ram_cache)
    print(
        f"{cache_msg}\n  class_weights={np.round(cls_weights.numpy()[1:], 3).tolist()}",
        flush=True,
    )

    val_loader = DataLoader(
        SSDLiteEvalDataset(val_records),
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=collate_detection_batch,
    )

    anchor_scales = list(DEFAULT_V14_SCALES)
    if args.init_mode == "coco":
        model = build_ssdlite(
            pretrained=True,
            image_size=args.image_size,
            anchor_scales=anchor_scales,
            matcher_iou_threshold=args.matcher_iou,
        )
        init_source = "COCO_V1"
    else:
        init_ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        model = build_ssdlite(
            pretrained=False,
            image_size=args.image_size,
            anchor_scales=anchor_scales,
            matcher_iou_threshold=args.matcher_iou,
        )
        model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        init_source = str(args.init_checkpoint)
    configure_v14_loss(
        model,
        image_size=args.image_size,
        neg_to_pos_ratio=4.0,
        min_neg_per_pos_image=24,
        minimum_background_samples=48,
        focal_gamma=0.75,
        label_smoothing=0.03,
        l1_weight=0.65,
        ciou_weight=1.50,
        class_weights=cls_weights,
    )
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
        "image_size": int(args.image_size),
        "anchor_scales": anchor_scales,
        "matcher_iou_threshold": float(args.matcher_iou),
        "dataset_version": dataset_name,
        "initial_checkpoint": init_source,
        "loss": "smooth_l1_0.65+ciou_1.50+focal0.75_ohem4_minneg24_ls0.03",
        "version": args.version,
    }

    base_val = evaluate_detector(model, val_loader, device, confidence_threshold=0.35)
    base_zr = count_zero_recall_classes(base_val)
    print(
        f"Init (Ep 0, 512px+V14 anchors) Val: mAP@50={base_val['map50']:.4f} "
        f"mAP@50:95={base_val['map50_95']:.4f} P={base_val['precision']:.4f} "
        f"R={base_val['recall']:.4f} zr={base_zr}",
        flush=True,
    )

    best_score = -1e9
    best_epoch = 0
    best_src = "init"
    best_val = base_val
    best_path = out_dir / "weights" / "best.pt"
    last_path = out_dir / "weights" / "last.pt"
    stage1_best_path = out_dir / "weights" / "best_stage1.pt"
    history = [
        {
            "epoch": 0,
            "stage": 0,
            "src": "init",
            "validation": base_val,
            "score": round(selection_score(base_val), 4),
            "zero_recall": base_zr,
        }
    ]

    scaler = torch.amp.GradScaler(device=device.type, enabled=device.type == "cuda")
    global_epoch = 0

    stages = [
        {
            "stage": 1,
            "epochs": args.stage1_epochs,
            "lr": args.lr_stage1,
            "backbone_mult": args.backbone_mult_stage1,
            "mosaic_prob": 0.35,
            "crop_prob": 0.35,
            "zoom_out_prob": 0.15,
            "freeze_bn": False,
            "ema_decay": 0.992,
        },
        {
            "stage": 2,
            "epochs": args.stage2_epochs,
            "lr": args.lr_stage2,
            "backbone_mult": 0.33,
            "mosaic_prob": 0.0,
            "crop_prob": 0.12,
            "zoom_out_prob": 0.06,
            "freeze_bn": True,
            "ema_decay": 0.994,
        },
    ]

    for st in stages:
        if st["epochs"] <= 0:
            continue
        if st["stage"] == 2 and stage1_best_path.is_file():
            s1_ckpt = torch.load(stage1_best_path, map_location="cpu", weights_only=True)
            model.load_state_dict(s1_ckpt["model_state_dict"], strict=True)
            ema_model = copy.deepcopy(model).eval()
            print(
                f"\n=== Starting Stage 2 Clean Polish from Stage-1 best (ep={s1_ckpt['epoch']}) ===",
                flush=True,
            )

        dl_kwargs: dict = {}
        if args.workers > 0:
            dl_kwargs["persistent_workers"] = True
            dl_kwargs["prefetch_factor"] = 2
        train_loader = DataLoader(
            SSDLiteV14TrainDataset(
                train_records,
                ram_cache,
                image_size=args.image_size,
                mosaic_prob=st["mosaic_prob"],
                crop_prob=st["crop_prob"],
                zoom_out_prob=st["zoom_out_prob"],
            ),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=args.workers,
            collate_fn=collate_detection_batch,
            pin_memory=device.type == "cuda",
            **dl_kwargs,
        )

        backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
        head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": st["lr"] * st["backbone_mult"]},
                {"params": head_params, "lr": st["lr"]},
            ],
            weight_decay=1.5e-4,
        )

        n_ep = st["epochs"]

        def lr_lambda(ep_idx: int, total: int = n_ep, stage_num: int = st["stage"]) -> float:
            if stage_num == 1 and ep_idx == 0:
                return 0.45
            offset = 1 if stage_num == 1 else 0
            prog = (ep_idx - offset) / max(1, total - offset)
            return 0.08 + 0.92 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, max(0.0, prog)))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        stage_best_sc = -1e9

        for local_ep in range(1, n_ep + 1):
            global_epoch += 1
            ep_t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train_losses = train_one_epoch(
                model,
                ema_model,
                train_loader,
                optimizer,
                scaler,
                device,
                freeze_bn=st["freeze_bn"],
                ema_decay=st["ema_decay"],
                grad_accum=args.grad_accum,
                max_batches=3 if args.smoke_test else args.max_batches,
            )
            scheduler.step()
            peak_vram_gb = (
                round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
                if device.type == "cuda"
                else 0.0
            )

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

            payload = {
                "epoch": global_epoch,
                "training_epoch": global_epoch,
                "stage": st["stage"],
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()},
                "metadata": {**run_metadata, "selected_weights": tag_src, "stage": st["stage"]},
                "validation": val_rep,
            }
            tag = ""
            if st["stage"] == 1 and sc > stage_best_sc:
                stage_best_sc = sc
                _atomic_checkpoint(stage1_best_path, payload)
            if sc > best_score:
                best_score = sc
                best_epoch = global_epoch
                best_src = f"s{st['stage']}:{tag_src}"
                best_val = val_rep
                _atomic_checkpoint(best_path, payload)
                tag = f" *BEST({best_src})*"
            _atomic_checkpoint(last_path, payload)

            history.append(
                {
                    "epoch": global_epoch,
                    "stage": st["stage"],
                    "src": tag_src,
                    "sec": round(elapsed, 1),
                    "peak_vram_gb": peak_vram_gb,
                    "train": train_losses,
                    "validation": val_rep,
                    "score": round(sc, 4),
                    "zero_recall": zr,
                }
            )
            _atomic_json(out_dir / "history.json", history)
            print(
                f"S{st['stage']} Ep {global_epoch:02d} ({elapsed:.1f}s, {peak_vram_gb:.2f}GB) [{tag_src}] "
                f"cls={train_losses.get('classification', 0):.3f} reg={train_losses.get('bbox_regression', 0):.3f} | "
                f"Val mAP50={val_rep['map50']:.4f} mAP50_95={val_rep['map50_95']:.4f} "
                f"P={val_rep['precision']:.4f} R={val_rep['recall']:.4f} zr={zr}{tag}",
                flush=True,
            )

    # Verify strict load via production SSDLiteWasteDetector
    det_035 = SSDLiteWasteDetector(best_path, device="auto", confidence_threshold=0.35, iou_threshold=0.55)
    _ = det_035.detect_pil(Image.new("RGB", (64, 64)))
    assert det_035.image_size == args.image_size, f"Expected image_size={args.image_size}, got {det_035.image_size}"
    print(
        f"Strict SSDLiteWasteDetector load OK (image_size={det_035.image_size}, best_epoch={best_epoch}, src={best_src})",
        flush=True,
    )

    if args.smoke_test or args.max_batches is not None:
        print("PREFLIGHT / SMOKE TEST PASSED!", flush=True)
        return

    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    test_loader = DataLoader(
        SSDLiteEvalDataset(test_records),
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=collate_detection_batch,
    )
    test_rep = evaluate_detector(model, test_loader, device, confidence_threshold=0.35)

    hn_imgs = (
        sorted(
            p
            for p in HARD_NEG_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and "hardneg" in p.name.lower()
        )
        if HARD_NEG_DIR.is_dir()
        else []
    )
    hn_035 = eval_hard_negatives(det_035, hn_imgs)
    det_028 = SSDLiteWasteDetector(best_path, device="auto", confidence_threshold=0.28, iou_threshold=0.55)
    hn_028 = eval_hard_negatives(det_028, hn_imgs)

    summary = {
        "checkpoint": str(best_path),
        "version": args.version,
        "dataset": dataset_name,
        "init_mode": args.init_mode,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "image_size": int(args.image_size),
        "anchor_scales": anchor_scales,
        "best_epoch": best_epoch,
        "best_source": best_src,
        "val_metrics": best_val,
        "val_zero_recall_classes": count_zero_recall_classes(best_val),
        "test_metrics": test_rep,
        "test_zero_recall_classes": count_zero_recall_classes(test_rep),
        "hard_negatives_at_035": hn_035,
        "hard_negatives_at_028": hn_028,
    }
    _atomic_json(out_dir / f"{args.version}_ssdlite_summary.json", summary)
    print(f"=== SSDLITE{args.image_size} {args.version.upper()} SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "checkpoint": summary["checkpoint"],
                "elapsed_min": summary["elapsed_min"],
                "image_size": summary["image_size"],
                "best_epoch": summary["best_epoch"],
                "best_source": summary["best_source"],
                "val_headline": {
                    k: round(best_val[k], 4) for k in ("map50", "map50_95", "precision", "recall")
                },
                "val_zero_recall_classes": summary["val_zero_recall_classes"],
                "test_headline": {
                    k: round(test_rep[k], 4) for k in ("map50", "map50_95", "precision", "recall")
                },
                "test_zero_recall_classes": summary["test_zero_recall_classes"],
                "hard_negatives_at_035": hn_035,
                "hard_negatives_at_028": hn_028,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
