"""Build leak-free V14 10-class waste detection & classification dataset on Mac M1 Pro.

Sources (all real images from data/_raw_sources):
1. keremberke/garbage-object-detection (real multi-object recyclables & organic scenes, nested/cluster cleaned).
2. RandyHuynh5815/TACO-Waste-Recognition (real outdoor/indoor multi-object litter across 9 classes, cleaned).
3. omasteam/waste-garbage-management-dataset (human-labeled 10-class real photos -> localized via E4 proposal
   boxes + clean foreground tight-box fallback, keeping 100% human-verified class labels!).
4. Wikimedia CC0/CC-BY clean empty indoor/outdoor Hard Negatives (split into train & independent benchmark).
5. Train-only SAHI close-up tile patches & clean 2x2 multi-class grids (Val & Locked Test stay 100% pure real scenes).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.detection.coordinates import extract_context_square_crop
from src.detection.schema import DETECTION_CLASS_NAMES

RAW_DIR = REPO / "data" / "_raw_sources"
OUT_ROOT = REPO / "data" / "v14_mac"
DET_DIR = OUT_ROOT / "detection"
CLS_DIR = OUT_ROOT / "classifier"
HN_BENCH_DIR = OUT_ROOT / "hard_negatives_eval"
E4_YOLO_PT = REPO / "artifacts" / "detection_v4_expanded" / "E4_yolov8n_10cls" / "weights" / "best.pt"

CLASS_TO_IDX = {name: i for i, name in enumerate(DETECTION_CLASS_NAMES)}

# Canonical mapping:
# 0:battery, 1:biological, 2:cardboard, 3:clothes, 4:glass, 5:metal, 6:paper, 7:plastic, 8:shoes, 9:trash
KEREM_MAP = {
    "biodegradable": 1,
    "cardboard": 2,
    "glass": 4,
    "metal": 5,
    "paper": 6,
    "plastic": 7,
}

TACO_MAP: dict[int, int] = {
    1: 0,  # Battery -> battery
    25: 1,  # Food waste -> biological
    **{k: 2 for k in (13, 14, 15, 16, 17, 18, 19)},  # Cartons / Pizza box -> cardboard
    **{k: 4 for k in (6, 9, 23, 26)},  # Glass bottle, Broken glass, Glass cup, Glass jar -> glass
    **{k: 5 for k in (0, 2, 8, 10, 11, 12, 28, 50, 52)},  # Cans, Foil, Metal caps/lids, Scrap metal -> metal
    **{k: 6 for k in (20, 30, 31, 32, 33, 34, 35, 56)},  # Paper, Paper cup, Paper bag, Tissues -> paper
    **{
        k: 7
        for k in (
            4, 5, 7, 21, 22, 24, 27, 29, 36, 37, 40, 41, 42,
            43, 44, 45, 46, 47, 48, 49, 54, 55, 57,
        )
    },  # Plastic bottles, cups, bags, containers, wrappers, styrofoam -> plastic
    53: 8,  # Shoe -> shoes
    **{k: 9 for k in (3, 38, 39, 51)},  # Garbage bag, blister pack, rope, mixed wrapper -> trash
}
# Sub-part category IDs in TACO (caps/lids/pop-tabs) to strip if nested inside a parent bottle/can
TACO_SUBPART_CATS = {7, 8, 27, 28, 50}


def dhash_pil(im: Image.Image) -> int:
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def is_near_dup(h: int, bucket: list[int], max_dist: int = 4) -> bool:
    for r in bucket:
        if (h ^ r).bit_count() <= max_dist:
            return True
    return False


def box_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    u = box_area(a) + box_area(b) - inter
    return inter / u if u > 0 else 0.0


def box_containment(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    ia = box_area(inner)
    if ia <= 0:
        return 0.0
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / ia


def clean_boxes(
    boxes: list[tuple[int, float, float, float, float]],
    *,
    min_side: float = 0.018,
    strip_nested: bool = True,
) -> list[tuple[int, float, float, float, float]]:
    valid = []
    for c, x1, y1, x2, y2 in boxes:
        x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
        x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
        if (x2 - x1) >= min_side and (y2 - y1) >= min_side:
            valid.append((c, x1, y1, x2, y2))
    if not valid:
        return []

    # 1. Deduplicate near-identical boxes (IoU >= 0.78)
    dedup = []
    for cand in sorted(valid, key=lambda b: -box_area(b[1:])):
        if all(box_iou(cand[1:], prev[1:]) < 0.78 for prev in dedup):
            dedup.append(cand)
    valid = dedup

    # 2. Strip nested sub-parts (e.g. bottle cap/label inside bottle body)
    if strip_nested and len(valid) >= 2:
        drop = set()
        for i, (ci, *bi_vals) in enumerate(valid):
            bi = tuple(bi_vals)
            ai = box_area(bi)
            for j, (cj, *bj_vals) in enumerate(valid):
                if i == j:
                    continue
                bj = tuple(bj_vals)
                aj = box_area(bj)
                if ci == cj and ai < 0.52 * aj and box_containment(bi, bj) >= 0.85:
                    drop.add(i)
                    break
        valid = [b for idx, b in enumerate(valid) if idx not in drop]

    # 3. Prune giant cluster boxes swallowing >=2 distinct inner objects
    if len(valid) >= 3:
        drop_cluster = set()
        for i, (_, *pi_vals) in enumerate(valid):
            parent = tuple(pi_vals)
            pa = box_area(parent)
            kids = []
            for j, (_, *cj_vals) in enumerate(valid):
                if i == j:
                    continue
                ch = tuple(cj_vals)
                if box_area(ch) < 0.72 * pa and box_containment(ch, parent) >= 0.78:
                    kids.append(ch)
            distinct = []
            for ch in sorted(kids, key=box_area, reverse=True):
                if all(box_iou(ch, prev) < 0.35 for prev in distinct):
                    distinct.append(ch)
            if len(distinct) >= 2:
                drop_cluster.add(i)
        valid = [b for idx, b in enumerate(valid) if idx not in drop_cluster]

    return valid


def save_yolo_pair(
    im: Image.Image,
    boxes: list[tuple[int, float, float, float, float]],
    img_path: Path,
    lbl_path: Path,
    *,
    max_side: int = 864,
    quality: int = 90,
) -> None:
    rgb = ImageOps.exif_transpose(im).convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    img_path.parent.mkdir(parents=True, exist_ok=True)
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(img_path, format="JPEG", quality=quality)
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        xc = (x1 + x2) * 0.5
        yc = (y1 + y2) * 0.5
        bw = x2 - x1
        bh = y2 - y1
        lines.append(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    lbl_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def tight_foreground_box(im: Image.Image) -> tuple[float, float, float, float] | None:
    """Compute a clean foreground bounding box on uniform/studio/floor single-object photos.
    Never returns degenerate or full-bleed [0,0,1,1] dummy boxes."""
    rgb = im.convert("RGB")
    w, h = rgb.size
    scale = min(1.0, 256.0 / max(w, h))
    sw, sh = max(32, int(w * scale)), max(32, int(h * scale))
    arr = np.asarray(rgb.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)

    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    bg_med = np.median(border, axis=0)
    b_std = float(np.std(border))
    if b_std > 46.0:
        return None
    diff = np.linalg.norm(arr - bg_med[None, None, :], axis=2)
    thr = max(24.0, min(50.0, b_std * 1.35 + 20.0))
    fg = (diff >= thr).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
    ys, xs = np.where(fg > 127)
    if len(xs) < int(sw * sh * 0.025):
        return None
    x1, x2 = float(xs.min()) / sw, float(xs.max() + 1) / sw
    y1, y2 = float(ys.min()) / sh, float(ys.max() + 1) / sh
    area = (x2 - x1) * (y2 - y1)
    if not (0.03 <= area <= 0.90):
        return None
    # Mild 2% margin so tight edges aren't clipped
    x1, y1 = max(0.005, x1 - 0.015), max(0.005, y1 - 0.015)
    x2, y2 = min(0.995, x2 + 0.015), min(0.995, y2 + 0.015)
    return (x1, y1, x2, y2)


def collect_keremberke_scenes(seen_hashes: list[int], max_total: int = 1650) -> list[dict]:
    root = RAW_DIR / "keremberke"
    scenes: list[dict] = []
    rng = random.Random(42)

    all_candidates = []
    for sp in ("train", "valid", "test"):
        ann_p = next((root / sp).rglob("_annotations.coco.json"), None)
        if ann_p is None or not ann_p.is_file():
            continue
        data = json.loads(ann_p.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"].strip().lower() for c in data["categories"]}
        by_img: dict[int, list[dict]] = {}
        for a in data["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im in data["images"]:
            anns = by_img.get(im["id"], [])
            if not (1 <= len(anns) <= 18):
                continue
            names = [cats.get(a["category_id"], "") for a in anns]
            if any(n not in KEREM_MAP for n in names):
                continue
            # Avoid noisy 30-piece minced salad plates in biodegradable; keep clean 1..6 item organic scenes
            if "biodegradable" in names and len(anns) > 6:
                continue
            p = ann_p.parent / im["file_name"]
            if not p.is_file():
                continue
            iw, ih = float(im["width"]), float(im["height"])
            if iw < 80 or ih < 80:
                continue
            raw_b = []
            for a in anns:
                c = KEREM_MAP[cats[a["category_id"]]]
                bx, by, bw, bh = a["bbox"]
                raw_b.append((c, bx / iw, by / ih, (bx + bw) / iw, (by + bh) / ih))
            cleaned = clean_boxes(raw_b, strip_nested=True)
            if not cleaned:
                continue
            is_multi = int(len(cleaned) >= 2)
            all_candidates.append((is_multi, len(cleaned), sp, p, cleaned))

    rng.shuffle(all_candidates)
    # Prioritize multi-object real scenes first!
    all_candidates.sort(key=lambda t: (-t[0], -min(t[1], 8)))

    cls_counts = Counter()
    for _, _, sp, p, cleaned in all_candidates:
        if len(scenes) >= max_total:
            break
        present = {b[0] for b in cleaned}
        if all(cls_counts[c] >= 480 for c in present):
            continue
        try:
            with Image.open(p) as im:
                dh = dhash_pil(im)
        except Exception:
            continue
        if is_near_dup(dh, seen_hashes, max_dist=4):
            continue
        seen_hashes.append(dh)
        for c in present:
            cls_counts[c] += 1
        scenes.append(
            {
                "source": "keremberke",
                "path": p,
                "pil_bytes": None,
                "boxes": cleaned,
                "classes": present,
            }
        )
    print(f"[keremberke] Collected {len(scenes)} clean scenes | class_imgs={dict(cls_counts)}", flush=True)
    return scenes


def collect_taco_scenes(seen_hashes: list[int]) -> list[dict]:
    taco_dir = RAW_DIR / "taco"
    ann_p = taco_dir / "annotations.json"
    img_dir = taco_dir / "images"
    if not ann_p.is_file():
        return []
    data = json.loads(ann_p.read_text(encoding="utf-8"))
    by_img: dict[int, list[dict]] = {}
    for a in data["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    scenes: list[dict] = []
    cls_counts = Counter()
    for im in data["images"]:
        p = img_dir / im["file_name"].replace("/", "_")
        if not p.is_file():
            continue
        anns = by_img.get(im["id"], [])
        iw, ih = float(im["width"]), float(im["height"])
        if iw <= 0 or ih <= 0:
            continue
        raw_pairs = []
        for a in anns:
            cid = a["category_id"]
            if cid not in TACO_MAP:
                continue
            bx, by, bw, bh = a["bbox"]
            raw_pairs.append((cid, TACO_MAP[cid], bx / iw, by / ih, (bx + bw) / iw, (by + bh) / ih))
        if not raw_pairs:
            continue

        # Drop TACO bottle-cap / pop-tab subparts nested inside a parent bottle/can
        filtered = []
        for i, (orig_c, canon_c, x1, y1, x2, y2) in enumerate(raw_pairs):
            if orig_c in TACO_SUBPART_CATS:
                bi = (x1, y1, x2, y2)
                inside_parent = False
                for j, (orig_o, _, ox1, oy1, ox2, oy2) in enumerate(raw_pairs):
                    if i != j and orig_o not in TACO_SUBPART_CATS:
                        bo = (ox1, oy1, ox2, oy2)
                        if box_area(bi) < 0.45 * box_area(bo) and box_containment(bi, bo) >= 0.80:
                            inside_parent = True
                            break
                if inside_parent:
                    continue
            filtered.append((canon_c, x1, y1, x2, y2))

        cleaned = clean_boxes(filtered, min_side=0.016, strip_nested=True)
        if not cleaned:
            continue
        try:
            with Image.open(p) as opened:
                dh = dhash_pil(opened)
        except Exception:
            continue
        if is_near_dup(dh, seen_hashes, max_dist=4):
            continue
        seen_hashes.append(dh)
        present = {b[0] for b in cleaned}
        for c in present:
            cls_counts[c] += 1
        scenes.append(
            {
                "source": "taco",
                "path": p,
                "pil_bytes": None,
                "boxes": cleaned,
                "classes": present,
            }
        )
    print(f"[taco] Collected {len(scenes)} real outdoor/indoor scenes | class_imgs={dict(cls_counts)}", flush=True)
    return scenes


def collect_omasteam_and_classifier_data(
    seen_hashes: list[int],
) -> tuple[list[dict], dict[int, list[bytes]]]:
    """Load omasteam 10-class real photos:
    1. Build clean deduplicated per-class pools for MobileNetV3 classifier.
    2. Localize tight real bounding boxes using E4_yolov8n proposals + foreground tight-box verification,
       strictly preserving the human-verified ground-truth class!
    """
    from ultralytics import YOLO
    import torch

    import pyarrow.parquet as pq

    pq_files = sorted((RAW_DIR / "omasteam_parquet").glob("*.parquet"))
    if not pq_files:
        raise FileNotFoundError("Missing omasteam parquet files in data/_raw_sources/omasteam_parquet")

    # Read exact ClassLabel order directly from the Parquet Arrow schema metadata (self-verifying!)
    pq_meta = pq.read_schema(pq_files[0]).metadata or {}
    hf_meta = json.loads(pq_meta[b"huggingface"].decode("utf-8"))
    omas_idx_to_name = [
        str(n).strip().lower()
        for n in hf_meta["info"]["features"]["label"]["names"]
    ]
    print("[omasteam] Verified Parquet ClassLabel order:", omas_idx_to_name, flush=True)

    cls_pools: dict[int, list[bytes]] = {i: [] for i in range(10)}
    det_candidates: dict[int, list[bytes]] = {i: [] for i in range(10)}
    # Target detection real images per class from omasteam (heavy focus on scarce detection classes!)
    det_quotas = {
        0: 380,  # battery
        1: 300,  # biological
        2: 200,  # cardboard
        3: 380,  # clothes
        4: 180,  # glass
        5: 180,  # metal
        6: 240,  # paper
        7: 180,  # plastic
        8: 380,  # shoes
        9: 340,  # trash
    }
    cls_quota_per_class = 680

    rng = random.Random(101)
    for pq in pq_files:
        df = pd.read_parquet(pq)
        indices = list(range(len(df)))
        rng.shuffle(indices)
        for idx in indices:
            row = df.iloc[idx]
            raw_lbl = int(row["label"])
            cname = omas_idx_to_name[raw_lbl]
            cidx = CLASS_TO_IDX[cname]
            if len(cls_pools[cidx]) >= cls_quota_per_class and len(det_candidates[cidx]) >= int(det_quotas[cidx] * 1.35):
                continue
            img_cell = row["image"]
            raw_bytes = img_cell["bytes"] if isinstance(img_cell, dict) and img_cell.get("bytes") else None
            if not raw_bytes:
                continue
            try:
                with Image.open(io.BytesIO(raw_bytes)) as opened:
                    rgb = ImageOps.exif_transpose(opened).convert("RGB")
                    if min(rgb.size) < 96:
                        continue
                    dh = dhash_pil(rgb)
                    if is_near_dup(dh, seen_hashes, max_dist=4):
                        continue
                    seen_hashes.append(dh)
                    if max(rgb.size) > 640:
                        rgb.thumbnail((640, 640), Image.Resampling.BILINEAR)
                    buf = io.BytesIO()
                    rgb.save(buf, format="JPEG", quality=90)
                    clean_b = buf.getvalue()
            except Exception:
                continue

            if len(cls_pools[cidx]) < cls_quota_per_class:
                cls_pools[cidx].append(clean_b)
            if len(det_candidates[cidx]) < int(det_quotas[cidx] * 1.35):
                det_candidates[cidx].append(clean_b)

    print(
        "[omasteam] Classifier pools:",
        {DETECTION_CLASS_NAMES[k]: len(v) for k, v in cls_pools.items()},
        flush=True,
    )

    # Localize tight object boxes on det_candidates using E4_yolov8n + tight foreground contour fallback
    dev = "mps" if (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()) else "cpu"
    e4_model = YOLO(str(E4_YOLO_PT))
    localized_scenes: list[dict] = []
    loc_stats = Counter()

    for cidx in range(10):
        quota = det_quotas[cidx]
        cands = det_candidates[cidx]
        kept_for_cls = 0
        batch_size = 32
        for start in range(0, len(cands), batch_size):
            if kept_for_cls >= quota:
                break
            chunk_bytes = cands[start : start + batch_size]
            pil_batch = [Image.open(io.BytesIO(b)).convert("RGB") for b in chunk_bytes]
            preds = e4_model.predict(
                pil_batch,
                conf=0.10,
                iou=0.50,
                imgsz=640,
                device=dev,
                verbose=False,
            )
            for b_raw, im, res in zip(chunk_bytes, pil_batch, preds):
                if kept_for_cls >= quota:
                    break
                w, h = im.size
                boxes_out: list[tuple[int, float, float, float, float]] = []
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.detach().cpu().numpy()
                    confs = res.boxes.conf.detach().cpu().numpy()
                    clss = res.boxes.cls.detach().cpu().numpy().astype(int)
                    # Prefer boxes matching ground-truth class, or confident object proposals (>=0.28)
                    same_cls = [
                        (cidx, float(x1) / w, float(y1) / h, float(x2) / w, float(y2) / h)
                        for (x1, y1, x2, y2), cf, cl in zip(xyxy, confs, clss)
                        if (cl == cidx and cf >= 0.12) or (cf >= 0.32)
                    ]
                    same_cls = [
                        b for b in clean_boxes(same_cls, min_side=0.04, strip_nested=True)
                        if 0.025 <= box_area(b[1:]) <= 0.92
                    ]
                    if 1 <= len(same_cls) <= 6:
                        boxes_out = same_cls

                if not boxes_out:
                    fg_box = tight_foreground_box(im)
                    if fg_box is not None:
                        boxes_out = [(cidx, *fg_box)]

                if boxes_out:
                    localized_scenes.append(
                        {
                            "source": "omasteam_real",
                            "path": None,
                            "pil_bytes": b_raw,
                            "boxes": boxes_out,
                            "classes": {cidx},
                        }
                    )
                    kept_for_cls += 1
                    loc_stats[cidx] += 1

    print(
        "[omasteam] Localized tight real detection scenes:",
        {DETECTION_CLASS_NAMES[k]: loc_stats[k] for k in range(10)},
        flush=True,
    )
    return localized_scenes, cls_pools


def load_scene_pil(scene: dict) -> Image.Image:
    if scene["pil_bytes"] is not None:
        return Image.open(io.BytesIO(scene["pil_bytes"])).convert("RGB")
    with Image.open(scene["path"]) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def generate_sahi_train_patches(
    train_scenes: list[dict],
    img_out_dir: Path,
    lbl_out_dir: Path,
    max_patches: int = 420,
) -> int:
    """Create close-up SAHI tile crops from multi-object training scenes ONLY (zero val/test leakage!).
    Teaches both SSDLite320 and YOLO11s/v8n to detect small & boundary-clipped objects cleanly."""
    rng = random.Random(2026)
    multi = [s for s in train_scenes if len(s["boxes"]) >= 2]
    rng.shuffle(multi)
    created = 0
    for idx, scene in enumerate(multi):
        if created >= max_patches:
            break
        im = load_scene_pil(scene)
        w, h = im.size
        if min(w, h) < 360:
            continue
        # Center crop around one of the smaller objects in the scene
        small_First = sorted(scene["boxes"], key=lambda b: box_area(b[1:]))
        _, tx1, ty1, tx2, ty2 = small_First[0]
        cx, cy = (tx1 + tx2) * 0.5 * w, (ty1 + ty2) * 0.5 * h
        crop_side = int(min(w, h) * rng.uniform(0.48, 0.68))
        crop_side = max(256, min(crop_side, min(w, h)))
        x0 = int(max(0, min(w - crop_side, cx - crop_side * rng.uniform(0.3, 0.7))))
        y0 = int(max(0, min(h - crop_side, cy - crop_side * rng.uniform(0.3, 0.7))))
        x1_px, y1_px = x0 + crop_side, y0 + crop_side

        patch_boxes = []
        for c, bx1, by1, bx2, by2 in scene["boxes"]:
            px1, py1, px2, py2 = bx1 * w, by1 * h, bx2 * w, by2 * h
            ix1, iy1 = max(x0, px1), max(y0, py1)
            ix2, iy2 = min(x1_px, px2), min(y1_px, py2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            orig_a = max(1.0, (px2 - px1) * (py2 - py1))
            vis_frac = ((ix2 - ix1) * (iy2 - iy1)) / orig_a
            if vis_frac >= 0.42 and (ix2 - ix1) >= 12 and (iy2 - iy1) >= 12:
                patch_boxes.append(
                    (
                        c,
                        (ix1 - x0) / crop_side,
                        (iy1 - y0) / crop_side,
                        (ix2 - x0) / crop_side,
                        (iy2 - y0) / crop_side,
                    )
                )
        if not patch_boxes:
            continue
        patch_im = im.crop((x0, y0, x1_px, y1_px))
        stem = f"train_sahipatch_{created:04d}"
        save_yolo_pair(patch_im, patch_boxes, img_out_dir / f"{stem}.jpg", lbl_out_dir / f"{stem}.txt", max_side=640)
        created += 1
    return created


def generate_multiclass_2x2_grids(
    train_scenes: list[dict],
    img_out_dir: Path,
    lbl_out_dir: Path,
    num_grids: int = 300,
) -> int:
    """Combine 4 real training scenes from different classes into seamless 2x2 multi-class compositions.
    Unlike cut-paste flood-fill, preserves 100% authentic transparency/reflections on plastic & glass!"""
    rng = random.Random(4040)
    by_cls: dict[int, list[dict]] = {i: [] for i in range(10)}
    for s in train_scenes:
        for c in s["classes"]:
            by_cls[c].append(s)

    created = 0
    for g_idx in range(num_grids):
        chosen_classes = rng.sample(range(10), 4)
        quads = []
        for c in chosen_classes:
            if not by_cls[c]:
                break
            quads.append(rng.choice(by_cls[c]))
        if len(quads) < 4:
            continue

        cell = 320
        canvas = Image.new("RGB", (cell * 2, cell * 2), (128, 128, 128))
        grid_boxes = []
        offsets = [(0, 0), (cell, 0), (0, cell), (cell, cell)]
        for q_scene, (ox, oy) in zip(quads, offsets):
            q_im = load_scene_pil(q_scene).resize((cell, cell), Image.Resampling.BILINEAR)
            canvas.paste(q_im, (ox, oy))
            for c, x1, y1, x2, y2 in q_scene["boxes"]:
                gx1 = (ox + x1 * cell) / (2.0 * cell)
                gy1 = (oy + y1 * cell) / (2.0 * cell)
                gx2 = (ox + x2 * cell) / (2.0 * cell)
                gy2 = (oy + y2 * cell) / (2.0 * cell)
                if (gx2 - gx1) >= 0.018 and (gy2 - gy1) >= 0.018:
                    grid_boxes.append((c, gx1, gy1, gx2, gy2))
        if len(grid_boxes) < 4:
            continue
        stem = f"train_grid4_{created:04d}"
        save_yolo_pair(canvas, grid_boxes, img_out_dir / f"{stem}.jpg", lbl_out_dir / f"{stem}.txt", max_side=640)
        created += 1
    return created


def main() -> None:
    t0 = time.perf_counter()
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    seen_hashes: list[int] = []
    kerem_scenes = collect_keremberke_scenes(seen_hashes, max_total=1650)
    taco_scenes = collect_taco_scenes(seen_hashes)
    omas_scenes, cls_pools = collect_omasteam_and_classifier_data(seen_hashes)

    all_real_scenes = kerem_scenes + taco_scenes + omas_scenes
    rng = random.Random(20261129)
    rng.shuffle(all_real_scenes)

    # Stratified split into Val (100% pure real, >=30 imgs/class), Test (100% pure real, >=30 imgs/class), and Train
    val_scenes: list[dict] = []
    test_scenes: list[dict] = []
    train_scenes: list[dict] = []

    val_cls_cnt = Counter()
    test_cls_cnt = Counter()
    target_eval_per_cls = 34

    # Pass 1: Prioritize multi-object real scenes (keremberke + taco) into Val & Test first so eval reflects real multi-object scenes,
    # then top up scarce classes (battery, clothes, shoes) from omas_scenes!
    ordered_for_split = sorted(
        all_real_scenes,
        key=lambda s: (0 if s["source"] in ("taco", "keremberke") else 1, -min(len(s["boxes"]), 5)),
    )
    for scene in ordered_for_split:
        present = scene["classes"]
        need_val = any(val_cls_cnt[c] < target_eval_per_cls for c in present) and len(val_scenes) < 380
        need_test = any(test_cls_cnt[c] < target_eval_per_cls for c in present) and len(test_scenes) < 380
        if need_val and (not need_test or sum(val_cls_cnt[c] for c in present) <= sum(test_cls_cnt[c] for c in present)):
            val_scenes.append(scene)
            for c in present:
                val_cls_cnt[c] += 1
        elif need_test:
            test_scenes.append(scene)
            for c in present:
                test_cls_cnt[c] += 1
        else:
            train_scenes.append(scene)

    print("Split counts (pure real):", len(train_scenes), len(val_scenes), len(test_scenes), flush=True)
    print("Val class images:", {DETECTION_CLASS_NAMES[i]: val_cls_cnt[i] for i in range(10)}, flush=True)
    print("Test class images:", {DETECTION_CLASS_NAMES[i]: test_cls_cnt[i] for i in range(10)}, flush=True)

    # Write Detection Splits (train, val, test) + extract real field crops per split for Two-Stage MobileNetV3!
    field_crops: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    for split_name, split_list in (("train", train_scenes), ("val", val_scenes), ("test", test_scenes)):
        img_d = DET_DIR / "images" / split_name
        lbl_d = DET_DIR / "labels" / split_name
        crop_d = CLS_DIR / f"field_crops_{split_name}"
        img_d.mkdir(parents=True, exist_ok=True)
        lbl_d.mkdir(parents=True, exist_ok=True)
        for idx, s in enumerate(split_list):
            im = load_scene_pil(s)
            stem = f"{s['source']}_{split_name}_{idx:05d}"
            save_yolo_pair(im, s["boxes"], img_d / f"{stem}.jpg", lbl_d / f"{stem}.txt", max_side=832)

            # Extract context-square crops from multi-object scenes for Two-Stage classifier training/eval
            if s["source"] in ("keremberke", "taco") or len(s["boxes"]) >= 2:
                w, h = im.size
                for b_i, (c, x1, y1, x2, y2) in enumerate(s["boxes"]):
                    px_box = (x1 * w, y1 * h, x2 * w, y2 * h)
                    if (px_box[2] - px_box[0]) < 20 or (px_box[3] - px_box[1]) < 20:
                        continue
                    sq = extract_context_square_crop(im, px_box, pad_ratio=0.14)
                    if sq is None:
                        continue
                    if max(sq.size) > 288:
                        sq.thumbnail((288, 288), Image.Resampling.BILINEAR)
                    c_out = crop_d / DETECTION_CLASS_NAMES[c] / f"{stem}_b{b_i}.jpg"
                    c_out.parent.mkdir(parents=True, exist_ok=True)
                    sq.save(c_out, format="JPEG", quality=90)
                    field_crops[split_name].append((c_out, c))

    # Add Hard Negatives (split strictly between Train background images and Independent Eval Benchmark!)
    hn_raw = sorted((RAW_DIR / "hard_negatives").glob("*.jpg"))
    valid_hn: list[Path] = []
    for hp in hn_raw:
        try:
            with Image.open(hp) as im:
                dh = dhash_pil(im)
            if not is_near_dup(dh, seen_hashes, max_dist=4):
                seen_hashes.append(dh)
                valid_hn.append(hp)
        except Exception:
            continue

    rng.shuffle(valid_hn)
    n_eval_hn = min(40, max(20, len(valid_hn) // 3))
    eval_hn = valid_hn[:n_eval_hn]
    train_hn = valid_hn[n_eval_hn:]

    HN_BENCH_DIR.mkdir(parents=True, exist_ok=True)
    for i, hp in enumerate(eval_hn):
        shutil.copy2(hp, HN_BENCH_DIR / f"hardneg_{i:03d}.jpg")

    train_img_dir = DET_DIR / "images" / "train"
    train_lbl_dir = DET_DIR / "labels" / "train"
    for i, hp in enumerate(train_hn):
        dst_im = train_img_dir / f"train_hn_{i:03d}.jpg"
        dst_lb = train_lbl_dir / f"train_hn_{i:03d}.txt"
        shutil.copy2(hp, dst_im)
        dst_lb.write_text("", encoding="utf-8")

    # Add SAHI close-up patches & 2x2 multi-class compositions to TRAIN ONLY
    n_sahi = generate_sahi_train_patches(train_scenes, train_img_dir, train_lbl_dir, max_patches=420)
    n_grid = generate_multiclass_2x2_grids(train_scenes, train_img_dir, train_lbl_dir, num_grids=300)
    print(f"Added Train-only augmentations: {len(train_hn)} hard-negatives, {n_sahi} SAHI patches, {n_grid} 2x2 grids", flush=True)

    # Build balanced train.txt (gentle 2x oversample on scarce real single/multi scenes if class count < median)
    all_train_files = sorted(train_img_dir.glob("*.jpg"))
    cls_box_totals = Counter()
    file_classes: list[tuple[Path, set[int]]] = []
    for p in all_train_files:
        lp = train_lbl_dir / f"{p.stem}.txt"
        lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()] if lp.is_file() else []
        cset = set()
        for ln in lines:
            c = int(ln.split()[0])
            cset.add(c)
            cls_box_totals[c] += 1
        file_classes.append((p, cset))

    median_boxes = float(np.median(list(cls_box_totals.values()))) if cls_box_totals else 500.0
    scarce_cls = {c for c in range(10) if cls_box_totals[c] < 0.78 * median_boxes}

    train_entries: list[str] = []
    for p, cset in file_classes:
        ap = p.resolve().as_posix()
        train_entries.append(ap)
        if (cset & scarce_cls) and not p.stem.startswith(("train_grid4_", "train_sahipatch_")):
            train_entries.append(ap)

    val_files = [p.resolve().as_posix() for p in sorted((DET_DIR / "images" / "val").glob("*.jpg"))]
    test_files = [p.resolve().as_posix() for p in sorted((DET_DIR / "images" / "test").glob("*.jpg"))]

    (DET_DIR / "train.txt").write_text("\n".join(train_entries) + "\n", encoding="utf-8")
    (DET_DIR / "val.txt").write_text("\n".join(val_files) + "\n", encoding="utf-8")
    (DET_DIR / "test.txt").write_text("\n".join(test_files) + "\n", encoding="utf-8")

    yaml_text = (
        f"path: {DET_DIR.resolve().as_posix()}\n"
        f"train: {(DET_DIR / 'train.txt').resolve().as_posix()}\n"
        f"val: {(DET_DIR / 'val.txt').resolve().as_posix()}\n"
        f"test: {(DET_DIR / 'test.txt').resolve().as_posix()}\n"
        "nc: 10\n"
        "names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(DETECTION_CLASS_NAMES))
        + "\n"
    )
    (DET_DIR / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    # Save Single-Object Classifier Splits (strictly leak-free against Val/Test detection images by hashing!)
    det_eval_hashes: list[int] = []
    for sp in ("val", "test"):
        for p_str in (val_files if sp == "val" else test_files):
            with Image.open(p_str) as im:
                det_eval_hashes.append(dhash_pil(im))

    cls_counts_summary = {"train": Counter(), "val": Counter(), "test": Counter()}
    for cidx, pool in cls_pools.items():
        cname = DETECTION_CLASS_NAMES[cidx]
        filtered_pool = []
        for b_raw in pool:
            with Image.open(io.BytesIO(b_raw)) as im:
                dh = dhash_pil(im)
            if not is_near_dup(dh, det_eval_hashes, max_dist=4):
                filtered_pool.append(b_raw)
        n = len(filtered_pool)
        n_val = min(65, max(25, n // 10))
        n_test = min(65, max(25, n // 10))
        splits_bytes = {
            "val": filtered_pool[:n_val],
            "test": filtered_pool[n_val : n_val + n_test],
            "train": filtered_pool[n_val + n_test :],
        }
        for sp_name, b_list in splits_bytes.items():
            cdir = CLS_DIR / "single_object" / sp_name / cname
            cdir.mkdir(parents=True, exist_ok=True)
            for idx, b_raw in enumerate(b_list):
                (cdir / f"{cname}_{idx:04d}.jpg").write_bytes(b_raw)
                cls_counts_summary[sp_name][cname] += 1

    # Verify zero SHA-256 leakage across detection splits!
    def sha_set(paths: list[str]) -> set[str]:
        return {hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}

    s_tr = sha_set([p.resolve().as_posix() for p in all_train_files])
    s_va = sha_set(val_files)
    s_te = sha_set(test_files)
    s_hn = sha_set([p.resolve().as_posix() for p in HN_BENCH_DIR.glob("*.jpg")])
    overlap = len((s_tr & s_va) | (s_tr & s_te) | (s_va & s_te) | (s_tr & s_hn))
    if overlap != 0:
        raise RuntimeError(f"CRITICAL LEAKAGE DETECTED: {overlap} overlapping files!")

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "detection_unique_train": len(all_train_files),
        "detection_epoch_entries": len(train_entries),
        "detection_val": len(val_files),
        "detection_test": len(test_files),
        "hard_negatives_eval": len(eval_hn),
        "train_boxes_by_class": {DETECTION_CLASS_NAMES[i]: cls_box_totals[i] for i in range(10)},
        "val_images_by_class": {DETECTION_CLASS_NAMES[i]: val_cls_cnt[i] for i in range(10)},
        "test_images_by_class": {DETECTION_CLASS_NAMES[i]: test_cls_cnt[i] for i in range(10)},
        "field_crops_counts": {k: len(v) for k, v in field_crops.items()},
        "classifier_single_counts": {k: sum(v.values()) for k, v in cls_counts_summary.items()},
        "sha256_cross_split_leakage": overlap,
    }
    (OUT_ROOT / "v14_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== V14 MAC DATASET SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
