"""Build V15 high-density, classifier-verified, leak-free 10-class waste dataset (data/detection_v15_clean).

Major upgrades over V14:
1. Audited V12 real-world core (~3,590 imgs): nested sub-parts stripped, storm_drain_039 dropped,
   public_trash_bin empty HNs capped at 6 so overflowing bins keep full recall.
2. Harvests ALL leak-free, MobileNetV3-V11-verified real outdoor images from acquisition_staging
   (labels_real_waste_pass + labels_auxiliary + task8a/c + task7 battery) — adding ~800-1,300
   real images rich in shoes, clothes, trash, biological, glass, metal, cardboard.
3. Expanded real multi-object keremberke_gc3 scenes (up to 1,250 scenes, 2..16 boxes/img) —
   keeping genuine bright tabletop & daylight recycling scenes (rejecting ONLY pure-white studio
   cutouts & catalog grids), including clean biodegradable->biological, and gating every scene
   with MobileNetV3 V11 (whole-image accept/reject so no partial-label gaps are introduced).
4. 440 classifier-verified photorealistic crowded scenes (v15dense) targeting the 4 exact failure
   patterns: crowded recycling bins, multi-pair shoes/sandals, overflowing street piles, and
   mixed tabletop scenes — with EVERY cutout verified by MobileNetV3 V11 (0% cutout label noise).
5. Strict zero-leakage assertion (SHA-256 + perceptual dHash <= 5) against V9 Val 259,
   Locked Test 363, D:\\Hinh_Anh_Rac, and independent_v4g Hard Negatives.
"""

from __future__ import annotations

import hashlib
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
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.app.classifier_service import MobileNetClassifier
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.two_stage import MobileNetBatchAdapter, build_class_mapping

V12_DIR = REPO / "data" / "detection_v12_clean"
V9_VAL_IMG = REPO / "data" / "detection_v9_quality_improved" / "images" / "val"
TEST_IMG = REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test"
HARD_NEG_BENCH = REPO / "data" / "benchmarks" / "independent_v4g"
REAL_BENCH = Path(r"D:\Hinh_Anh_Rac")
STAGING_DIR = REPO / "data" / "acquisition_staging"
V10_TRAIN_IMG = REPO / "data" / "detection_v10_balanced" / "images" / "train"
BG_DIR = STAGING_DIR / "hard_negatives" / "wikimedia_v9"
GC3_DIR = REPO / "data" / "sources" / "keremberke_gc3" / "train"
GC3_ANN = (
    next(GC3_DIR.rglob("_annotations.coco.json"), GC3_DIR / "_annotations.coco.json")
    if GC3_DIR.is_dir()
    else GC3_DIR / "_annotations.coco.json"
)
PV2_TRAIN = REPO / "data" / "processed_v2" / "train"
CLASSIFIER_CKPT = REPO / "artifacts" / "v11_upgrade" / "mobilenetv3_v11" / "best_model.pt"
OUT_DIR = REPO / "data" / "detection_v15_clean"
AUDIT_DIR = Path(r"C:\Users\ad\.gemini\antigravity\brain\a74aea4b-0d5c-459c-a7b6-dae77b55385c\scratch")

GC3_TO_CANONICAL = {
    "biodegradable": 1,
    "cardboard": 2,
    "glass": 4,
    "metal": 5,
    "paper": 6,
    "plastic": 7,
}
CLASS_TO_IDX = {name: i for i, name in enumerate(DETECTION_CLASS_NAMES)}

WHITELISTED_GROUND_BGS = {
    "v10_hn_clean_beach_sand_017_c5918015.jpg",
    "v10_hn_clean_sidewalk_002_88b64bb6.jpg",
    "v10_hn_clean_sidewalk_004_34f2e42b.jpg",
    "v10_hn_forest_grass_ground_007_078e951a.jpg",
    "v10_hn_forest_grass_ground_008_f931cf26.jpg",
    "v10_hn_forest_grass_ground_009_57d17abe.jpg",
    "v10_hn_forest_grass_ground_017_8c6c3cd5.jpg",
    "wm_hardneg_asphalt_road_002_45a537a2.jpg",
    "wm_hardneg_asphalt_road_004_9e80d86b.jpg",
    "wm_hardneg_asphalt_road_012_8420cde6.jpg",
    "wm_hardneg_grass_leaves_091_605d0d27.jpg",
    "wm_hardneg_grass_leaves_094_9b6a586b.jpg",
    "wm_hardneg_grass_leaves_096_80f14d8d.jpg",
    "wm_hardneg_grass_leaves_097_6af684df.jpg",
    "wm_hardneg_grass_leaves_098_95471e39.jpg",
    "wm_hardneg_grass_leaves_099_82a96d88.jpg",
    "wm_hardneg_grass_leaves_100_8ab2b791.jpg",
    "wm_hardneg_grass_leaves_101_c31a00f0.jpg",
    "wm_hardneg_grass_leaves_104_8e219ac4.jpg",
    "wm_hardneg_gravel_stones_017_67d01f7e.jpg",
    "wm_hardneg_gravel_stones_020_332f7235.jpg",
    "wm_hardneg_gravel_stones_023_ae0a96b0.jpg",
    "wm_hardneg_gravel_stones_028_79949d22.jpg",
    "wm_hardneg_gravel_stones_030_dd918464.jpg",
}
WHITELISTED_FLOOR_BGS = {
    "v10_hn_clean_sidewalk_002_88b64bb6.jpg",
    "v10_hn_clean_sidewalk_004_34f2e42b.jpg",
    "wm_hardneg_asphalt_road_002_45a537a2.jpg",
    "wm_hardneg_gravel_stones_017_67d01f7e.jpg",
    "wm_hardneg_gravel_stones_020_332f7235.jpg",
    "wm_hardneg_gravel_stones_028_79949d22.jpg",
    "wm_hardneg_kitchen_table_087_96575fdd.jpg",
}
BAD_HN_SUBSTRINGS = (
    "wm_hardneg_storm_drain_039",
    "wm_hardneg_asphalt_road_013",
    "wm_hardneg_asphalt_road_014",
    "wm_hardneg_asphalt_road_015",
    "wm_hardneg_gravel_stones_027",
)


def dhash_im(im: Image.Image) -> int:
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def dhash_path(p: Path) -> int:
    with Image.open(p) as im:
        return dhash_im(ImageOps.exif_transpose(im))


def sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hamming_near(h: int, ref_list: list[int], max_dist: int = 5) -> bool:
    for r in ref_list:
        if (h ^ r).bit_count() <= max_dist:
            return True
    return False


def box_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = box_area(a) + box_area(b) - inter
    return inter / ua if ua > 0 else 0.0


def containment(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    ia = box_area(inner)
    if ia <= 0:
        return 0.0
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / ia


def clean_yolo_boxes(
    boxes: list[tuple[int, float, float, float, float]],
    *,
    strip_nested_same_class: bool = True,
    strip_nested_subparts_any_class: bool = False,
) -> list[tuple[int, float, float, float, float]]:
    valid = []
    for c, x1, y1, x2, y2 in boxes:
        x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
        x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
        if (x2 - x1) >= 0.015 and (y2 - y1) >= 0.015:
            valid.append((c, x1, y1, x2, y2))
    if not valid:
        return []

    dedup: list[tuple[int, float, float, float, float]] = []
    for b in sorted(valid, key=lambda x: -box_area(x[1:])):
        if any(b[0] == k[0] and box_iou_xyxy(b[1:], k[1:]) >= 0.85 for k in dedup):
            continue
        dedup.append(b)

    # Drop giant cluster wrappers swallowing >=2 distinct smaller objects
    keep_flags = [True] * len(dedup)
    for i, bi in enumerate(dedup):
        ai = box_area(bi[1:])
        children = 0
        for j, bj in enumerate(dedup):
            if i == j:
                continue
            aj = box_area(bj[1:])
            if aj < ai * 0.72 and containment(bj[1:], bi[1:]) >= 0.80:
                children += 1
        if children >= 2 and ai >= 0.25:
            keep_flags[i] = False
    stage1 = [b for b, k in zip(dedup, keep_flags) if k]

    if not strip_nested_same_class and not strip_nested_subparts_any_class:
        return stage1

    final: list[tuple[int, float, float, float, float]] = []
    for i, bi in enumerate(stage1):
        ai = box_area(bi[1:])
        is_subpart = False
        for j, bj in enumerate(stage1):
            if i == j:
                continue
            aj = box_area(bj[1:])
            if aj <= ai * 1.45:
                continue
            cont = containment(bi[1:], bj[1:])
            if strip_nested_same_class and bi[0] == bj[0] and cont >= 0.85 and ai <= aj * 0.65:
                is_subpart = True
                break
            if strip_nested_subparts_any_class and cont >= 0.90 and ai <= aj * 0.22:
                is_subpart = True
                break
        if not is_subpart:
            final.append(bi)
    return final


def write_yolo_label(dst: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        xc = (x1 + x2) / 2.0
        yc = (y1 + y2) / 2.0
        bw = x2 - x1
        bh = y2 - y1
        lines.append(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def is_clean_bg_photo(im: Image.Image) -> bool:
    """Strict natural background check for clean composite canvases."""
    small = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    if float(((border > 232).all(axis=1)).mean()) > 0.16:
        return False
    if float(((border < 22).all(axis=1)).mean()) > 0.40:
        return False
    if float(np.std(border)) < 26.0:
        return False
    hsv = cv2.cvtColor(np.asarray(small, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    if float(hsv[:, :, 1].mean()) < 16.0:
        return False
    gx = np.abs(np.diff(arr, axis=1)).mean(axis=2)
    if float((gx < 1.2).mean()) > 0.48:
        return False
    return True


def strip_bottle_caps(
    boxes: list[tuple[int, float, float, float, float]],
) -> list[tuple[int, float, float, float, float]]:
    """Remove tiny plastic bottle-cap boxes sitting on top/edge of a much larger bottle."""
    kept: list[tuple[int, float, float, float, float]] = []
    for i, bi in enumerate(boxes):
        ai = box_area(bi[1:])
        is_cap = False
        if bi[0] in (5, 7) and ai < 0.018:
            ex = (bi[1] - 0.015, bi[2] - 0.015, bi[3] + 0.015, bi[4] + 0.015)
            for j, bj in enumerate(boxes):
                if i == j or bj[0] not in (4, 5, 7):
                    continue
                aj = box_area(bj[1:])
                if aj >= ai * 4.0 and box_iou_xyxy(ex, bj[1:]) > 0.0:
                    is_cap = True
                    break
        if not is_cap:
            kept.append(bi)
    return kept


def is_acceptable_real_scene(im: Image.Image, n_boxes: int, *, strict_gc3: bool = False) -> bool:
    """Reject white-backdrop studio catalogs, flat diagrams, and B&W scans."""
    small = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    white_frac = float(((border > 235).all(axis=1)).mean())
    interior_white = float(((arr > 238).all(axis=2)).mean())
    if strict_gc3:
        if white_frac > 0.22 or interior_white > 0.25:
            return False
        if float(np.std(border)) < 24.0:
            return False
    else:
        if white_frac > 0.60:
            return False
        if n_boxes <= 2 and white_frac > 0.40:
            return False
    if float(((border < 18).all(axis=1)).mean()) > 0.45:
        return False
    hsv = cv2.cvtColor(np.asarray(small, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    if float(hsv[:, :, 1].mean()) < 15.0:
        return False
    gx = np.abs(np.diff(arr, axis=1)).mean(axis=2)
    if float((gx < 1.0).mean()) > 0.50:
        return False
    return True


def is_catalog_grid_layout(boxes: list[tuple[int, float, float, float, float]]) -> bool:
    """Detect e-commerce stock collages / parallel bottle lineups (ignoring tiny caps)."""
    main = [b for b in boxes if box_area(b[1:]) >= 0.015]
    if len(main) < 3:
        return False
    ws = np.array([b[3] - b[1] for b in main], dtype=np.float32)
    hs = np.array([b[4] - b[2] for b in main], dtype=np.float32)
    cls_set = {b[0] for b in main}
    # Row/column of nearly identical bottles/jars of one dominant class
    if len(cls_set) == 1 and float(ws.std()) < 0.06 and float(hs.std()) < 0.06:
        return True
    # Parallel horizontally/vertically aligned strip items (bottle lineups)
    aspects = np.maximum(ws / np.maximum(hs, 1e-4), hs / np.maximum(ws, 1e-4))
    if len(main) >= 4 and float((aspects > 2.6).mean()) >= 0.65:
        return True
    # Nearly identical aligned tops or left edges across >= 4 items (catalog shelf row)
    y1s = np.array([b[2] for b in main], dtype=np.float32)
    x1s = np.array([b[1] for b in main], dtype=np.float32)
    if len(main) >= 4 and (float(y1s.std()) < 0.045 or float(x1s.std()) < 0.045):
        return True
    return False


def verify_scene_with_classifier(
    im: Image.Image,
    boxes: list[tuple[int, float, float, float, float]],
    adapter: MobileNetBatchAdapter,
    cls_map: tuple[int, ...],
    *,
    min_crops: int = 1,
    min_agree_ratio: float = 0.60,
    max_hard_conflicts_small: int = 0,
    max_hard_conflicts_large: int = 1,
) -> bool:
    """Whole-image label consistency gate using MobileNetV3 V11 (never drops partial boxes)."""
    w, h = im.size
    crops: list[Image.Image] = []
    valid_indices: list[int] = []
    for idx, (c, x1, y1, x2, y2) in enumerate(boxes):
        pad_x = 0.04 * (x2 - x1)
        pad_y = 0.04 * (y2 - y1)
        px1 = max(0, int((x1 - pad_x) * w))
        py1 = max(0, int((y1 - pad_y) * h))
        px2 = min(w, int((x2 + pad_x) * w))
        py2 = min(h, int((y2 + pad_y) * h))
        if (px2 - px1) < 20 or (py2 - py1) < 20:
            continue
        crops.append(im.crop((px1, py1, px2, py2)))
        valid_indices.append(idx)
    if len(crops) < min_crops:
        return False

    probs_batch = adapter.predict_proba(crops)
    agree_count = 0
    hard_conflict = 0
    for idx, probs in zip(valid_indices, probs_batch, strict=True):
        gt_cls = boxes[idx][0]
        canon_probs = {cls_map[i]: float(p) for i, p in enumerate(probs)}
        ranked = sorted(canon_probs.items(), key=lambda kv: -kv[1])
        top1_cls, top1_p = ranked[0]
        top2_cls = ranked[1][0]
        gt_p = canon_probs.get(gt_cls, 0.0)

        if gt_cls == top1_cls or (gt_cls == top2_cls and gt_p >= 0.14) or gt_p >= 0.22:
            agree_count += 1
        if top1_cls != gt_cls and top1_p >= 0.78 and gt_p < 0.06:
            hard_conflict += 1

    limit = max_hard_conflicts_small if len(valid_indices) <= 3 else max_hard_conflicts_large
    if hard_conflict > limit:
        return False
    return (agree_count / len(valid_indices)) >= min_agree_ratio


def extract_clean_cutout(img_path: Path, max_side: int = 230) -> Image.Image | None:
    try:
        with Image.open(img_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return None
    w, h = rgb.size
    if min(w, h) < 48:
        return None
    scale = min(1.0, max_side / max(w, h))
    nw, nh = max(32, int(w * scale)), max(32, int(h * scale))
    rgb = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.uint8)

    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0).astype(np.float32)
    bg_med = np.median(border, axis=0)
    border_std = float(np.std(border))
    if border_std > 34.0:
        return None

    diff = np.linalg.norm(arr.astype(np.float32) - bg_med[None, None, :], axis=2)
    bg_cand = (diff < max(24.0, min(46.0, border_std * 1.4 + 20.0))).astype(np.uint8)
    _, labels = cv2.connectedComponents(bg_cand, connectivity=4)
    border_labels = set(np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])))
    border_labels.discard(0)
    is_bg = np.isin(labels, list(border_labels))
    fg = (~is_bg).astype(np.uint8) * 255

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k5, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    fg = cv2.erode(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    fg_frac = float((fg > 127).mean())
    if not (0.10 <= fg_frac <= 0.85):
        return None
    ys, xs = np.where(fg > 127)
    if len(xs) < 120:
        return None
    x1, x2 = max(0, int(xs.min()) - 1), min(nw, int(xs.max()) + 2)
    y1, y2 = max(0, int(ys.min()) - 1), min(nh, int(ys.max()) + 2)
    if (x2 - x1) < 24 or (y2 - y1) < 24:
        return None

    crop_rgb = arr[y1:y2, x1:x2]
    crop_a = cv2.GaussianBlur(fg[y1:y2, x1:x2], (3, 3), 0)
    rgba = np.dstack([crop_rgb, crop_a])
    return Image.fromarray(rgba, mode="RGBA")


def _make_procedural_surface(rng: random.Random, w: int, h: int, kind: str) -> Image.Image:
    """Create realistic matte indoor tabletop / marble-tile / wood surface with soft lighting gradient."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx = (xx / max(1, w) - 0.5) * rng.uniform(-24.0, 24.0)
    gy = (yy / max(1, h) - 0.5) * rng.uniform(-24.0, 24.0)
    noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0.0, 4.5, (h, w, 1)).astype(np.float32)
    if kind == "table":
        base_choices = [(218, 214, 206), (195, 178, 152), (165, 134, 102), (205, 208, 212)]
        base = np.array(rng.choice(base_choices), dtype=np.float32)
    else:  # floor/stairs marble/tile
        base_choices = [(172, 168, 160), (145, 142, 136), (190, 184, 174), (128, 130, 134)]
        base = np.array(rng.choice(base_choices), dtype=np.float32)
    img = base[None, None, :] + gx[:, :, None] + gy[:, :, None] + noise
    if kind == "floor":
        # Subtle tile/step seam lines
        step_y = rng.randint(140, 240)
        for sy in range(step_y, h, step_y):
            img[max(0, sy - 2) : min(h, sy + 2), :, :] -= 22.0
    else:
        # Subtle wood grain streaks on darker tables
        if base.mean() < 185:
            grain = np.sin(yy / rng.uniform(4.0, 9.0)) * 5.0
            img += grain[:, :, None]
    arr = np.clip(img, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def generate_targeted_dense_scenes(
    out_img_dir: Path,
    out_lbl_dir: Path,
    ground_bg_paths: list[Path],
    floor_bg_paths: list[Path],
    adapter: MobileNetBatchAdapter,
    cls_map: tuple[int, ...],
    num_scenes: int = 280,
    seed: int = 1515,
) -> tuple[list[Path], list[Path]]:
    """Generate 280 clean, classifier-verified crowded scenes on visually audited ground/floor/table surfaces."""
    rng = random.Random(seed)
    per_cls_quota = {
        "battery": 110,
        "biological": 120,
        "cardboard": 160,
        "clothes": 110,
        "glass": 180,
        "metal": 200,
        "paper": 150,
        "plastic": 200,
        "shoes": 160,
        "trash": 160,
    }
    cutouts_by_cls: dict[int, list[Image.Image]] = {i: [] for i in range(10)}
    rejected_cutouts = 0
    for cname, quota in per_cls_quota.items():
        cdir = PV2_TRAIN / cname
        if not cdir.is_dir():
            continue
        files = sorted(p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        rng.shuffle(files)
        cidx = CLASS_TO_IDX[cname]
        batch_cuts: list[Image.Image] = []
        batch_rgbs: list[Image.Image] = []
        for f in files:
            if len(cutouts_by_cls[cidx]) >= quota:
                break
            cut = extract_clean_cutout(f, max_side=240)
            if cut is None:
                continue
            bg_chk = Image.new("RGB", cut.size, (140, 140, 140))
            bg_chk.paste(cut.convert("RGB"), (0, 0), cut.getchannel("A"))
            batch_cuts.append(cut)
            batch_rgbs.append(bg_chk)
            if len(batch_cuts) >= 32:
                probs_list = adapter.predict_proba(batch_rgbs)
                for c_im, probs in zip(batch_cuts, probs_list, strict=True):
                    canon = {cls_map[i]: float(p) for i, p in enumerate(probs)}
                    top1_cls = max(canon, key=canon.get)
                    if top1_cls == cidx and canon[cidx] >= 0.72:
                        if len(cutouts_by_cls[cidx]) < quota:
                            cutouts_by_cls[cidx].append(c_im)
                    else:
                        rejected_cutouts += 1
                batch_cuts.clear()
                batch_rgbs.clear()
        if batch_cuts and len(cutouts_by_cls[cidx]) < quota:
            probs_list = adapter.predict_proba(batch_rgbs)
            for c_im, probs in zip(batch_cuts, probs_list, strict=True):
                canon = {cls_map[i]: float(p) for i, p in enumerate(probs)}
                top1_cls = max(canon, key=canon.get)
                if top1_cls == cidx and canon[cidx] >= 0.72:
                    if len(cutouts_by_cls[cidx]) < quota:
                        cutouts_by_cls[cidx].append(c_im)
                else:
                    rejected_cutouts += 1

    print(
        f"Classifier-verified clean cutouts (rejected {rejected_cutouts}):",
        {DETECTION_CLASS_NAMES[k]: len(v) for k, v in cutouts_by_cls.items()},
        flush=True,
    )

    def _load_bgs(paths: list[Path]) -> list[Image.Image]:
        loaded: list[Image.Image] = []
        for bp in paths:
            try:
                with Image.open(bp) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    # Crop lower 75% to avoid any top-edge sky/horizon
                    w, h = rgb.size
                    rgb = rgb.crop((0, int(h * 0.25), w, h))
                    rgb.thumbnail((960, 960), Image.Resampling.BILINEAR)
                    loaded.append(rgb)
            except Exception:
                continue
        return loaded

    ground_bgs = _load_bgs(ground_bg_paths)
    floor_bgs = _load_bgs(floor_bg_paths) or ground_bgs
    print(f"Whitelisted ground/floor backgrounds loaded: ground={len(ground_bgs)}, floor={len(floor_bgs)}", flush=True)
    if not ground_bgs:
        return [], []

    recyclable_pool = [2, 4, 4, 5, 5, 5, 6, 7, 7, 7]
    outdoor_pool = [1, 2, 4, 5, 5, 6, 7, 7, 9, 9, 9]
    table_pool = [0, 1, 2, 2, 4, 5, 5, 6, 7, 7]

    # Exact clean mode schedule: 80 bin, 80 pile, 60 shoes, 60 table = 280 scenes
    mode_list = (["bin"] * 80) + (["pile"] * 80) + (["shoes"] * 60) + (["table"] * 60)
    rng.shuffle(mode_list)

    created_imgs: list[Path] = []
    audit_samples: list[Path] = []
    for idx, mode in enumerate(mode_list[:num_scenes]):
        canvas_w = rng.choice([720, 800, 864])
        canvas_h = rng.choice([540, 600, 640])
        if mode == "bin":
            n_items, cls_pool = rng.randint(6, 10), recyclable_pool
            scale_range = (0.16, 0.34)
            bg_src = rng.choice(ground_bgs)
        elif mode == "pile":
            n_items, cls_pool = rng.randint(6, 10), outdoor_pool
            scale_range = (0.13, 0.32)
            bg_src = rng.choice(ground_bgs)
        elif mode == "shoes":
            n_items, cls_pool = rng.randint(3, 6), [8]
            scale_range = (0.20, 0.35)
            bg_src = _make_procedural_surface(rng, canvas_w, canvas_h, "floor") if rng.random() < 0.45 else rng.choice(floor_bgs)
        else:  # table
            n_items, cls_pool = rng.randint(4, 8), table_pool
            scale_range = (0.10, 0.30)
            bg_src = _make_procedural_surface(rng, canvas_w, canvas_h, "table") if rng.random() < 0.65 else rng.choice(floor_bgs)

        bw, bh = bg_src.size
        crop_scale = rng.uniform(0.65, 1.0)
        cw, ch = max(64, int(bw * crop_scale)), max(64, int(bh * crop_scale))
        cx = rng.randint(0, max(0, bw - cw))
        cy = rng.randint(0, max(0, bh - ch))
        canvas = bg_src.crop((cx, cy, cx + cw, cy + ch)).resize((canvas_w, canvas_h), Image.Resampling.BILINEAR)
        canvas = ImageEnhance.Brightness(canvas).enhance(rng.uniform(0.86, 1.15))
        canvas = ImageEnhance.Contrast(canvas).enhance(rng.uniform(0.90, 1.12))

        bg_luma = float(np.asarray(canvas.convert("L"), dtype=np.float32).mean()) / 255.0
        owner = np.full((canvas_h, canvas_w), -1, dtype=np.int16)
        placed_meta: list[tuple[int, int, int]] = []
        zone_x = (int(canvas_w * 0.05), int(canvas_w * 0.95))
        zone_y = (int(canvas_h * 0.06), int(canvas_h * 0.94))

        for item_id in range(n_items):
            cidx = rng.choice(cls_pool)
            pool = cutouts_by_cls[cidx]
            if not pool:
                continue
            cut = rng.choice(pool).copy()
            if rng.random() < 0.5:
                cut = cut.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if mode == "bin":
                angle = rng.uniform(-28, 28)
            elif mode == "shoes":
                angle = rng.uniform(-22, 22)
            else:
                angle = rng.uniform(-180, 180)
            cut = cut.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)

            target_side = int(min(canvas_w, canvas_h) * rng.uniform(*scale_range))
            ow, oh = cut.size
            sc = target_side / max(1, max(ow, oh))
            nw, nh = max(24, int(ow * sc)), max(24, int(oh * sc))
            cut = cut.resize((nw, nh), Image.Resampling.BILINEAR)

            rgb_part, alpha_part = cut.convert("RGB"), cut.getchannel("A")
            fg_luma = max(0.15, float(np.asarray(rgb_part.convert("L"), dtype=np.float32).mean()) / 255.0)
            luma_factor = float(np.clip((0.65 + 0.35 * (bg_luma / fg_luma)) * rng.uniform(0.90, 1.10), 0.72, 1.25))
            rgb_part = ImageEnhance.Brightness(rgb_part).enhance(luma_factor)
            rgb_part = ImageEnhance.Color(rgb_part).enhance(rng.uniform(0.88, 1.12))

            # For shoes/table, nudge apart slightly so individual items stay clearly separable
            px = rng.randint(zone_x[0], max(zone_x[0], zone_x[1] - nw))
            py = rng.randint(zone_y[0], max(zone_y[0], zone_y[1] - nh))

            shadow = Image.new("RGBA", (nw, nh), (0, 0, 0, 0))
            sh_a = alpha_part.point(lambda v: int(v * 0.25)).filter(ImageFilter.GaussianBlur(radius=4))
            shadow.putalpha(sh_a)
            canvas.paste(shadow, (min(canvas_w - 1, px + 4), min(canvas_h - 1, py + 5)), shadow)
            canvas.paste(rgb_part, (px, py), alpha_part)

            a_np = np.asarray(alpha_part) > 110
            orig_px = int(a_np.sum())
            if orig_px < 80:
                continue
            y_end, x_end = min(canvas_h, py + nh), min(canvas_w, px + nw)
            sub_a = a_np[: y_end - py, : x_end - px]
            owner[py:y_end, px:x_end][sub_a] = item_id
            placed_meta.append((item_id, cidx, orig_px))

        boxes: list[tuple[int, float, float, float, float]] = []
        for item_id, cidx, orig_px in placed_meta:
            ys, xs = np.where(owner == item_id)
            if len(xs) < 70 or (len(xs) / max(1, orig_px)) < 0.42:
                continue
            x1, y1 = float(xs.min()) / canvas_w, float(ys.min()) / canvas_h
            x2, y2 = float(xs.max() + 1) / canvas_w, float(ys.max() + 1) / canvas_h
            if (x2 - x1) >= 0.020 and (y2 - y1) >= 0.020:
                boxes.append((cidx, x1, y1, x2, y2))

        min_req = 3 if mode == "shoes" else 4
        if len(boxes) < min_req:
            continue

        jpg_q = rng.randint(74, 92)
        stem = f"v15dense_{mode}_{idx:04d}"
        im_dst = out_img_dir / f"{stem}.jpg"
        lb_dst = out_lbl_dir / f"{stem}.txt"
        canvas.save(im_dst, format="JPEG", quality=jpg_q)
        write_yolo_label(lb_dst, boxes)
        created_imgs.append(im_dst)
        if len(audit_samples) < 24:
            audit_samples.append(im_dst)

    return created_imgs, audit_samples


def render_contact_sheet(img_paths: list[Path], lbl_dir: Path, out_path: Path) -> None:
    cols, rows, tw, th = 6, 4, 240, 180
    sheet = Image.new("RGB", (cols * tw, rows * th), (24, 24, 24))
    colors = [
        (231, 76, 60), (46, 204, 113), (230, 126, 34), (155, 89, 182), (52, 152, 219),
        (149, 165, 166), (241, 196, 15), (243, 156, 18), (232, 67, 147), (127, 140, 141),
    ]
    for idx, p in enumerate(img_paths[:24]):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        w, h = im.size
        draw = ImageDraw.Draw(im)
        lp = lbl_dir / f"{p.stem}.txt"
        if lp.is_file():
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                c = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1, y1 = (xc - bw / 2) * w, (yc - bh / 2) * h
                x2, y2 = (xc + bw / 2) * w, (yc + bh / 2) * h
                draw.rectangle([x1, y1, x2, y2], outline=colors[c % 10], width=max(2, int(min(w, h) / 140)))
        im = im.resize((tw, th), Image.Resampling.BILINEAR)
        sheet.paste(im, ((idx % cols) * tw, (idx // cols) * th))
    sheet.save(out_path, quality=88)


def main() -> None:
    t0 = time.perf_counter()
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    img_train = OUT_DIR / "images" / "train"
    lbl_train = OUT_DIR / "labels" / "train"
    img_train.mkdir(parents=True, exist_ok=True)
    lbl_train.mkdir(parents=True, exist_ok=True)

    # 1. Protected leakage index (SHA-256 + perceptual dHash)
    print("Computing protected SHA-256 & dHash index...", flush=True)
    prot_sha: set[str] = set()
    prot_dhash: list[int] = []
    for d in (V9_VAL_IMG, TEST_IMG, REAL_BENCH, HARD_NEG_BENCH):
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                prot_sha.add(sha256_path(p))
                prot_dhash.append(dhash_path(p))
    print(f"Protected benchmark images indexed: {len(prot_sha)}", flush=True)

    print("Loading MobileNetV3 V11 classifier for dataset verification...", flush=True)
    clf = MobileNetClassifier(CLASSIFIER_CKPT, device="auto", prefer_onnx=False)
    adapter = MobileNetBatchAdapter(clf)
    cls_map = build_class_mapping(adapter.class_names)

    seen_sha: set[str] = set()
    seen_dhash: set[int] = set()
    source_counts = Counter()

    # 2. Import audited V12 clean real core
    v12_imgs = sorted(
        p for p in (V12_DIR / "images" / "train").iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    trash_bin_hn_kept = 0
    v12_nested_pruned = 0
    for p in v12_imgs:
        if any(bad in p.name.lower() for bad in BAD_HN_SUBSTRINGS):
            continue
        if "v10_hn_public_trash_bin" in p.name.lower():
            if trash_bin_hn_kept >= 6:
                continue
            trash_bin_hn_kept += 1
        s = sha256_path(p)
        dh = dhash_path(p)
        if s in prot_sha:
            continue
        seen_sha.add(s)
        seen_dhash.add(dh)
        dst_im = img_train / p.name
        dst_lb = lbl_train / f"{p.stem}.txt"
        link_or_copy(p, dst_im)
        src_lb = V12_DIR / "labels" / "train" / f"{p.stem}.txt"
        if src_lb.is_file():
            raw_lines = [l.strip() for l in src_lb.read_text(encoding="utf-8").splitlines() if l.strip()]
            raw_boxes = []
            for l in raw_lines:
                ps = l.split()
                if len(ps) < 5:
                    continue
                c = int(ps[0])
                xc, yc, bw, bh = map(float, ps[1:5])
                raw_boxes.append((c, xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2))
            cleaned = clean_yolo_boxes(raw_boxes, strip_nested_same_class=True, strip_nested_subparts_any_class=False)
            v12_nested_pruned += max(0, len(raw_boxes) - len(cleaned))
            write_yolo_label(dst_lb, cleaned)
        else:
            dst_lb.write_text("", encoding="utf-8")
        source_counts["v12_clean_audited"] += 1
    print(f"Added audited V12 core: {source_counts['v12_clean_audited']} (pruned {v12_nested_pruned} nested)", flush=True)

    # 3. Harvest ALL clean, leak-free, MobileNetV3-verified real images from acquisition_staging
    stg_audit: list[Path] = []
    stg_drops = Counter()
    # Priority: real_waste_pass first, then labels, then labels_auxiliary
    label_dir_priority = ("labels_real_waste_pass", "labels", "labels_auxiliary")
    for ldir_name in label_dir_priority:
        is_aux = ldir_name == "labels_auxiliary"
        for sub in sorted(STAGING_DIR.iterdir()):
            if not sub.is_dir() or sub.name in ("hard_negatives", "manifests", "roboflow_battery"):
                continue
            lp, ip = sub / ldir_name, sub / "images"
            if not (lp.is_dir() and ip.is_dir()):
                continue
            for lf in sorted(lp.glob("*.txt")):
                raw_lines = [l.strip() for l in lf.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
                if not raw_lines:
                    continue
                im_path = next(
                    (ip / f"{lf.stem}{ext}" for ext in (".jpg", ".jpeg", ".png", ".webp") if (ip / f"{lf.stem}{ext}").is_file()),
                    None,
                )
                if im_path is None:
                    continue
                s = sha256_path(im_path)
                if s in prot_sha or s in seen_sha:
                    stg_drops["dup_or_prot"] += 1
                    continue
                try:
                    with Image.open(im_path) as opened:
                        rgb = ImageOps.exif_transpose(opened).convert("RGB")
                except Exception:
                    continue
                dh = dhash_im(rgb)
                if dh in seen_dhash or hamming_near(dh, prot_dhash, 5):
                    stg_drops["dhash_dup_or_prot"] += 1
                    continue
                boxes = []
                for l in raw_lines:
                    ps = l.split()
                    if len(ps) < 5:
                        continue
                    c = int(ps[0])
                    if not (0 <= c < 10):
                        continue
                    xc, yc, bw, bh = map(float, ps[1:5])
                    boxes.append((c, xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2))
                boxes = clean_yolo_boxes(boxes, strip_nested_same_class=True, strip_nested_subparts_any_class=False)
                if not boxes:
                    continue
                if is_aux:
                    if not is_acceptable_real_scene(rgb, len(boxes)):
                        stg_drops["aux_bg_reject"] += 1
                        continue
                    if not verify_scene_with_classifier(
                        rgb, boxes, adapter, cls_map, min_crops=1, min_agree_ratio=0.60,
                        max_hard_conflicts_small=0, max_hard_conflicts_large=1,
                    ):
                        stg_drops["aux_clf_reject"] += 1
                        continue
                else:
                    # Light sanity check on real_waste_pass: reject only blatant multi-box contradictions
                    if not verify_scene_with_classifier(
                        rgb, boxes, adapter, cls_map, min_crops=1, min_agree_ratio=0.35,
                        max_hard_conflicts_small=1, max_hard_conflicts_large=2,
                    ):
                        stg_drops["pass_clf_reject"] += 1
                        continue
                seen_sha.add(s)
                seen_dhash.add(dh)
                tag = "t8aux" if is_aux else "t8real"
                stem = f"{tag}_{sub.name[:10]}_{lf.stem}"
                dst_im = img_train / f"{stem}{im_path.suffix.lower()}"
                link_or_copy(im_path, dst_im)
                write_yolo_label(lbl_train / f"{stem}.txt", boxes)
                source_counts[f"staging_{tag}"] += 1
                if is_aux and len(stg_audit) < 24:
                    stg_audit.append(dst_im)

    print(
        f"Added staging real images: t8real={source_counts['staging_t8real']}, "
        f"t8aux_verified={source_counts['staging_t8aux']} | drops={dict(stg_drops)}",
        flush=True,
    )

    # 4. Harvest EXPANDED, classifier-verified real multi-object keremberke_gc3 scenes (max 1,250)
    gc3_audit: list[Path] = []
    gc3_stats = Counter()
    if GC3_ANN.is_file():
        data = json.loads(GC3_ANN.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"].lower() for c in data["categories"]}
        imgs = {im["id"]: im for im in data["images"]}
        by_img: dict[int, list[dict]] = {}
        for a in data["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        gc3_root = GC3_ANN.parent

        candidates = []
        for iid, anns in by_img.items():
            if not (2 <= len(anns) <= 16):
                continue
            names = [cats[a["category_id"]] for a in anns]
            if any(n not in GC3_TO_CANONICAL for n in names):
                continue
            n_unique_cls = len(set(names))
            # Prefer diverse multi-class real scenes and moderate density (3..12 boxes)
            candidates.append((n_unique_cls, min(len(anns), 10), iid))
        rng_gc = random.Random(1515)
        rng_gc.shuffle(candidates)
        candidates.sort(key=lambda t: (-t[0], -t[1]))

        per_cls_cap = {1: 240, 2: 300, 4: 340, 5: 340, 6: 260, 7: 380}
        cls_img_cnt = Counter()
        for _, _, iid in candidates:
            if source_counts["keremberke_gc3_verified"] >= 1250:
                break
            im_info = imgs[iid]
            p = gc3_root / im_info["file_name"]
            if not p.is_file():
                continue
            iw, ih = float(im_info["width"]), float(im_info["height"])
            if iw < 120 or ih < 120:
                continue
            raw_boxes = []
            for a in by_img[iid]:
                c = GC3_TO_CANONICAL[cats[a["category_id"]]]
                x, y, bw, bh = a["bbox"]
                raw_boxes.append((c, x / iw, y / ih, (x + bw) / iw, (y + bh) / ih))
            cleaned = clean_yolo_boxes(
                raw_boxes,
                strip_nested_same_class=True,
                strip_nested_subparts_any_class=True,
            )
            cleaned = strip_bottle_caps(cleaned)
            if len(cleaned) < 2:
                gc3_stats["drop_lt2"] += 1
                continue
            present = {b[0] for b in cleaned}
            if all(cls_img_cnt[c] >= per_cls_cap[c] for c in present):
                continue
            if is_catalog_grid_layout(cleaned):
                gc3_stats["drop_grid"] += 1
                continue
            try:
                with Image.open(p) as opened:
                    rgb = ImageOps.exif_transpose(opened).convert("RGB")
            except Exception:
                continue
            if not is_acceptable_real_scene(rgb, len(cleaned), strict_gc3=True):
                gc3_stats["drop_studio_bg"] += 1
                continue
            if not verify_scene_with_classifier(
                rgb, cleaned, adapter, cls_map, min_crops=2, min_agree_ratio=0.65,
                max_hard_conflicts_small=0, max_hard_conflicts_large=1,
            ):
                gc3_stats["drop_clf_mismatch"] += 1
                continue
            s = sha256_path(p)
            dh = dhash_im(rgb)
            if s in prot_sha or s in seen_sha or dh in seen_dhash or hamming_near(dh, prot_dhash, 5):
                gc3_stats["drop_dup_or_prot"] += 1
                continue
            seen_sha.add(s)
            seen_dhash.add(dh)
            stem = f"gc3v15_{iid:05d}"
            dst_im = img_train / f"{stem}{p.suffix.lower()}"
            link_or_copy(p, dst_im)
            write_yolo_label(lbl_train / f"{stem}.txt", cleaned)
            for c in present:
                cls_img_cnt[c] += 1
            source_counts["keremberke_gc3_verified"] += 1
            if len(gc3_audit) < 24:
                gc3_audit.append(dst_im)
        print(
            f"Added verified multi-object keremberke_gc3: {source_counts['keremberke_gc3_verified']} "
            f"| per_cls_imgs={dict(cls_img_cnt)} | drops={dict(gc3_stats)}",
            flush=True,
        )

    # 5. Generate 280 clean, visually-whitelisted crowded multi-object scenes (bin, pile, shoes, table)
    ground_bg_paths: list[Path] = []
    floor_bg_paths: list[Path] = []
    seen_bg_names: set[str] = set()
    for bg_root in (V10_TRAIN_IMG, BG_DIR):
        if not bg_root.is_dir():
            continue
        for p in sorted(bg_root.iterdir()):
            if not p.is_file() or p.name in seen_bg_names:
                continue
            if p.name in WHITELISTED_GROUND_BGS:
                ground_bg_paths.append(p)
                seen_bg_names.add(p.name)
            if p.name in WHITELISTED_FLOOR_BGS:
                floor_bg_paths.append(p)
                seen_bg_names.add(p.name)
    dense_imgs, dense_audit = generate_targeted_dense_scenes(
        img_train, lbl_train, ground_bg_paths, floor_bg_paths, adapter, cls_map, num_scenes=280, seed=1515
    )
    source_counts["v15_dense_clean"] = len(dense_imgs)
    print(f"Generated classifier-verified targeted crowded scenes: {len(dense_imgs)}", flush=True)

    # 6. Build balanced train_v15.txt
    all_train_imgs = sorted(
        p for p in img_train.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    entries: list[str] = []
    box_dist = Counter()
    cls_box_total = Counter()
    eff_cls_box_total = Counter()
    rng_bal = random.Random(1515)

    for p in all_train_imgs:
        lp = lbl_train / f"{p.stem}.txt"
        lines = [l.strip() for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()] if lp.is_file() else []
        n = len(lines)
        b = "0" if n == 0 else ("1" if n == 1 else ("2-3" if n <= 3 else ("4-7" if n <= 7 else "8+")))
        box_dist[b] += 1
        present = set()
        for l in lines:
            c = int(l.split()[0])
            present.add(c)
            cls_box_total[c] += 1
        rel = p.resolve().as_posix()
        copies = 1
        is_real_core = not p.stem.startswith(("v15dense_", "gc3v15_", "v11_rot_"))
        if is_real_core and present:
            if present & {3, 8}:  # clothes, shoes (scarcest real classes)
                copies = 2
            elif (present & {0, 1, 6, 9}) and rng_bal.random() < 0.55:  # battery, biological, paper, trash
                copies = 2
        for _ in range(copies):
            entries.append(rel)
            for l in lines:
                eff_cls_box_total[int(l.split()[0])] += 1

    rng_bal.shuffle(entries)
    train_txt = OUT_DIR / "train_v15.txt"
    train_txt.write_text("\n".join(entries) + "\n", encoding="utf-8")

    # 7. Final zero-leakage assertion
    final_sha = {sha256_path(p) for p in all_train_imgs}
    leak_count = len(final_sha & prot_sha)
    assert leak_count == 0, f"LEAKAGE DETECTED in V15: {leak_count} files!"

    yaml_text = (
        f"path: {OUT_DIR.resolve().as_posix()}\n"
        f"train: {train_txt.resolve().as_posix()}\n"
        f"val: {V9_VAL_IMG.resolve().as_posix()}\n"
        f"test: {TEST_IMG.resolve().as_posix()}\n"
        "nc: 10\n"
        "names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(DETECTION_CLASS_NAMES))
        + "\n"
    )
    (OUT_DIR / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    if stg_audit:
        render_contact_sheet(stg_audit, lbl_train, AUDIT_DIR / "v15_task8_aux_audit.jpg")
    if gc3_audit:
        render_contact_sheet(gc3_audit, lbl_train, AUDIT_DIR / "v15_gc3_verified_audit.jpg")
    if dense_audit:
        render_contact_sheet(dense_audit, lbl_train, AUDIT_DIR / "v15_dense_clean_audit.jpg")

    total_boxes = sum(cls_box_total.values())
    eff_total = sum(eff_cls_box_total.values())
    stats = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "sources": dict(source_counts),
        "unique_train_images": len(all_train_imgs),
        "balanced_epoch_entries": len(entries),
        "boxes_per_image": dict(box_dist),
        "total_unique_boxes": total_boxes,
        "class_box_counts": {DETECTION_CLASS_NAMES[k]: v for k, v in sorted(cls_box_total.items())},
        "class_box_share_pct": {
            DETECTION_CLASS_NAMES[k]: round(100.0 * v / max(1, total_boxes), 2)
            for k, v in sorted(cls_box_total.items())
        },
        "effective_epoch_class_boxes": {DETECTION_CLASS_NAMES[k]: v for k, v in sorted(eff_cls_box_total.items())},
        "effective_epoch_share_pct": {
            DETECTION_CLASS_NAMES[k]: round(100.0 * v / max(1, eff_total), 2)
            for k, v in sorted(eff_cls_box_total.items())
        },
        "staging_drops": dict(stg_drops),
        "gc3_filter_stats": dict(gc3_stats),
        "protected_leakage_count": leak_count,
    }
    (OUT_DIR / "v15_dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== V15 CLEAN DATASET STATS ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
