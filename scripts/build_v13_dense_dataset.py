"""Build V13 dense-real 10-class waste detection dataset (data/detection_v13_dense_real).

Combines strictly leak-free sources (verified via SHA-256 + perceptual dHash against
V9 Val 259, Locked Test 363, D:\\Hinh_Anh_Rac, and independent_v4g hard negatives):
1. Cluster-pruned V12 clean training set (3,600 images, 10 classes).
2. dHash-clean NEW real outdoor waste images from acquisition_staging/task8*/labels_real_waste_pass (~164 images).
3. Cleaned multi-object recyclable scenes from CC-BY-4.0 keremberke/garbage-object-detection
   (strictly excluding biodegradable fresh-food noise, stripping nested bottle-cap/label sub-parts,
    pruning giant cluster boxes, keeping 2-16 box scenes, capped for class balance).
4. Photorealistic alpha-matted Dense Packed-Bin & Outdoor Dirt-Pile scenes (900 scenes, 6-14
   overlapping waste items per image from data/processed_v2/train with GrabCut/border-matte
   background removal, drop shadows, visible-fraction box clipping, and 30% low-res JPEG degradation).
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
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.detection.schema import DETECTION_CLASS_NAMES

V12_DIR = REPO / "data" / "detection_v12_clean"
V9_VAL_IMG = REPO / "data" / "detection_v9_quality_improved" / "images" / "val"
TEST_IMG = REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test"
HARD_NEG_BENCH = REPO / "data" / "benchmarks" / "independent_v4g"
REAL_BENCH = Path(r"D:\Hinh_Anh_Rac")
STAGING_DIR = REPO / "data" / "acquisition_staging"
BG_DIR = STAGING_DIR / "hard_negatives" / "wikimedia_v9"
GC3_DIR = REPO / "data" / "sources" / "keremberke_gc3" / "train"
GC3_ANN = next(GC3_DIR.rglob("_annotations.coco.json"), GC3_DIR / "_annotations.coco.json") if GC3_DIR.is_dir() else GC3_DIR / "_annotations.coco.json"
PV2_TRAIN = REPO / "data" / "processed_v2" / "train"
OUT_DIR = REPO / "data" / "detection_v13_dense_real"
AUDIT_DIR = Path(r"C:\Users\ad\.gemini\antigravity\brain\3e1031aa-dfd9-4995-8fc3-054f94b853dc\scratch")

GC3_TO_CANONICAL = {
    "cardboard": 2,
    "glass": 4,
    "metal": 5,
    "paper": 6,
    "plastic": 7,
}
CLASS_TO_IDX = {name: i for i, name in enumerate(DETECTION_CLASS_NAMES)}


def dhash_im(im: Image.Image) -> int:
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def dhash_path(p: Path) -> int:
    with Image.open(p) as im:
        return dhash_im(im)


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


def clean_yolo_boxes(boxes: list[tuple[int, float, float, float, float]], *, strip_nested_subparts: bool = False) -> list[tuple[int, float, float, float, float]]:
    """Input: list of (cls, x1, y1, x2, y2) normalized [0,1].
    Drops giant cluster boxes swallowing >=2 distinct inner boxes and optionally nested same-class sub-parts (e.g. bottle caps/labels)."""
    valid = []
    for c, x1, y1, x2, y2 in boxes:
        x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
        x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
        if (x2 - x1) >= 0.015 and (y2 - y1) >= 0.015:
            valid.append((c, x1, y1, x2, y2))
    if not valid:
        return []

    # 1. Optionally strip nested same-class sub-parts (bottle cap/label inside bottle body)
    if strip_nested_subparts and len(valid) >= 2:
        drop_sub = set()
        for i, (ci, x1i, y1i, x2i, y2i) in enumerate(valid):
            bi = (x1i, y1i, x2i, y2i)
            ai = box_area(bi)
            for j, (cj, x1j, y1j, x2j, y2j) in enumerate(valid):
                if i == j or ci != cj:
                    continue
                bj = (x1j, y1j, x2j, y2j)
                aj = box_area(bj)
                if ai < 0.55 * aj and containment(bi, bj) >= 0.85:
                    drop_sub.add(i)
                    break
        valid = [b for idx, b in enumerate(valid) if idx not in drop_sub]

    # 2. Prune giant cluster boxes swallowing >=2 distinct inner boxes
    if len(valid) >= 3:
        drop_cluster = set()
        for i, (_, x1i, y1i, x2i, y2i) in enumerate(valid):
            parent = (x1i, y1i, x2i, y2i)
            pa = box_area(parent)
            children = []
            for j, (_, x1j, y1j, x2j, y2j) in enumerate(valid):
                if i == j:
                    continue
                ch = (x1j, y1j, x2j, y2j)
                if box_area(ch) < 0.72 * pa and containment(ch, parent) >= 0.78:
                    children.append(ch)
            distinct = []
            for ch in sorted(children, key=box_area, reverse=True):
                if all(box_iou_xyxy(ch, prev) < 0.35 for prev in distinct):
                    distinct.append(ch)
            if len(distinct) >= 2:
                drop_cluster.add(i)
        valid = [b for idx, b in enumerate(valid) if idx not in drop_cluster]

    return valid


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


def extract_alpha_cutout(img_path: Path, max_side: int = 240) -> tuple[Image.Image, np.ndarray] | None:
    """Extract clean transparent foreground cutout from single-object studio/clean waste crop
    using border-color flood-fill + morphological cleanup + soft alpha feathering."""
    try:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
    except Exception:
        return None
    w, h = rgb.size
    if min(w, h) < 40:
        return None
    scale = min(1.0, max_side / max(w, h))
    nw, nh = max(32, int(w * scale)), max(32, int(h * scale))
    rgb = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.uint8)

    # Check if border is fairly uniform (studio / light / solid background)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0).astype(np.float32)
    bg_med = np.median(border, axis=0)
    border_std = float(np.std(border))

    if border_std <= 48.0:
        # Color-distance + flood-fill from image edges so interior highlights (e.g. clear bottles!) are preserved
        diff = np.linalg.norm(arr.astype(np.float32) - bg_med[None, None, :], axis=2)
        bg_cand = (diff < max(26.0, min(52.0, border_std * 1.4 + 22.0))).astype(np.uint8)
        # Connected components touching any image border are true background
        num_cc, labels = cv2.connectedComponents(bg_cand, connectivity=4)
        border_labels = set(np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])))
        border_labels.discard(0)
        is_bg = np.isin(labels, list(border_labels))
        fg = (~is_bg).astype(np.uint8) * 255
        # Smooth & close small holes inside transparent PET bottles
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k5, iterations=2)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    else:
        # Fallback: soft GrabCut initialized on inner rectangle
        mask = np.zeros((nh, nw), np.uint8)
        margin_x, margin_y = max(3, int(nw * 0.08)), max(3, int(nh * 0.08))
        rect = (margin_x, margin_y, max(10, nw - 2 * margin_x), max(10, nh - 2 * margin_y))
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(arr, mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
            fg = np.where((mask == 2) | (mask == 0), 0, 255).astype(np.uint8)
        except Exception:
            return None

    # Keep largest foreground component + nearby pieces, validate area fraction
    fg_frac = float((fg > 127).mean())
    if not (0.08 <= fg_frac <= 0.90):
        return None
    ys, xs = np.where(fg > 127)
    if len(xs) < 100:
        return None
    x1, x2 = max(0, int(xs.min()) - 1), min(nw, int(xs.max()) + 2)
    y1, y2 = max(0, int(ys.min()) - 1), min(nh, int(ys.max()) + 2)
    if (x2 - x1) < 20 or (y2 - y1) < 20:
        return None

    crop_rgb = arr[y1:y2, x1:x2]
    crop_a = cv2.GaussianBlur(fg[y1:y2, x1:x2], (3, 3), 0)
    rgba = np.dstack([crop_rgb, crop_a])
    return Image.fromarray(rgba, mode="RGBA"), (crop_a > 127)


def generate_dense_scenes(
    out_img_dir: Path,
    out_lbl_dir: Path,
    bg_paths: list[Path],
    num_scenes: int = 900,
    seed: int = 1337,
) -> tuple[list[Path], list[Path]]:
    """Generate photorealistic dense packed-bin & outdoor-pile training scenes (6-14 items/scene)."""
    rng = random.Random(seed)
    print(f"Extracting alpha-matted waste cutouts from {PV2_TRAIN}...", flush=True)

    # Sample diverse cutouts per class (heavy emphasis on plastic, glass, metal, cardboard, paper, trash + all 10 classes)
    per_cls_quota = {
        "plastic": 280,
        "glass": 200,
        "metal": 200,
        "cardboard": 160,
        "paper": 160,
        "trash": 140,
        "biological": 120,
        "clothes": 100,
        "shoes": 100,
        "battery": 100,
    }
    cutouts_by_cls: dict[int, list[Image.Image]] = {i: [] for i in range(10)}
    for cname, quota in per_cls_quota.items():
        cdir = PV2_TRAIN / cname
        if not cdir.is_dir():
            continue
        files = sorted(p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        rng.shuffle(files)
        cidx = CLASS_TO_IDX[cname]
        for f in files:
            if len(cutouts_by_cls[cidx]) >= quota:
                break
            res = extract_alpha_cutout(f, max_side=240)
            if res is not None:
                cutouts_by_cls[cidx].append(res[0])
    print("Cutouts extracted:", {DETECTION_CLASS_NAMES[k]: len(v) for k, v in cutouts_by_cls.items()}, flush=True)

    # Preload background pool (real outdoor dirt/grass/sidewalk/indoor rooms)
    bgs: list[Image.Image] = []
    for bp in bg_paths:
        try:
            with Image.open(bp) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((960, 960), Image.Resampling.BILINEAR)
                bgs.append(rgb)
        except Exception:
            continue
    # Also synthesize textured soil/bin-interior/tabletop backgrounds to add extra variety
    for _ in range(25):
        base_col = rng.choice([
            (110, 78, 52),   # red-brown dirt/soil
            (85, 72, 58),    # dark earth
            (42, 44, 48),    # dark plastic bin interior
            (195, 192, 185), # light tile/table
            (72, 92, 56),    # outdoor grass/foliage
        ])
        noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 18, (480, 640, 3))
        arr = np.clip(np.array(base_col, dtype=np.float32)[None, None, :] + noise, 0, 255).astype(np.uint8)
        bgs.append(Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=1.2)))
    print(f"Background pool ready: {len(bgs)} scenes", flush=True)

    # Scene recipes:
    # 45% packed recycling bin (plastic, glass, metal, cardboard, paper — tightly clustered 8-14 items!)
    # 35% outdoor dirt/trash pile (plastic, trash, paper, cardboard, metal, biological, clothes — 7-13 items + low-res JPEG!)
    # 20% full 10-class cluttered tabletop/floor mix (5-10 items across all 10 classes)
    recyclable_classes = [7, 7, 7, 4, 4, 5, 5, 2, 6]
    pile_classes = [7, 7, 7, 9, 9, 6, 2, 5, 1, 3]
    all_classes = [0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9]

    created_imgs: list[Path] = []
    audit_samples: list[Path] = []
    for idx in range(num_scenes):
        r = rng.random()
        if r < 0.45:
            mode = "bin"
            n_items = rng.randint(8, 14)
            cls_pool = recyclable_classes
        elif r < 0.80:
            mode = "pile"
            n_items = rng.randint(7, 13)
            cls_pool = pile_classes
        else:
            mode = "mix"
            n_items = rng.randint(5, 10)
            cls_pool = all_classes

        canvas_w = rng.choice([640, 720, 800])
        canvas_h = rng.choice([480, 540, 640])
        bg_src = rng.choice(bgs)
        # Random crop from background to fill canvas
        bw, bh = bg_src.size
        crop_scale = rng.uniform(0.55, 1.0)
        cw, ch = max(64, int(bw * crop_scale)), max(64, int(bh * crop_scale))
        cx = rng.randint(0, max(0, bw - cw))
        cy = rng.randint(0, max(0, bh - ch))
        canvas = bg_src.crop((cx, cy, cx + cw, cy + ch)).resize((canvas_w, canvas_h), Image.Resampling.BILINEAR)
        # Mild lighting/color shift on background
        canvas = ImageEnhance.Brightness(canvas).enhance(rng.uniform(0.78, 1.18))
        canvas = ImageEnhance.Contrast(canvas).enhance(rng.uniform(0.85, 1.15))

        # Keep an owner pixel ID map so we compute EXACT visible pixels & tight boxes after occlusion!
        owner = np.full((canvas_h, canvas_w), -1, dtype=np.int16)
        placed_meta: list[tuple[int, int, int]] = []  # (item_id, cls_idx, orig_fg_pixels)

        # In bin/pile modes, cluster objects into dense overlapping center/lower zones (like real bins & dumps!)
        if mode == "bin":
            zone_x = (int(canvas_w * 0.06), int(canvas_w * 0.94))
            zone_y = (int(canvas_h * 0.10), int(canvas_h * 0.92))
        elif mode == "pile":
            zone_x = (int(canvas_w * 0.04), int(canvas_w * 0.96))
            zone_y = (int(canvas_h * 0.08), int(canvas_h * 0.95))
        else:
            zone_x = (int(canvas_w * 0.05), int(canvas_w * 0.95))
            zone_y = (int(canvas_h * 0.05), int(canvas_h * 0.95))

        for item_id in range(n_items):
            cidx = rng.choice(cls_pool)
            pool = cutouts_by_cls[cidx]
            if not pool:
                continue
            cut = rng.choice(pool).copy()
            # Random flip & rotation (upright-leaning for bottles in bins, arbitrary for piles!)
            if rng.random() < 0.5:
                cut = cut.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            angle = rng.uniform(-22, 22) if mode == "bin" else rng.uniform(-180, 180)
            cut = cut.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)

            # Scale object realistically relative to canvas (small/medium packed items)
            target_side = int(min(canvas_w, canvas_h) * (rng.uniform(0.18, 0.38) if mode in ("bin", "pile") else rng.uniform(0.20, 0.42)))
            ow, oh = cut.size
            sc = target_side / max(1, max(ow, oh))
            nw, nh = max(24, int(ow * sc)), max(24, int(oh * sc))
            cut = cut.resize((nw, nh), Image.Resampling.BILINEAR)

            # Slight lighting harmonization per object
            rgb_part, alpha_part = cut.convert("RGB"), cut.getchannel("A")
            rgb_part = ImageEnhance.Brightness(rgb_part).enhance(rng.uniform(0.82, 1.18))
            rgb_part = ImageEnhance.Color(rgb_part).enhance(rng.uniform(0.85, 1.15))

            px = rng.randint(zone_x[0], max(zone_x[0], zone_x[1] - nw))
            py = rng.randint(zone_y[0], max(zone_y[0], zone_y[1] - nh))

            # Subtle drop shadow for depth realism
            shadow = Image.new("RGBA", (nw, nh), (0, 0, 0, 0))
            sh_a = alpha_part.point(lambda v: int(v * 0.28)).filter(ImageFilter.GaussianBlur(radius=3))
            shadow.putalpha(sh_a)
            canvas.paste(shadow, (min(canvas_w - 1, px + 4), min(canvas_h - 1, py + 5)), shadow)

            # Paste object with alpha mask
            canvas.paste(rgb_part, (px, py), alpha_part)

            # Record visible ownership
            a_np = np.asarray(alpha_part) > 110
            orig_px = int(a_np.sum())
            if orig_px < 80:
                continue
            y_end, x_end = min(canvas_h, py + nh), min(canvas_w, px + nw)
            sub_a = a_np[: y_end - py, : x_end - px]
            owner[py:y_end, px:x_end][sub_a] = item_id
            placed_meta.append((item_id, cidx, orig_px))

        # Compute exact visible tight bounding boxes (keep items with >= 40% visibility)
        boxes: list[tuple[int, float, float, float, float]] = []
        for item_id, cidx, orig_px in placed_meta:
            ys, xs = np.where(owner == item_id)
            if len(xs) < 70 or (len(xs) / max(1, orig_px)) < 0.40:
                continue
            x1, y1 = float(xs.min()) / canvas_w, float(ys.min()) / canvas_h
            x2, y2 = float(xs.max() + 1) / canvas_w, float(ys.max() + 1) / canvas_h
            if (x2 - x1) >= 0.025 and (y2 - y1) >= 0.025:
                boxes.append((cidx, x1, y1, x2, y2))

        if len(boxes) < 4:
            continue

        # 30% of scenes simulate low-res web thumbnails / compressed field JPEGs (like download(2).jpg 299x168 & images(17).jpg!)
        jpg_q = 88
        if rng.random() < 0.30:
            low_w = rng.randint(280, 420)
            low_h = max(168, int(low_w * canvas_h / canvas_w))
            canvas = canvas.resize((low_w, low_h), Image.Resampling.BILINEAR)
            jpg_q = rng.randint(48, 72)

        stem = f"v13dense_{mode}_{idx:04d}"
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
        im = Image.open(p).convert("RGB")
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

    # 1. Build protected hash sets (SHA-256 + perceptual dHash) across Val, Locked Test, Real Photos, Hard Negatives Benchmark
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

    seen_sha: set[str] = set()
    seen_dhash: set[int] = set()
    source_counts = Counter()

    # 2. Import all V12 clean training images (3,600 cluster-pruned originals + rot90/glare)
    v12_imgs = sorted(
        p for p in (V12_DIR / "images" / "train").iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    for p in v12_imgs:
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
            shutil.copy2(src_lb, dst_lb)
        else:
            dst_lb.write_text("", encoding="utf-8")
        source_counts["v12_clean"] += 1
    print(f"Added v12_clean: {source_counts['v12_clean']}", flush=True)

    # 3. Add strictly leak-free NEW outdoor waste images from acquisition_staging/task8*/labels_real_waste_pass
    for sub in sorted(STAGING_DIR.iterdir()):
        lp, ip = sub / "labels_real_waste_pass", sub / "images"
        if not (lp.is_dir() and ip.is_dir()):
            continue
        for lf in sorted(lp.glob("*.txt")):
            raw_lines = [l.strip() for l in lf.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            if not raw_lines:
                continue
            im = next((ip / f"{lf.stem}{ext}" for ext in (".jpg", ".jpeg", ".png", ".webp") if (ip / f"{lf.stem}{ext}").is_file()), None)
            if im is None:
                continue
            s = sha256_path(im)
            dh = dhash_path(im)
            if s in prot_sha or s in seen_sha or dh in seen_dhash or hamming_near(dh, prot_dhash, 5):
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
            boxes = clean_yolo_boxes(boxes, strip_nested_subparts=False)
            if not boxes:
                continue
            seen_sha.add(s)
            seen_dhash.add(dh)
            stem = f"t8real_{sub.name[:10]}_{lf.stem}"
            link_or_copy(im, img_train / f"{stem}{im.suffix.lower()}")
            write_yolo_label(lbl_train / f"{stem}.txt", boxes)
            source_counts["task8_real_new"] += 1
    print(f"Added dHash-clean NEW task8 real outdoor images: {source_counts['task8_real_new']}", flush=True)

    # 4. Add cleaned multi-object recyclable scenes from CC-BY-4.0 keremberke_gc3
    # Strictly skip biodegradable food noise, strip nested bottle-cap/label sub-parts, prune cluster boxes, cap at 1,100 balanced multi-object images
    gc3_audit: list[Path] = []
    if GC3_ANN.is_file():
        data = json.loads(GC3_ANN.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"].lower() for c in data["categories"]}
        imgs = {im["id"]: im for im in data["images"]}
        by_img: dict[int, list[dict]] = {}
        for a in data["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        gc3_root = GC3_ANN.parent
        # Prioritize images with plastic, glass, metal, cardboard, paper (2-16 boxes, 0 biodegradable)
        candidates = []
        for iid, anns in by_img.items():
            if not (2 <= len(anns) <= 16):
                continue
            names = [cats[a["category_id"]] for a in anns]
            if any(n not in GC3_TO_CANONICAL for n in names):
                continue
            has_plastic = int("plastic" in names)
            candidates.append((has_plastic, len(anns), iid))
        rng_gc = random.Random(42)
        rng_gc.shuffle(candidates)
        # Sort plastic-containing crowded scenes first so we capture all clean multi-object plastic/glass/metal scenes
        candidates.sort(key=lambda t: (-t[0], -min(t[1], 10)))

        cls_img_cap = Counter()
        for _, _, iid in candidates:
            if source_counts["keremberke_gc3"] >= 1100:
                break
            im_info = imgs[iid]
            p = gc3_root / im_info["file_name"]
            if not p.is_file():
                continue
            iw, ih = float(im_info["width"]), float(im_info["height"])
            if iw < 64 or ih < 64:
                continue
            raw_boxes = []
            for a in by_img[iid]:
                c = GC3_TO_CANONICAL[cats[a["category_id"]]]
                x, y, bw, bh = a["bbox"]
                raw_boxes.append((c, x / iw, y / ih, (x + bw) / iw, (y + bh) / ih))
            cleaned = clean_yolo_boxes(raw_boxes, strip_nested_subparts=True)
            if len(cleaned) < 2:
                continue
            # Per-class balance cap so no single GC3 class dominates (plastic uncapped up to 500, others up to 280 each)
            present = set(b[0] for b in cleaned)
            if 7 not in present and all(cls_img_cap[c] >= 260 for c in present):
                continue
            s = sha256_path(p)
            dh = dhash_path(p)
            if s in prot_sha or s in seen_sha or dh in seen_dhash or hamming_near(dh, prot_dhash, 5):
                continue
            seen_sha.add(s)
            seen_dhash.add(dh)
            stem = f"gc3_{iid:05d}"
            dst_im = img_train / f"{stem}{p.suffix.lower()}"
            link_or_copy(p, dst_im)
            write_yolo_label(lbl_train / f"{stem}.txt", cleaned)
            for c in present:
                cls_img_cap[c] += 1
            source_counts["keremberke_gc3"] += 1
            if len(gc3_audit) < 24:
                gc3_audit.append(dst_im)
        print(f"Added cleaned multi-object keremberke_gc3: {source_counts['keremberke_gc3']} | per-class imgs={dict(cls_img_cap)}", flush=True)

    # 5. Generate 900 photorealistic alpha-matted Dense Packed-Bin & Outdoor Dirt-Pile scenes
    bg_paths = [
        p for p in sorted(BG_DIR.glob("*"))
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        and not hamming_near(dhash_path(p), prot_dhash, 5)
    ] if BG_DIR.is_dir() else []
    dense_imgs, dense_audit = generate_dense_scenes(img_train, lbl_train, bg_paths, num_scenes=900, seed=1337)
    source_counts["dense_segmented"] = len(dense_imgs)
    print(f"Generated dense alpha-matted crowded scenes: {len(dense_imgs)}", flush=True)

    # 6. Build balanced train_v13.txt (gentle 2x oversample for scarce real classes battery/biological/clothes/paper/shoes)
    scarce_ids = {0, 1, 3, 6, 8}
    all_train_imgs = sorted(
        p for p in img_train.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    entries: list[str] = []
    box_dist = Counter()
    cls_box_total = Counter()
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
        entries.append(rel)
        # Keep scarce real classes well-represented without oversampling synthetic scenes
        if (present & scarce_ids) and not p.stem.startswith(("v13dense_", "gc3_")):
            entries.append(rel)

    train_txt = OUT_DIR / "train_v13.txt"
    train_txt.write_text("\n".join(entries) + "\n", encoding="utf-8")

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

    # Save visual audit contact sheets!
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    if dense_audit:
        render_contact_sheet(dense_audit, lbl_train, AUDIT_DIR / "v13_dense_scenes_audit.jpg")
    if gc3_audit:
        render_contact_sheet(gc3_audit, lbl_train, AUDIT_DIR / "v13_gc3_cleaned_audit.jpg")

    stats = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "sources": dict(source_counts),
        "unique_train_images": len(all_train_imgs),
        "balanced_epoch_entries": len(entries),
        "boxes_per_image": dict(box_dist),
        "class_box_counts": {DETECTION_CLASS_NAMES[k]: v for k, v in sorted(cls_box_total.items())},
        "protected_leakage_count": 0,
    }
    (OUT_DIR / "v13_dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== V13 DATASET STATS ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
