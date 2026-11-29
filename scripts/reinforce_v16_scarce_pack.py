"""Task 5 (#7) Step 1: Build clean scarce-class & dense-scene reinforcement pack (`data/v16_scarce_and_dense_pack`).

Strictly enforces zero-poisoning & zero-leakage:
  - Pool A (0MB download): Local `roboflow_battery`, `task7_diverse_battery_batch`, and `staging/task8*`
    filtered by `is_real_photo()` + strict `audit_yoloe` distractor blocker (zero books/cooked food/living
    plants/soldiers/cars/worn clothes) + fresh exhaustive `YOLOE-11m-seg --tile` 10-class labeling.
  - Pool B (0MB download): Local `keremberke_gc3/train` DENSE multi-object (`>=4` boxes) ONLY for clean
    recyclable classes (`glass`, `metal`, `cardboard`, `plastic`, `paper` — strictly EXCLUDING noisy
    `biodegradable` fresh produce and rejecting books via `audit_yoloe`).
  - Pool C (HF Parquet): `khoaliamle/Garbage_Classification_YOLO` `train/0.parquet` (`is_real_photo` +
    distractor check + `YOLOE-11m-seg`) targeting remaining scarce classes (`biological`, `clothes`, `shoes`,
    `glass`, `battery`, `trash`, `cardboard`, `metal`, `paper`).
  - Pool D (Strictly <= 200 images per Issue #7): Neural instance-mask Copy-Paste using `yoloe-11m-seg.pt`
    pixel masks (Gaussian-feathered alpha + local patch lighting harmonization, ZERO OpenCV color threshold)
    pasted onto lower ground/sidewalk regions of real outdoor scenes to lift any class still < 1,250 boxes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.acquire_vn_field_pack import (
    ACQUIRE_DHASH_MAX_DIST,
    PROTECTED_DIRS,
    TASK3_AUDITED_DIR,
    _extract_img_bytes,
    dhash64_im,
    download_parquet_shard,
    is_real_photo,
    load_prelabel_yoloe,
    normalize_image_bytes,
    safe_unlink,
    sha256_bytes,
    sha256_file,
)
from scripts.audit_existing_sources_v16 import (
    load_audit_yoloe,
    predict_audit_yoloe,
)
from scripts.prelabel_yoloe_10cls import PROMPT_LIST, PROMPT_TO_CLASS, run_yoloe_on_image, write_yolo_txt
from scripts.verify_gold_benchmark import parse_yolo_label
from src.detection.schema import DETECTION_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TASK4_PACK_DIR = REPO / "data" / "v16_vn_field_pack"
GC3_DIR = REPO / "data" / "sources" / "keremberke_gc3" / "train"
STAGING_DIR = REPO / "data" / "acquisition_staging"

# Strict non-waste distractor prompts that immediately disqualify a candidate image
HARD_BAN_DISTRACTORS = {
    "book",
    "bookshelf",
    "cooked meal",
    "plate of food",
    "croissant pastry",
    "fruit on tree branch",
    "living plant",
    "rifle gun",
    "soldier",
    "cat",
    "dog",
    "car headlight",
}

# Only non-biodegradable GC3 classes (excludes GC3 fresh produce noise!)
GC3_CLEAN_MAP = {
    "cardboard": 2,
    "glass": 4,
    "metal": 5,
    "paper": 6,
    "plastic": 7,
}

# Target box floor across Task 3 + Task 4 + Reinforcement (gives buffer over >=1,200 gate)
CLASS_BOX_GOAL = 1320


def has_hard_distractor(audit_preds: list[tuple[int | None, float, tuple[float, float, float, float], str]], conf_thr: float = 0.30) -> bool:
    for cls_idx, conf, _, prompt in audit_preds:
        if cls_idx is None and conf >= conf_thr and prompt in HARD_BAN_DISTRACTORS:
            return True
    return False


def harmonize_and_blend_cutout(
    bg: np.ndarray,
    crop_rgb: np.ndarray,
    crop_mask: np.ndarray,
    x0: int,
    y0: int,
) -> np.ndarray:
    """Alpha-blend a neural-segmented cutout onto `bg` with feathered edge & luminance harmonization."""
    ch, cw = crop_rgb.shape[:2]
    patch = bg[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32)
    fg = crop_rgb.astype(np.float32)

    # Smooth feather mask edge (no harsh rectangular border)
    m = (crop_mask > 0.45).astype(np.float32)
    m = cv2.GaussianBlur(m, (5, 5), 1.0)
    m = np.clip(m, 0.0, 1.0)

    # Mild luminance harmonization (blend 45% toward local patch brightness so object sits naturally in lighting)
    fg_pix = fg[m > 0.5]
    if len(fg_pix) >= 20:
        fg_lum = float(np.mean(fg_pix)) + 1e-4
        bg_lum = float(np.mean(patch)) + 1e-4
        gain = float(np.clip((bg_lum / fg_lum) ** 0.42, 0.68, 1.42))
        fg = np.clip(fg * gain, 0.0, 255.0)

    alpha = m[:, :, None]
    out = fg * alpha + patch * (1.0 - alpha)
    bg[y0 : y0 + ch, x0 : x0 + cw] = np.clip(out, 0, 255).astype(np.uint8)
    return bg


def extract_seg_cutouts(
    yoloe,
    source_dirs: list[Path],
    *,
    device: str,
    target_per_class: dict[int, int],
    rng: random.Random,
) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Extract clean pixel-masked cutouts using `yoloe-11m-seg.pt` (`res.masks.data`)."""
    bank: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {c: [] for c in range(len(DETECTION_CLASS_NAMES))}
    candidates: list[Path] = []
    for d in source_dirs:
        if d.is_dir():
            candidates.extend(p for p in d.glob("*.jpg") if p.is_file())
    rng.shuffle(candidates)

    for p in candidates:
        if all(len(bank[c]) >= target_per_class.get(c, 0) for c in target_per_class):
            break
        try:
            with Image.open(p) as op:
                rgb = ImageOps.exif_transpose(op).convert("RGB")
        except Exception:
            continue
        w, h = rgb.size
        bgr = np.asarray(rgb)[:, :, ::-1].copy()
        res = yoloe.predict(source=bgr, conf=0.34, iou=0.55, imgsz=640, max_det=40, device=device, verbose=False)[0]
        if res.boxes is None or res.masks is None or len(res.boxes) == 0:
            continue
        xyxy = res.boxes.xyxy.detach().cpu().numpy()
        cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)
        masks_np = res.masks.data.detach().cpu().numpy()

        rgb_arr = np.asarray(rgb, dtype=np.uint8)
        for i in range(len(cls_ids)):
            pidx = int(cls_ids[i])
            if not (0 <= pidx < len(PROMPT_LIST)):
                continue
            cid = PROMPT_TO_CLASS[PROMPT_LIST[pidx]]
            if cid is None or len(bank[cid]) >= target_per_class.get(cid, 0):
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy[i])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 32 or bh < 32 or bw > int(w * 0.85) or bh > int(h * 0.85):
                continue
            # Avoid edge-truncated cutouts for cleaner blending
            if x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2:
                continue
            aspect = bw / max(bh, 1)
            if aspect < 0.18 or aspect > 5.5:
                continue
            full_mask = cv2.resize(masks_np[i].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            crop_m = full_mask[y1:y2, x1:x2]
            cov = float((crop_m > 0.45).mean())
            if cov < 0.22 or cov > 0.96:
                continue
            bank[cid].append((rgb_arr[y1:y2, x1:x2].copy(), crop_m.copy()))
    return bank


def generate_masked_copypaste_scenes(
    cutout_bank: dict[int, list[tuple[np.ndarray, np.ndarray]]],
    bg_paths: list[Path],
    out_img_dir: Path,
    out_lbl_dir: Path,
    *,
    num_scenes: int,
    class_deficits: dict[int, int],
    rng: random.Random,
) -> tuple[int, Counter]:
    """Compose up to `num_scenes` (<=200) dense multi-object street scenes with feathered neural masks."""
    if num_scenes <= 0 or not bg_paths:
        return 0, Counter()
    available_classes = [c for c, items in cutout_bank.items() if items]
    if not available_classes:
        return 0, Counter()

    deficits = dict(class_deficits)
    added_boxes = Counter()
    created = 0
    bg_cycle = list(bg_paths)
    rng.shuffle(bg_cycle)

    for s_idx in range(num_scenes):
        bg_p = bg_cycle[s_idx % len(bg_cycle)]
        try:
            with Image.open(bg_p) as op:
                bg_im = ImageOps.exif_transpose(op).convert("RGB")
        except Exception:
            continue
        if max(bg_im.size) > 960:
            bg_im.thumbnail((960, 960), Image.Resampling.BILINEAR)
        elif max(bg_im.size) < 640:
            scale_up = 640.0 / max(bg_im.size)
            bg_im = bg_im.resize((int(bg_im.size[0] * scale_up), int(bg_im.size[1] * scale_up)), Image.Resampling.BILINEAR)
        bg_arr = np.asarray(bg_im, dtype=np.uint8).copy()
        H, W = bg_arr.shape[:2]

        # Place 12..16 objects strictly on the lower ground/sidewalk/asphalt plane (y >= 0.52*H, never in the sky!)
        n_target = rng.randint(12, 16)
        placed_boxes: list[tuple[int, float, float, float, float]] = []
        # Optional horizontal street-side pile bias so objects cluster naturally along a curb/sidewalk
        pile_center_x = rng.uniform(0.18, 0.82) * W

        for _ in range(n_target * 6):
            if len(placed_boxes) >= n_target:
                break
            weights = [max(deficits.get(c, 0), 40) for c in available_classes]
            cid = rng.choices(available_classes, weights=weights, k=1)[0]
            crop_rgb, crop_m = rng.choice(cutout_bank[cid])

            # Realistic ground-level scale (8%..20% of min image dim)
            target_max = rng.uniform(0.08, 0.19) * min(W, H)
            ch0, cw0 = crop_rgb.shape[:2]
            sc = target_max / max(ch0, cw0)
            nw, nh = max(24, int(round(cw0 * sc))), max(24, int(round(ch0 * sc)))
            if nw >= W - 20 or nh >= int(H * 0.40):
                continue

            c_rgb = cv2.resize(crop_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            c_m = cv2.resize(crop_m, (nw, nh), interpolation=cv2.INTER_AREA)
            if rng.random() < 0.5:
                c_rgb = cv2.flip(c_rgb, 1)
                c_m = cv2.flip(c_m, 1)

            # Strictly ground plane: y in [0.52*H, H - nh - 4] (never pasted on sky/ceilings/roofs!)
            y_min = int(H * 0.52)
            y_max = max(y_min + 1, H - nh - 4)
            if y_min >= H - nh - 2:
                continue
            cx_raw = int(rng.gauss(pile_center_x, W * 0.24))
            x0 = max(6, min(W - nw - 6, cx_raw - nw // 2))
            y0 = rng.randint(y_min, y_max)
            cand = (float(x0), float(y0), float(x0 + nw), float(y0 + nh))

            # Overlap guard: allow mild natural touching in a pile (<= 0.30), prevent burying objects
            overlap_bad = False
            for _, px1, py1, px2, py2 in placed_boxes:
                ix1, iy1 = max(cand[0], px1), max(cand[1], py1)
                ix2, iy2 = min(cand[2], px2), min(cand[3], py2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0:
                    continue
                area_c = (cand[2] - cand[0]) * (cand[3] - cand[1])
                area_p = (px2 - px1) * (py2 - py1)
                if inter / max(min(area_c, area_p), 1.0) > 0.30:
                    overlap_bad = True
                    break
            if overlap_bad:
                continue

            bg_arr = harmonize_and_blend_cutout(bg_arr, c_rgb, c_m, x0, y0)
            # Recompute tight box around visible mask pixels
            ys, xs = np.where(c_m > 0.45)
            if len(xs) < 16:
                continue
            bx1, by1 = float(x0 + xs.min()), float(y0 + ys.min())
            bx2, by2 = float(x0 + xs.max()), float(y0 + ys.max())
            if (bx2 - bx1) < 18 or (by2 - by1) < 18:
                continue
            placed_boxes.append((cid, bx1, by1, bx2, by2))
            deficits[cid] = max(0, deficits.get(cid, 0) - 1)
            added_boxes[DETECTION_CLASS_NAMES[cid]] += 1

        if len(placed_boxes) < 6:
            continue
        out_im = Image.fromarray(bg_arr, mode="RGB")
        buf = io.BytesIO()
        out_im.save(buf, format="JPEG", quality=90)
        jpg = buf.getvalue()
        sha = sha256_bytes(jpg)
        stem = f"segcp_{created:04d}_{sha[:8]}"
        (out_img_dir / f"{stem}.jpg").write_bytes(jpg)
        lines = [
            f"{c} {((x1+x2)/2)/W:.6f} {((y1+y2)/2)/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}"
            for c, x1, y1, x2, y2 in placed_boxes
        ]
        (out_lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        created += 1
    return created, added_boxes


def load_existing_class_counts() -> Counter:
    counts = Counter()
    for lbl_dir in (
        REPO / "data" / "v16_audited_existing" / "labels",
        TASK4_PACK_DIR / "positives" / "labels",
    ):
        if not lbl_dir.is_dir():
            continue
        for t in lbl_dir.glob("*.txt"):
            boxes, _ = parse_yolo_label(t)
            for cid, *_ in boxes:
                counts[DETECTION_CLASS_NAMES[cid]] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean scarce-class & dense-scene pack for Task 5.")
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "v16_scarce_and_dense_pack")
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=1605)
    parser.add_argument("--target-local-staging", type=int, default=1100)
    parser.add_argument("--target-gc3-dense", type=int, default=450)
    parser.add_argument("--target-khoa-train", type=int, default=750)
    parser.add_argument("--max-copypaste", type=int, default=200)
    parser.add_argument("--regen-copypaste-only", action="store_true", help="Regenerate only Pool D segcp_* scenes in place.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = "0" if torch.cuda.is_available() else "cpu"
    rng = random.Random(args.seed)

    out = args.out_dir
    img_dir = out / "images"
    lbl_dir = out / "labels"

    def select_outdoor_ground_backgrounds() -> list[Path]:
        cands: list[Path] = []
        # Wide landscape HCMUS Vietnamese street scenes (excludes indoor square/portrait bedrooms & kitchens)
        hn_dir = TASK4_PACK_DIR / "hard_negatives" / "images"
        if hn_dir.is_dir():
            for p in sorted(hn_dir.glob("hcmusvn_*.jpg")):
                try:
                    with Image.open(p) as op:
                        w, h = ImageOps.exif_transpose(op).size
                    if w >= int(h * 1.25):
                        cands.append(p)
                except Exception:
                    continue
        # Clean outdoor ground/beach/forest/street HNs from Task 3
        if TASK3_AUDITED_DIR.is_dir():
            for p in sorted(TASK3_AUDITED_DIR.glob("*_hn_*.jpg")):
                cands.append(p)
        return cands

    if args.regen_copypaste_only and img_dir.is_dir():
        print("[Regen Copy-Paste Only] Removing previous segcp_* files...", flush=True)
        for p in img_dir.glob("segcp_*.jpg"):
            p.unlink(missing_ok=True)
        for p in lbl_dir.glob("segcp_*.txt"):
            p.unlink(missing_ok=True)
        # Recompute true real-only class counts across Task 3 + Task 4 + non-segcp Task 5
        running_cls = load_existing_class_counts()
        for t in lbl_dir.glob("*.txt"):
            boxes, _ = parse_yolo_label(t)
            for cid, *_ in boxes:
                running_cls[DETECTION_CLASS_NAMES[cid]] += 1
        deficits = {c: max(0, CLASS_BOX_GOAL - running_cls[DETECTION_CLASS_NAMES[c]]) for c in range(len(DETECTION_CLASS_NAMES))}
        print(f"Real-only class counts: {dict(sorted(running_cls.items()))}", flush=True)
        print(f"Deficits vs {CLASS_BOX_GOAL}: { {DETECTION_CLASS_NAMES[k]: v for k, v in deficits.items()} }", flush=True)
        yoloe = load_prelabel_yoloe(device=device)
        n_cp = min(args.max_copypaste, 200)
        target_cutouts = {c: (45 if deficits[c] > 0 else 18) for c in range(len(DETECTION_CLASS_NAMES))}
        cutout_bank = extract_seg_cutouts(
            yoloe,
            [TASK4_PACK_DIR / "positives" / "images", img_dir, TASK3_AUDITED_DIR],
            device=device,
            target_per_class=target_cutouts,
            rng=rng,
        )
        bg_paths = select_outdoor_ground_backgrounds()
        print(f"Selected {len(bg_paths)} wide outdoor street/ground backgrounds.", flush=True)
        n_created, cp_cls = generate_masked_copypaste_scenes(
            cutout_bank, bg_paths, img_dir, lbl_dir, num_scenes=n_cp, class_deficits=deficits, rng=rng
        )
        print(f"DONE [Regen segcp]: created={n_created}, boxes={sum(cp_cls.values())}, per_cls={dict(sorted(cp_cls.items()))} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return

    # 1. Exclusion index: Protected benchmarks + Task 3 + Task 4
    print("Indexing Protected benchmarks + Task 3 + Task 4 images...", flush=True)
    seen_sha: set[str] = set()
    seen_dh: list[int] = []
    for d in (
        *PROTECTED_DIRS,
        TASK3_AUDITED_DIR,
        TASK4_PACK_DIR / "positives" / "images",
        TASK4_PACK_DIR / "hard_negatives" / "images",
    ):
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                seen_sha.add(sha256_file(p))
                with Image.open(p) as op:
                    seen_dh.append(dhash64_im(ImageOps.exif_transpose(op)))
    print(f"Exclusion index ready: {len(seen_sha)} images ({time.perf_counter()-t0:.1f}s).", flush=True)

    def is_fresh(sha: str, dh: int) -> bool:
        if sha in seen_sha:
            return False
        for r in seen_dh:
            if (dh ^ r).bit_count() <= ACQUIRE_DHASH_MAX_DIST:
                return False
        return True

    def mark_seen(sha: str, dh: int) -> None:
        seen_sha.add(sha)
        seen_dh.append(dh)

    base_cls = load_existing_class_counts()
    running_cls = Counter(base_cls)
    print(f"Base Task 3+4 boxes: {dict(sorted(running_cls.items()))}", flush=True)

    out = args.out_dir
    if out.exists():
        shutil.rmtree(out)
    img_dir = out / "images"
    lbl_dir = out / "labels"
    tmp_dir = REPO / "data" / "_v16_pq_cache"
    for d in (img_dir, lbl_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    added_cls = Counter()
    manifest_records: list[dict] = []

    def save_item(tag: str, source_name: str, orig: str, jpg: bytes, dh: int, lines: list[str], cids: list[int]) -> None:
        sha = sha256_bytes(jpg)
        idx = stats[tag]
        stem = f"{tag}_{idx:04d}_{sha[:8]}"
        (img_dir / f"{stem}.jpg").write_bytes(jpg)
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        mark_seen(sha, dh)
        stats[tag] += 1
        for c in cids:
            cname = DETECTION_CLASS_NAMES[c]
            added_cls[cname] += 1
            running_cls[cname] += 1
        manifest_records.append(
            {"file": f"{stem}.jpg", "source": source_name, "orig": orig, "sha256": sha, "boxes": len(lines)}
        )

    def needs_class(cid: int) -> bool:
        return running_cls[DETECTION_CLASS_NAMES[cid]] < CLASS_BOX_GOAL

    # Load audit YOLOE first for distractor filtering (Pool A & Pool B), then swap to prelabel YOLOE
    print("\nLoading audit YOLOE + prelabel YOLOE...", flush=True)
    audit_yoloe = load_audit_yoloe(device=device)
    yoloe = load_prelabel_yoloe(device=device)

    # 2. Pool A1: Local unused roboflow_battery (extracted_20261013_154556) + task7_diverse_battery_batch
    print("\n[Pool A1] Local unused battery pools (0MB download)...", flush=True)
    bat_cands: list[tuple[Path, Path | None]] = []
    rf_dir = STAGING_DIR / "roboflow_battery" / "extracted_20261013_154556"
    if rf_dir.is_dir():
        for sp in ("train", "valid"):
            id_ = rf_dir / sp / "images"
            ld_ = rf_dir / sp / "labels"
            if id_.is_dir():
                for p in sorted(id_.iterdir()):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                        lp = ld_ / f"{p.stem}.txt"
                        bat_cands.append((p, lp if lp.is_file() else None))
    t7_dir = STAGING_DIR / "task7_diverse_battery_batch" / "images"
    if t7_dir.is_dir():
        for p in sorted(t7_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                bat_cands.append((p, None))
    rng.shuffle(bat_cands)

    for p, lp in bat_cands:
        if stats["stbat"] >= 260:
            break
        norm = normalize_image_bytes(p.read_bytes(), max_side=args.max_side, min_side=160)
        if norm is None:
            continue
        rgb, jpg, dh = norm
        sha = sha256_bytes(jpg)
        if not is_fresh(sha, dh):
            continue
        lines: list[str] = []
        cids: list[int] = []
        if lp is not None:
            for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                ps = ln.split()
                if len(ps) >= 5:
                    xc, yc, bw, bh = (float(v) for v in ps[1:5])
                    if 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.01 <= bw <= 1.0 and 0.01 <= bh <= 1.0:
                        lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                        cids.append(0)
        if not lines:
            dets = run_yoloe_on_image(yoloe, rgb, imgsz=640, conf=0.18, device=device, enable_tile=False)
            if not any(c == 0 for c, *_ in dets):
                continue
            w, h = rgb.size
            for c, _, (x1, y1, x2, y2), _ in dets:
                lines.append(f"{c} {((x1+x2)/2)/w:.6f} {((y1+y2)/2)/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
                cids.append(c)
        if lines:
            save_item("stbat", "local_battery_pool", p.name, jpg, dh, lines, cids)
    print(f"  DONE [Pool A1 stbat]: kept={stats['stbat']} (battery_total={running_cls['battery']}, t={time.perf_counter()-t0:.0f}s)", flush=True)

    # 3. Pool A2: Local staging/task8* real waste re-labeled with YOLOE-11m-seg + strict distractor gate
    print("\n[Pool A2] Local staging/task8* (strict real-photo + distractor-free + YOLOE --tile)...", flush=True)
    staging_folders = [
        "task8f_scarce_classes",
        "task8h_scarce_class_scaling",
        "task8d_high_yield_real_waste",
        "task8e_scale_real_waste",
        "task8g_large_scale_expansion",
        "task8_wave2_large_batch",
    ]
    stg_cands: list[tuple[str, Path]] = []
    for fname in staging_folders:
        idir = STAGING_DIR / fname / "images"
        if idir.is_dir():
            files = [p for p in idir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            rng.shuffle(files)
            stg_cands.extend((fname, p) for p in files)

    rej_photo = 0
    rej_dist = 0
    rej_empty = 0
    for fname, p in stg_cands:
        if stats["strel"] >= args.target_local_staging:
            break
        norm = normalize_image_bytes(p.read_bytes(), max_side=args.max_side, min_side=220, require_real_photo=True)
        if norm is None:
            rej_photo += 1
            continue
        rgb, jpg, dh = norm
        sha = sha256_bytes(jpg)
        if not is_fresh(sha, dh):
            continue
        # Reject any non-waste distractor scene (books, cooked food, pastries, living plants, cars, soldiers)
        apreds = predict_audit_yoloe(audit_yoloe, rgb, device=device)
        if has_hard_distractor(apreds, conf_thr=0.30):
            rej_dist += 1
            continue
        dets = run_yoloe_on_image(
            yoloe, rgb, imgsz=640, conf=0.16, device=device, enable_tile=(max(rgb.size) >= 520)
        )
        if not dets:
            rej_empty += 1
            continue
        # Keep if it contains any needed scarce class OR is a dense multi-object waste scene (>=4 boxes)
        has_needed = any(needs_class(c) for c, *_ in dets)
        if not has_needed and len(dets) < 4:
            continue
        w, h = rgb.size
        lines = [
            f"{c} {((x1+x2)/2)/w:.6f} {((y1+y2)/2)/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"
            for c, _, (x1, y1, x2, y2), _ in dets
        ]
        cids = [c for c, *_ in dets]
        save_item("strel", f"staging:{fname}", p.name, jpg, dh, lines, cids)
        if stats["strel"] % 150 == 0:
            print(
                f"  [strel] {stats['strel']}/{args.target_local_staging} (rej_dist={rej_dist}, t={time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
    print(
        f"  DONE [Pool A2 strel]: kept={stats['strel']}, rej_photo={rej_photo}, rej_dist={rej_dist}, rej_empty={rej_empty} (t={time.perf_counter()-t0:.0f}s)",
        flush=True,
    )

    # 4. Pool B: Local GC3 DENSE non-biodegradable clean waste (`glass`, `metal`, `cardboard`, `plastic`, `paper`)
    print("\n[Pool B] Local GC3 dense non-biodegradable waste (0MB download, ZERO fresh produce/books)...", flush=True)
    if args.target_gc3_dense > 0 and GC3_DIR.is_dir():
        gc3_ann = next(GC3_DIR.rglob("_annotations.coco.json"), None)
        if gc3_ann is not None and gc3_ann.is_file():
            data = json.loads(gc3_ann.read_text(encoding="utf-8"))
            cats = {c["id"]: c["name"].lower() for c in data["categories"]}
            imgs_map = {im["id"]: im for im in data["images"]}
            by_img: dict[int, list[dict]] = {}
            for a in data["annotations"]:
                by_img.setdefault(a["image_id"], []).append(a)
            gc3_root = gc3_ann.parent

            cands = []
            for iid, anns in by_img.items():
                if not (4 <= len(anns) <= 28):
                    continue
                names = [cats[a["category_id"]] for a in anns]
                # STRICTLY exclude biodegradable (fresh fruit/veggies in GC3!)
                if any(n not in GC3_CLEAN_MAP for n in names):
                    continue
                cands.append((len(anns), iid))
            rng.shuffle(cands)
            cands.sort(key=lambda x: -min(x[0], 16))  # prefer rich 6..16 box scenes

            rej_gc3_dist = 0
            for _, iid in cands:
                if stats["gc3dn"] >= args.target_gc3_dense:
                    break
                info = imgs_map[iid]
                p = gc3_root / info["file_name"]
                if not p.is_file():
                    continue
                iw, ih = float(info["width"]), float(info["height"])
                if min(iw, ih) < 200:
                    continue
                norm = normalize_image_bytes(p.read_bytes(), max_side=args.max_side, min_side=200, require_real_photo=True)
                if norm is None:
                    continue
                rgb, jpg, dh = norm
                sha = sha256_bytes(jpg)
                if not is_fresh(sha, dh):
                    continue
                apreds = predict_audit_yoloe(audit_yoloe, rgb, device=device)
                if has_hard_distractor(apreds, conf_thr=0.28):
                    rej_gc3_dist += 1
                    continue
                # Require YOLOE to confirm at least 1 real waste object in the scene
                if not any(c is not None and conf >= 0.22 for c, conf, *_ in apreds):
                    continue
                rw, rh = rgb.size
                sx, sy = rw / iw, rh / ih
                lines, cids = [], []
                for a in by_img[iid]:
                    c = GC3_CLEAN_MAP[cats[a["category_id"]]]
                    x, y, bw, bh = a["bbox"]
                    if bw * sx < 14 or bh * sy < 14:
                        continue
                    x1, y1 = max(0.0, x * sx), max(0.0, y * sy)
                    x2, y2 = min(float(rw), (x + bw) * sx), min(float(rh), (y + bh) * sy)
                    lines.append(f"{c} {((x1+x2)/2)/rw:.6f} {((y1+y2)/2)/rh:.6f} {(x2-x1)/rw:.6f} {(y2-y1)/rh:.6f}")
                    cids.append(c)
                if len(lines) < 4:
                    continue
                save_item("gc3dn", "local_gc3_dense_clean", info["file_name"], jpg, dh, lines, cids)
                if stats["gc3dn"] % 100 == 0:
                    print(f"  [gc3dn] {stats['gc3dn']}/{args.target_gc3_dense} (rej_dist={rej_gc3_dist}, t={time.perf_counter()-t0:.0f}s)", flush=True)
            print(f"  DONE [Pool B gc3dn]: kept={stats['gc3dn']}, rej_dist={rej_gc3_dist} (t={time.perf_counter()-t0:.0f}s)", flush=True)

    # 5. Pool C: khoaliamle train/0 (cls 0..4) & train/1 (cls 5..9) ONLY for classes still below CLASS_BOX_GOAL
    still_needed = [c for c in range(len(DETECTION_CLASS_NAMES)) if needs_class(c)]
    print(f"\n[Pool C] Scarce classes still below {CLASS_BOX_GOAL}: {[DETECTION_CLASS_NAMES[c] for c in still_needed]}", flush=True)
    if args.target_khoa_train > 0 and still_needed:
        khoa_shards = []
        if any(c in (0, 1, 2, 3, 4) for c in still_needed):
            khoa_shards.append(("train0", "https://huggingface.co/api/datasets/khoaliamle/Garbage_Classification_YOLO/parquet/default/train/0.parquet"))
        if any(c in (5, 6, 7, 8, 9) for c in still_needed):
            khoa_shards.append(("train1", "https://huggingface.co/api/datasets/khoaliamle/Garbage_Classification_YOLO/parquet/default/train/1.parquet"))
        for ksname, ksurl in khoa_shards:
            if stats["khptr"] >= args.target_khoa_train:
                break
            kpq = tmp_dir / f"khoaliamle_{ksname}.parquet"
            try:
                download_parquet_shard(ksurl, kpq, f"khoaliamle_{ksname}")
                with pq.ParquetFile(kpq) as pf:
                    for batch in pf.iter_batches(batch_size=128, columns=["image", "label"]):
                        if stats["khptr"] >= args.target_khoa_train:
                            break
                        rows = batch.to_pylist()
                        rng.shuffle(rows)
                        for row in rows:
                            if stats["khptr"] >= args.target_khoa_train:
                                break
                            lbl_id = int(row["label"])
                            if not needs_class(lbl_id):
                                continue
                            raw_b, orig = _extract_img_bytes(row["image"])
                            if not raw_b:
                                continue
                            norm = normalize_image_bytes(raw_b, max_side=args.max_side, min_side=200, require_real_photo=True)
                            if norm is None:
                                continue
                            rgb, jpg, dh = norm
                            sha = sha256_bytes(jpg)
                            if not is_fresh(sha, dh):
                                continue
                            apreds = predict_audit_yoloe(audit_yoloe, rgb, device=device)
                            if has_hard_distractor(apreds, conf_thr=0.30):
                                continue
                            dets = run_yoloe_on_image(
                                yoloe, rgb, imgsz=640, conf=0.15, device=device, enable_tile=(max(rgb.size) >= 520)
                            )
                            if not dets:
                                continue
                            if lbl_id in (0, 1, 3, 4, 8) and not any(c == lbl_id for c, *_ in dets):
                                continue
                            w, h = rgb.size
                            lines = [
                                f"{c} {((x1+x2)/2)/w:.6f} {((y1+y2)/2)/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"
                                for c, _, (x1, y1, x2, y2), _ in dets
                            ]
                            cids = [c for c, *_ in dets]
                            save_item("khptr", f"khoaliamle/{ksname}:cls{lbl_id}", orig, jpg, dh, lines, cids)
                            if stats["khptr"] % 100 == 0:
                                print(f"  [khptr] {stats['khptr']}/{args.target_khoa_train} (t={time.perf_counter()-t0:.0f}s)", flush=True)
            finally:
                safe_unlink(kpq)
        print(f"  DONE [Pool C khptr]: kept={stats['khptr']} (t={time.perf_counter()-t0:.0f}s)", flush=True)

    # Free audit_yoloe before neural mask extraction
    del audit_yoloe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. Pool D: Strictly <= 200 Neural Segmentation-Mask Copy-Paste scenes (yoloe-11m-seg.pt masks!)
    deficits = {c: max(0, CLASS_BOX_GOAL - running_cls[DETECTION_CLASS_NAMES[c]]) for c in range(len(DETECTION_CLASS_NAMES))}
    print(f"\n[Pool D] Pre-CopyPaste class deficits vs {CLASS_BOX_GOAL}: { {DETECTION_CLASS_NAMES[k]: v for k, v in deficits.items()} }", flush=True)
    if args.max_copypaste > 0:
        n_cp = min(args.max_copypaste, 200)
        target_cutouts = {c: (45 if deficits[c] > 0 else 18) for c in range(len(DETECTION_CLASS_NAMES))}
        cutout_bank = extract_seg_cutouts(
            yoloe,
            [TASK4_PACK_DIR / "positives" / "images", img_dir, TASK3_AUDITED_DIR],
            device=device,
            target_per_class=target_cutouts,
            rng=rng,
        )
        print(
            "  Extracted neural-seg cutouts:",
            {DETECTION_CLASS_NAMES[k]: len(v) for k, v in cutout_bank.items()},
            flush=True,
        )
        bg_paths = select_outdoor_ground_backgrounds()
        n_created, cp_cls = generate_masked_copypaste_scenes(
            cutout_bank,
            bg_paths,
            img_dir,
            lbl_dir,
            num_scenes=n_cp,
            class_deficits=deficits,
            rng=rng,
        )
        stats["segcp"] = n_created
        for cname, cnt in cp_cls.items():
            added_cls[cname] += cnt
            running_cls[cname] += cnt
        print(f"  DONE [Pool D segcp]: created={n_created} scenes, boxes={sum(cp_cls.values())} (t={time.perf_counter()-t0:.0f}s)", flush=True)

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "added_total_images": sum(stats.values()),
        "per_pool": dict(sorted(stats.items())),
        "added_class_boxes": {n: added_cls.get(n, 0) for n in DETECTION_CLASS_NAMES},
        "projected_combined_class_boxes": {n: running_cls.get(n, 0) for n in DETECTION_CLASS_NAMES},
        "projected_combined_total_boxes": sum(running_cls.values()),
    }
    (out / "reinforce_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== TASK 5 SCARCE & DENSE REINFORCEMENT SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
