"""Task 3 (#5): Audit & purify existing V15 training sources for V16 clean dataset.

Actions:
1. Drops 100% of broken synthetic datasets (`v15binpack`, `v15dense`).
2. Cleans `TACO` (strips unreadable <12px specks, removes empty images after stripping).
3. Audits `task8`, `keremberke_gc3`, `open_images`, `roboflow_battery`, and `hard_negatives`
   using local cached YOLOE (RTX 2050 4GB) with expanded non-waste distractors:
   - Rejects distractor-mismatched labels (books, cooked food, living plants, people/vehicles/headlights,
     empty street dumpsters, soldiers/guns).
   - Rejects partial-labeled scenes (where YOLOE finds >=3 high-confidence unlabeled waste items
     outside all GT boxes — preventing background-penalty poisoning).
   - Enforces strict zero-leakage (SHA-256 + dHash64 <= 5) against Gold Benchmark V16, V9 Val 259,
     Locked Test 363, D:\\Hinh_Anh_Rac, and independent_v4g.
4. Saves hardlinked clean subset to `data/v16_audited_existing/`, JSON report to
   `reports/v16_recovery/source_audit_v16.json`, and 24-image visual audit contact sheets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.prelabel_yoloe_10cls import CLASS_COLORS, PROMPT_TO_CLASS, _box_iou, _containment
from src.detection.schema import DETECTION_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

V15_IMG_DIR = REPO / "data" / "detection_v15_clean" / "images" / "train"
V15_LBL_DIR = REPO / "data" / "detection_v15_clean" / "labels" / "train"
PROTECTED_DIRS = (
    REPO / "data" / "benchmark_gold_v16" / "images" / "val",
    REPO / "data" / "benchmark_gold_v16" / "images" / "test",
    REPO / "data" / "detection_v9_quality_improved" / "images" / "val",
    REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test",
    REPO / "data" / "benchmarks" / "independent_v4g",
    Path(r"D:\Hinh_Anh_Rac"),
)

# Extended distractor prompts targeting exact failure patterns seen in V15 task8 & GC3 audits
EXTRA_DISTRACTORS: dict[str, str] = {
    "book": "paper_distractor",
    "bookshelf": "paper_distractor",
    "cooked meal": "bio_distractor",
    "plate of food": "bio_distractor",
    "croissant pastry": "bio_distractor",
    "fruit on tree branch": "bio_distractor",
    "living plant": "bio_distractor",
    "car headlight": "vehicle_distractor",
    "rifle gun": "weapon_distractor",
    "soldier": "person_distractor",
    "asphalt road": "surface_distractor",
    "grass lawn": "surface_distractor",
}

AUDIT_PROMPT_MAP: dict[str, int | None] = {**PROMPT_TO_CLASS, **{k: None for k in EXTRA_DISTRACTORS}}
AUDIT_PROMPT_LIST: list[str] = list(AUDIT_PROMPT_MAP.keys())

# Distractor prompt -> canonical classes it explicitly invalidates when overlapping GT strongly
DISTRACTOR_CONFLICT_CLASSES: dict[str, set[int]] = {
    "person": {3, 8, 4},  # clothes, shoes, arm-labeled-glass
    "soldier": {3, 8, 5},
    "rifle gun": {3, 5},
    "motorcycle": {3, 4, 5, 8},
    "motorbike": {3, 4, 5, 8},
    "car": {4, 5},
    "truck": {4, 5},
    "car headlight": {4, 5},
    "street trash can": {4, 5, 2, 7},
    "dumpster": {4, 5, 2, 7},
    "dog": {3, 1, 9},
    "cat": {3, 1, 9},
    "backpack": {2, 3, 7},
    "book": {6, 2},
    "bookshelf": {6, 2},
    "cooked meal": {1},
    "plate of food": {1},
    "croissant pastry": {1},
    "fruit on tree branch": {1},
    "living plant": {1},
    "asphalt road": {1, 4, 9},
    "grass lawn": {1, 9},
}

# Softly compatible class pairs (e.g., plastic bag <-> trash bag, paper <-> cardboard)
COMPATIBLE_CLASSES: dict[int, set[int]] = {
    0: {0},
    1: {1},
    2: {2, 6},
    3: {3},
    4: {4},
    5: {5},
    6: {6, 2},
    7: {7, 9},
    8: {8},
    9: {9, 7},
}


def classify_source_bucket(stem: str) -> str:
    s = stem.lower()
    if s.startswith("v15binpack"):
        return "v15binpack_synthetic"
    if s.startswith("v15dense"):
        return "v15dense_synthetic"
    if "hardneg" in s or "_hn_" in s:
        return "hard_negative"
    if "taco" in s:
        return "taco"
    if s.startswith("gc3"):
        return "keremberke_gc3"
    if "rbbat" in s or "roboflow" in s:
        return "roboflow_battery"
    if "oi_" in s:
        return "open_images"
    if "task8" in s or s.startswith(("t8aux_", "t8real_")):
        return "task8"
    return "other_real"


def dhash64_im(im: Image.Image) -> int:
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def parse_gt_xyxy(lbl_path: Path, width: int, height: int, *, min_px: int = 12) -> tuple[list[tuple[int, tuple[float, float, float, float]]], int]:
    """Read YOLO label file as pixel xyxy boxes, filtering tiny unreadable specks (< min_px)."""
    if not lbl_path.is_file():
        return [], 0
    kept: list[tuple[int, tuple[float, float, float, float]]] = []
    dropped_tiny = 0
    for raw in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ps = raw.strip().split()
        if len(ps) < 5:
            continue
        cid = int(ps[0])
        if not (0 <= cid < len(DETECTION_CLASS_NAMES)):
            continue
        xc, yc, bw, bh = (float(v) for v in ps[1:5])
        x1 = max(0.0, (xc - bw / 2.0) * width)
        y1 = max(0.0, (yc - bh / 2.0) * height)
        x2 = min(float(width), (xc + bw / 2.0) * width)
        y2 = min(float(height), (yc + bh / 2.0) * height)
        if (x2 - x1) < min_px or (y2 - y1) < min_px:
            dropped_tiny += 1
            continue
        kept.append((cid, (x1, y1, x2, y2)))
    return kept, dropped_tiny


def evaluate_image_audit(
    source_bucket: str,
    gt_boxes: list[tuple[int, tuple[float, float, float, float]]],
    yoloe_preds: list[tuple[int | None, float, tuple[float, float, float, float], str]],
    *,
    width: int,
    height: int,
) -> tuple[bool, str]:
    """Pure decision function for auditing a single image's GT labels against YOLOE predictions.

    Returns (keep: bool, reason: str).
    """
    if source_bucket in ("v15binpack_synthetic", "v15dense_synthetic"):
        return False, "drop_broken_synthetic"

    if source_bucket == "hard_negative":
        if gt_boxes:
            return False, "drop_hn_has_gt"
        # Reject HN if YOLOE sees high-confidence real waste inside it
        waste_hi = [p for p in yoloe_preds if p[0] is not None and p[1] >= 0.42]
        if waste_hi:
            return False, "drop_hn_contains_waste"
        return True, "keep_clean_hn"

    if not gt_boxes:
        return False, "drop_empty_after_clean"

    # Separate YOLOE waste predictions vs non-waste distractors
    waste_preds = [(c, sc, b, pr) for c, sc, b, pr in yoloe_preds if c is not None and sc >= 0.14]
    dist_preds = [(sc, b, pr) for c, sc, b, pr in yoloe_preds if c is None and sc >= 0.30]

    # Rule 1: Distractor conflict check (catches books, cooked meals, living fruit, people/vehicles/headlights)
    distractor_hits = 0
    for g_cls, g_box in gt_boxes:
        for d_sc, d_box, d_prompt in dist_preds:
            conflict_set = DISTRACTOR_CONFLICT_CLASSES.get(d_prompt, set())
            if g_cls not in conflict_set:
                continue
            ov = _box_iou(g_box, d_box)
            cont = _containment(g_box, d_box)
            # Tight threshold for books/food/headlight/weapon; containment for person-worn clothes
            if ov >= 0.45 or (cont >= 0.65 and d_sc >= 0.35):
                distractor_hits += 1
                break
    if distractor_hits > 0:
        if source_bucket in ("task8", "keremberke_gc3", "open_images"):
            return False, "drop_distractor_mismatch"
        if distractor_hits >= max(2, len(gt_boxes) // 2 + 1):
            return False, "drop_distractor_mismatch"

    # Rule 2: Partial-labeling check (catches giant landfills or crowded shelves with only 1-2 GT boxes)
    unlabeled_strong_waste = 0
    for p_cls, p_sc, p_box, _ in waste_preds:
        if p_sc < 0.48:
            continue
        if max((_box_iou(p_box, gb) for _, gb in gt_boxes), default=0.0) < 0.15 and max(
            (_containment(p_box, gb) for _, gb in gt_boxes), default=0.0
        ) < 0.40:
            unlabeled_strong_waste += 1
    if source_bucket in ("task8", "keremberke_gc3", "open_images") and unlabeled_strong_waste >= 3:
        return False, "drop_partial_labeling"

    # Rule 3: Source-specific semantic confirmation
    if source_bucket in ("taco", "roboflow_battery"):
        # TACO & Roboflow battery are human-annotated domain datasets; keep after tiny-speck & distractor filter
        return True, f"keep_{source_bucket}"

    # For noisy sources (`task8`, `keremberke_gc3`, `open_images`, `other_real`): require YOLOE confirmation
    confirmed = 0
    hard_contradiction = 0
    for g_cls, g_box in gt_boxes:
        best_match_sc = 0.0
        best_other_sc = 0.0
        for p_cls, p_sc, p_box, _ in waste_preds:
            ov = _box_iou(g_box, p_box)
            if ov < 0.25:
                continue
            if p_cls in COMPATIBLE_CLASSES.get(g_cls, {g_cls}):
                best_match_sc = max(best_match_sc, p_sc)
            else:
                best_other_sc = max(best_other_sc, p_sc)
        if best_match_sc >= 0.16:
            confirmed += 1
        elif best_other_sc >= 0.55 and best_match_sc < 0.12:
            hard_contradiction += 1

    agree_ratio = confirmed / len(gt_boxes)
    if source_bucket == "task8":
        if hard_contradiction >= 1 or agree_ratio < 0.60:
            return False, "drop_task8_unconfirmed"
        return True, "keep_task8_verified"

    if source_bucket == "keremberke_gc3":
        if hard_contradiction >= 1 or agree_ratio < 0.50:
            return False, "drop_gc3_unconfirmed"
        return True, "keep_gc3_verified"

    if hard_contradiction >= 2 or agree_ratio < 0.40:
        return False, f"drop_{source_bucket}_unconfirmed"
    return True, f"keep_{source_bucket}_verified"


def load_audit_yoloe(device: str = "0"):
    from ultralytics import YOLOE

    weights_dir = REPO / "artifacts" / "v16_recovery" / "weights"
    model_path = weights_dir / "yoloe-11m-seg.pt"
    model = YOLOE(str(model_path))
    if device != "cpu" and torch.cuda.is_available():
        model.to(f"cuda:{device}" if device.isdigit() else device)

    sig = hashlib.sha256(f"{model_path.name}|{'||'.join(AUDIT_PROMPT_LIST)}".encode("utf-8")).hexdigest()[:12]
    pe_cache = weights_dir / f"yoloe_audit_pe_{sig}.pt"
    if pe_cache.is_file():
        text_pe = torch.load(pe_cache, map_location="cpu", weights_only=True)
        if device != "cpu" and torch.cuda.is_available():
            text_pe = text_pe.to(f"cuda:{device}" if device.isdigit() else device)
    else:
        prev = os.getcwd()
        try:
            os.chdir(weights_dir)
            text_pe = model.get_text_pe(AUDIT_PROMPT_LIST)
        finally:
            os.chdir(prev)
        torch.save(text_pe.detach().cpu(), pe_cache)
    model.set_classes(AUDIT_PROMPT_LIST, text_pe)
    return model


def predict_audit_yoloe(model, rgb: Image.Image, *, device: str = "0") -> list[tuple[int | None, float, tuple[float, float, float, float], str]]:
    bgr = np.asarray(rgb)[:, :, ::-1].copy()
    res = model.predict(source=bgr, conf=0.14, iou=0.60, imgsz=640, max_det=100, device=device, verbose=False)[0]
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.detach().cpu().numpy()
    scores = boxes.conf.detach().cpu().numpy()
    cls_ids = boxes.cls.detach().cpu().numpy()
    out: list[tuple[int | None, float, tuple[float, float, float, float], str]] = []
    for c, sc, cid in zip(xyxy, scores, cls_ids, strict=True):
        idx = int(cid)
        if 0 <= idx < len(AUDIT_PROMPT_LIST):
            prompt = AUDIT_PROMPT_LIST[idx]
            out.append((AUDIT_PROMPT_MAP[prompt], float(sc), (float(c[0]), float(c[1]), float(c[2]), float(c[3])), prompt))
    return out


def render_audit_sheet(
    items: list[tuple[Path, list[tuple[int, tuple[float, float, float, float]]], str]],
    out_path: Path,
    limit: int = 24,
) -> None:
    if not items:
        return
    sample = items[:limit]
    cols, tw, th = 6, 300, 225
    rows = (len(sample) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
    font = ImageFont.load_default()
    for idx, (img_p, gt_boxes, tag) in enumerate(sample):
        try:
            with Image.open(img_p) as op:
                im = ImageOps.exif_transpose(op).convert("RGB")
        except Exception:
            continue
        w, h = im.size
        draw = ImageDraw.Draw(im)
        lw = max(2, int(min(w, h) / 140))
        for cid, (x1, y1, x2, y2) in gt_boxes:
            draw.rectangle([x1, y1, x2, y2], outline=CLASS_COLORS[cid % 10], width=lw)
        tile = ImageOps.contain(im, (tw, th - 16), Image.Resampling.BILINEAR)
        x0, y0 = (idx % cols) * tw, (idx // cols) * th
        sheet.paste(tile, (x0 + (tw - tile.width) // 2, y0 + 16 + (th - 16 - tile.height) // 2))
        ImageDraw.Draw(sheet).text((x0 + 4, y0 + 2), f"{tag[:24]} ({len(gt_boxes)})", fill=(235, 235, 235), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)


def write_yolo_xyxy(dst: Path, boxes: list[tuple[int, tuple[float, float, float, float]]], w: int, h: int) -> None:
    lines = [
        f"{c} {((x1+x2)/2)/w:.6f} {((y1+y2)/2)/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"
        for c, (x1, y1, x2, y2) in boxes
    ]
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and purify existing V15 training sources for V16.")
    parser.add_argument("--src-img-dir", type=Path, default=V15_IMG_DIR)
    parser.add_argument("--src-lbl-dir", type=Path, default=V15_LBL_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "v16_audited_existing")
    parser.add_argument("--report-json", type=Path, default=REPO / "reports" / "v16_recovery" / "source_audit_v16.json")
    parser.add_argument("--sheets-dir", type=Path, default=REPO / "reports" / "v16_recovery" / "audit_sheets")
    parser.add_argument("--min-px", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    # 1. Protected leakage index (Gold Benchmark V16 + V9 Val + Locked Test 363 + Hinh_Anh_Rac + independent_v4g)
    print("Indexing protected benchmark hashes (Gold V16, V9 Val, Locked Test, Hinh_Anh_Rac)...", flush=True)
    prot_sha: set[str] = set()
    prot_dhash: list[int] = []
    for d in PROTECTED_DIRS:
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                prot_sha.add(sha256_file(p))
                with Image.open(p) as op:
                    prot_dhash.append(dhash64_im(ImageOps.exif_transpose(op)))
    print(f"Protected images indexed: {len(prot_sha)}", flush=True)

    print("Loading audit YOLOE model on RTX 2050...", flush=True)
    model = load_audit_yoloe(device=device)

    out_img = args.out_dir / "images"
    out_lbl = args.out_dir / "labels"
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    imgs = sorted(p for p in args.src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    print(f"Auditing {len(imgs)} V15 training images...", flush=True)

    bucket_in = Counter()
    bucket_kept = Counter()
    drop_reasons = Counter()
    cls_kept = Counter()
    tiny_specks_removed = 0
    seen_sha: set[str] = set()
    kept_manifest: list[dict] = []

    sheet_buckets_kept: dict[str, list] = {}
    sheet_buckets_drop: dict[str, list] = {}

    for idx, img_p in enumerate(imgs, start=1):
        bucket = classify_source_bucket(img_p.stem)
        bucket_in[bucket] += 1

        # Instant drop for broken synthetic datasets without touching GPU
        if bucket in ("v15binpack_synthetic", "v15dense_synthetic"):
            drop_reasons["drop_broken_synthetic"] += 1
            continue

        sha = sha256_file(img_p)
        if sha in seen_sha or sha in prot_sha:
            drop_reasons["drop_dup_or_protected"] += 1
            continue

        try:
            with Image.open(img_p) as op:
                rgb = ImageOps.exif_transpose(op).convert("RGB")
        except Exception:
            drop_reasons["drop_corrupt_image"] += 1
            continue

        dh = dhash64_im(rgb)
        if any((dh ^ r).bit_count() <= 5 for r in prot_dhash):
            drop_reasons["drop_dhash_protected"] += 1
            continue

        w, h = rgb.size
        gt_boxes, n_tiny = parse_gt_xyxy(args.src_lbl_dir / f"{img_p.stem}.txt", w, h, min_px=args.min_px)
        tiny_specks_removed += n_tiny

        # Run YOLOE cross-audit
        preds = predict_audit_yoloe(model, rgb, device=device)
        keep, reason = evaluate_image_audit(bucket, gt_boxes, preds, width=w, height=h)

        if keep:
            seen_sha.add(sha)
            bucket_kept[bucket] += 1
            link_or_copy(img_p, out_img / img_p.name)
            write_yolo_xyxy(out_lbl / f"{img_p.stem}.txt", gt_boxes, w, h)
            for cid, _ in gt_boxes:
                cls_kept[DETECTION_CLASS_NAMES[cid]] += 1
            kept_manifest.append(
                {"file": img_p.name, "bucket": bucket, "reason": reason, "sha256": sha, "num_boxes": len(gt_boxes)}
            )
            sheet_buckets_kept.setdefault(bucket, []).append((img_p, gt_boxes, img_p.stem))
        else:
            drop_reasons[reason] += 1
            sheet_buckets_drop.setdefault(reason, []).append((img_p, gt_boxes, f"{bucket}:{reason[5:]}"))

        if idx % 500 == 0 or idx == len(imgs):
            elapsed = time.perf_counter() - t0
            print(
                f"[{idx:04d}/{len(imgs):04d}] elapsed={elapsed:.1f}s | kept={sum(bucket_kept.values())} | "
                f"drops={dict(drop_reasons.most_common(5))}",
                flush=True,
            )

    # Render random 24-image visual audit sheets per kept bucket and top drop buckets
    rng = random.Random(1616)
    for bname, items in sheet_buckets_kept.items():
        rng.shuffle(items)
        render_audit_sheet(items, args.sheets_dir / f"kept_{bname}.jpg", limit=24)
    for rname, items in sheet_buckets_drop.items():
        rng.shuffle(items)
        render_audit_sheet(items, args.sheets_dir / f"{rname}.jpg", limit=24)

    (args.out_dir / "kept_manifest.json").write_text(
        json.dumps({"records": kept_manifest}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "input_total_images": len(imgs),
        "kept_total_images": sum(bucket_kept.values()),
        "dropped_total_images": len(imgs) - sum(bucket_kept.values()),
        "tiny_speck_boxes_stripped_lt_px": {"min_px": args.min_px, "count": tiny_specks_removed},
        "per_source_input": dict(sorted(bucket_in.items())),
        "per_source_kept": dict(sorted(bucket_kept.items())),
        "per_source_keep_rate_pct": {
            k: round(100.0 * bucket_kept.get(k, 0) / max(1, v), 1) for k, v in sorted(bucket_in.items())
        },
        "drop_reasons": dict(drop_reasons.most_common()),
        "kept_class_boxes": {n: cls_kept.get(n, 0) for n in DETECTION_CLASS_NAMES},
        "kept_total_boxes": sum(cls_kept.values()),
        "out_dir": str(args.out_dir),
        "sheets_dir": str(args.sheets_dir),
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== TASK 3 SOURCE AUDIT SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
