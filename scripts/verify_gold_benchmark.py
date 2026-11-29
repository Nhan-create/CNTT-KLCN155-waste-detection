"""Verify integrity, class coverage, human verification, and zero-leakage of Gold Benchmark V16."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.detection.schema import DETECTION_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_COLORS = [
    (180, 83, 9), (21, 128, 61), (146, 64, 14), (126, 34, 206), (3, 105, 161),
    (71, 85, 105), (37, 99, 235), (15, 118, 110), (157, 23, 77), (220, 38, 38),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dhash64(path: Path) -> int:
    with Image.open(path) as im:
        g = np.asarray(
            ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.Resampling.BILINEAR),
            dtype=np.int16,
        )
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def parse_yolo_label(lbl_path: Path) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    errors: list[str] = []
    boxes: list[tuple[int, float, float, float, float]] = []
    if not lbl_path.is_file():
        return boxes, [f"Missing label file: {lbl_path.name}"]
    for line_no, raw in enumerate(lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        s = raw.strip()
        if not s:
            continue
        ps = s.split()
        if len(ps) < 5:
            errors.append(f"{lbl_path.name}:{line_no} malformed (<5 tokens)")
            continue
        try:
            cid = int(ps[0])
            xc, yc, bw, bh = (float(v) for v in ps[1:5])
        except ValueError:
            errors.append(f"{lbl_path.name}:{line_no} non-numeric values")
            continue
        if not (0 <= cid < len(DETECTION_CLASS_NAMES)):
            errors.append(f"{lbl_path.name}:{line_no} invalid class_id {cid}")
            continue
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.004 <= bw <= 1.0 and 0.004 <= bh <= 1.0):
            errors.append(f"{lbl_path.name}:{line_no} out-of-range box ({xc},{yc},{bw},{bh})")
            continue
        boxes.append((cid, xc, yc, bw, bh))
    return boxes, errors


def audit_split(split_name: str, img_dir: Path, lbl_dir: Path) -> dict:
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if img_dir.is_dir() else []
    cls_counts = Counter()
    zero_box_imgs = 0
    dense_imgs = 0
    schema_errors: list[str] = []
    sha_map: dict[str, str] = {}
    dhash_map: dict[str, int] = {}

    for p in imgs:
        sha_map[p.name] = sha256_file(p)
        dhash_map[p.name] = dhash64(p)
        boxes, errs = parse_yolo_label(lbl_dir / f"{p.stem}.txt")
        schema_errors.extend(errs)
        if not boxes:
            zero_box_imgs += 1
        if len(boxes) >= 6:
            dense_imgs += 1
        for cid, *_ in boxes:
            cls_counts[DETECTION_CLASS_NAMES[cid]] += 1

    return {
        "split": split_name,
        "num_images": len(imgs),
        "total_boxes": sum(cls_counts.values()),
        "zero_box_images": zero_box_imgs,
        "dense_ge6_images": dense_imgs,
        "class_boxes": {name: cls_counts.get(name, 0) for name in DETECTION_CLASS_NAMES},
        "schema_errors": schema_errors[:50],
        "schema_error_count": len(schema_errors),
        "sha_map": sha_map,
        "dhash_map": dhash_map,
    }


def find_cross_overlap(
    a_sha: dict[str, str],
    a_dh: dict[str, int],
    b_sha: dict[str, str],
    b_dh: dict[str, int],
    *,
    max_hamming: int = 5,
) -> tuple[list[tuple[str, str]], list[tuple[str, str, int]]]:
    b_sha_inv: dict[str, list[str]] = {}
    for name, h in b_sha.items():
        b_sha_inv.setdefault(h, []).append(name)
    exact: list[tuple[str, str]] = []
    for name, h in a_sha.items():
        for match in b_sha_inv.get(h, ()):
            exact.append((name, match))

    b_items = list(b_dh.items())
    near: list[tuple[str, str, int]] = []
    for name, dh in a_dh.items():
        for bname, bdh in b_items:
            dist = (dh ^ bdh).bit_count()
            if dist <= max_hamming:
                near.append((name, bname, dist))
                if len(near) >= 50:
                    return exact, near
    return exact, near


def render_split_sheet(img_dir: Path, lbl_dir: Path, out_path: Path, limit: int = 24) -> None:
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)[:limit] if img_dir.is_dir() else []
    if not imgs:
        return
    cols, tw, th = 6, 300, 225
    rows = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
    font = ImageFont.load_default()
    for idx, p in enumerate(imgs):
        with Image.open(p) as opened:
            im = ImageOps.exif_transpose(opened).convert("RGB")
        w, h = im.size
        draw = ImageDraw.Draw(im)
        boxes, _ = parse_yolo_label(lbl_dir / f"{p.stem}.txt")
        lw = max(2, int(min(w, h) / 140))
        for cid, xc, yc, bw, bh in boxes:
            x1, y1 = (xc - bw / 2) * w, (yc - bh / 2) * h
            x2, y2 = (xc + bw / 2) * w, (yc + bh / 2) * h
            draw.rectangle([x1, y1, x2, y2], outline=CLASS_COLORS[cid % 10], width=lw)
        tile = ImageOps.contain(im, (tw, th - 16), Image.Resampling.BILINEAR)
        x0, y0 = (idx % cols) * tw, (idx // cols) * th
        sheet.paste(tile, (x0 + (tw - tile.width) // 2, y0 + 16 + (th - 16 - tile.height) // 2))
        sdraw = ImageDraw.Draw(sheet)
        sdraw.text((x0 + 4, y0 + 2), f"{p.stem[:32]} ({len(boxes)})", fill=(235, 235, 235), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Gold Benchmark V16 integrity and zero leakage.")
    parser.add_argument("--gold-dir", type=Path, default=REPO / "data" / "benchmark_gold_v16")
    parser.add_argument("--train-dir", type=Path, default=None, help="Optional train images dir to check zero leakage against")
    parser.add_argument("--min-val-per-class", type=int, default=25)
    parser.add_argument("--min-test-per-class", type=int, default=35)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any gate fails")
    args = parser.parse_args()

    val_info = audit_split("gold_val", args.gold_dir / "images" / "val", args.gold_dir / "labels" / "val")
    test_info = audit_split("gold_test", args.gold_dir / "images" / "test", args.gold_dir / "labels" / "test")

    val_test_exact, val_test_near = find_cross_overlap(
        val_info["sha_map"], val_info["dhash_map"], test_info["sha_map"], test_info["dhash_map"]
    )

    train_leaks = {"exact": [], "near": []}
    if args.train_dir is not None and args.train_dir.is_dir():
        train_imgs = sorted(p for p in args.train_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        tr_sha = {p.name: sha256_file(p) for p in train_imgs}
        tr_dh = {p.name: dhash64(p) for p in train_imgs}
        ex_v, nr_v = find_cross_overlap(tr_sha, tr_dh, val_info["sha_map"], val_info["dhash_map"])
        ex_t, nr_t = find_cross_overlap(tr_sha, tr_dh, test_info["sha_map"], test_info["dhash_map"])
        train_leaks["exact"] = ex_v + ex_t
        train_leaks["near"] = nr_v + nr_t

    manifest_path = args.gold_dir / "gold_manifest.json"
    unverified = 0
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = manifest.get("records", manifest) if isinstance(manifest, dict) else manifest
        unverified = sum(1 for r in records if isinstance(r, dict) and r.get("human_verified") is not True)
    else:
        unverified = val_info["num_images"] + test_info["num_images"]

    failures: list[str] = []
    if val_info["schema_error_count"] or test_info["schema_error_count"]:
        failures.append(f"Schema errors: val={val_info['schema_error_count']}, test={test_info['schema_error_count']}")
    if val_test_exact or val_test_near:
        failures.append(f"Val/Test overlap: exact={len(val_test_exact)}, near_dhash={len(val_test_near)}")
    if train_leaks["exact"] or train_leaks["near"]:
        failures.append(f"Train leakage: exact={len(train_leaks['exact'])}, near_dhash={len(train_leaks['near'])}")
    low_val = {k: v for k, v in val_info["class_boxes"].items() if v < args.min_val_per_class}
    low_test = {k: v for k, v in test_info["class_boxes"].items() if v < args.min_test_per_class}
    if low_val:
        failures.append(f"Gold Val classes below {args.min_val_per_class}: {low_val}")
    if low_test:
        failures.append(f"Gold Test classes below {args.min_test_per_class}: {low_test}")
    if unverified > 0:
        failures.append(f"Unverified images in manifest: {unverified}")

    render_split_sheet(args.gold_dir / "images" / "val", args.gold_dir / "labels" / "val", args.gold_dir / "audit_val_sheet.jpg")
    render_split_sheet(args.gold_dir / "images" / "test", args.gold_dir / "labels" / "test", args.gold_dir / "audit_test_sheet.jpg")

    report = {
        "gold_dir": str(args.gold_dir),
        "val": {k: v for k, v in val_info.items() if k not in ("sha_map", "dhash_map")},
        "test": {k: v for k, v in test_info.items() if k not in ("sha_map", "dhash_map")},
        "val_test_exact_overlap": len(val_test_exact),
        "val_test_near_overlap": len(val_test_near),
        "train_exact_leakage": len(train_leaks["exact"]),
        "train_near_leakage": len(train_leaks["near"]),
        "unverified_count": unverified,
        "gate_pass": len(failures) == 0,
        "failures": failures,
    }
    out_json = args.gold_dir / "verification_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.strict and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
