"""Verify Task 4 (#6) Vietnamese field pack: counts, schema, zero leakage, resolution cap, and 48-img sheets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.prelabel_yoloe_10cls import CLASS_COLORS
from scripts.verify_gold_benchmark import parse_yolo_label
from src.detection.schema import DETECTION_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

PROTECTED_DIRS = (
    REPO / "data" / "benchmark_gold_v16" / "images" / "val",
    REPO / "data" / "benchmark_gold_v16" / "images" / "test",
    REPO / "data" / "detection_v9_quality_improved" / "images" / "val",
    REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test",
    REPO / "data" / "benchmarks" / "independent_v4g",
    Path(r"D:\Hinh_Anh_Rac"),
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dhash64_im(im: Image.Image) -> int:
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def render_48_sheet(img_paths: list[Path], lbl_dir: Path, out_path: Path, *, seed: int = 16) -> None:
    if not img_paths:
        return
    sample = list(img_paths)
    random.Random(seed).shuffle(sample)
    sample = sample[:48]
    cols, tw, th = 8, 240, 180
    rows = (len(sample) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
    font = ImageFont.load_default()
    for idx, p in enumerate(sample):
        try:
            with Image.open(p) as op:
                im = ImageOps.exif_transpose(op).convert("RGB")
        except Exception:
            continue
        w, h = im.size
        boxes, _ = parse_yolo_label(lbl_dir / f"{p.stem}.txt")
        draw = ImageDraw.Draw(im)
        lw = max(2, int(min(w, h) / 140))
        for cid, xc, yc, bw, bh in boxes:
            draw.rectangle(
                [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h],
                outline=CLASS_COLORS[cid % 10],
                width=lw,
            )
        tile = ImageOps.contain(im, (tw, th - 14), Image.Resampling.BILINEAR)
        x0, y0 = (idx % cols) * tw, (idx // cols) * th
        sheet.paste(tile, (x0 + (tw - tile.width) // 2, y0 + 14 + (th - 14 - tile.height) // 2))
        ImageDraw.Draw(sheet).text((x0 + 3, y0 + 1), f"{p.stem[:22]} ({len(boxes)})", fill=(235, 235, 235), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=86)


def evaluate_pack_gates(
    *,
    pos_count: int,
    hn_count: int,
    min_pos: int,
    min_hn: int,
    exact_leaks: int,
    near_leaks: int,
    oversized: int,
    max_side: int,
    schema_error_count: int,
    empty_pos: int,
    nonempty_hn: int,
) -> list[str]:
    failures: list[str] = []
    if pos_count < min_pos:
        failures.append(f"Positive images {pos_count} < {min_pos}")
    if hn_count < min_hn:
        failures.append(f"Hard Negative images {hn_count} < {min_hn}")
    if exact_leaks or near_leaks:
        failures.append(f"Protected leakage detected: exact={exact_leaks}, near_dhash={near_leaks}")
    if oversized > 0:
        failures.append(f"Oversized images > {max_side}px: {oversized}")
    if schema_error_count or empty_pos or nonempty_hn:
        failures.append(
            f"Label issues: schema={schema_error_count}, empty_pos={empty_pos}, nonempty_hn={nonempty_hn}"
        )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Task 4 VN field waste + Hard Negative pack.")
    parser.add_argument("--pack-dir", type=Path, default=REPO / "data" / "v16_vn_field_pack")
    parser.add_argument("--min-pos", type=int, default=1000)
    parser.add_argument("--min-hn", type=int, default=500)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    pos_img_dir = args.pack_dir / "positives" / "images"
    pos_lbl_dir = args.pack_dir / "positives" / "labels"
    hn_img_dir = args.pack_dir / "hard_negatives" / "images"
    hn_lbl_dir = args.pack_dir / "hard_negatives" / "labels"

    prot_sha: set[str] = set()
    prot_dh: list[int] = []
    for d in PROTECTED_DIRS:
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                prot_sha.add(sha256_file(p))
                with Image.open(p) as op:
                    prot_dh.append(dhash64_im(ImageOps.exif_transpose(op)))

    pos_imgs = sorted(p for p in pos_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if pos_img_dir.is_dir() else []
    hn_imgs = sorted(p for p in hn_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if hn_img_dir.is_dir() else []

    cls_counts = Counter()
    source_counts = Counter()
    schema_errors: list[str] = []
    exact_leaks = 0
    near_leaks = 0
    oversized = 0
    dense_ge4 = 0
    dense_ge6 = 0
    empty_pos = 0
    nonempty_hn = 0

    for p in pos_imgs:
        source_counts[p.stem.split("_")[0]] += 1
        sha = sha256_file(p)
        if sha in prot_sha:
            exact_leaks += 1
        with Image.open(p) as op:
            rgb = ImageOps.exif_transpose(op).convert("RGB")
        if max(rgb.size) > args.max_side:
            oversized += 1
        dh = dhash64_im(rgb)
        if any((dh ^ r).bit_count() <= 5 for r in prot_dh):
            near_leaks += 1
        boxes, errs = parse_yolo_label(pos_lbl_dir / f"{p.stem}.txt")
        schema_errors.extend(errs)
        if not boxes:
            empty_pos += 1
        if len(boxes) >= 4:
            dense_ge4 += 1
        if len(boxes) >= 6:
            dense_ge6 += 1
        for cid, *_ in boxes:
            cls_counts[DETECTION_CLASS_NAMES[cid]] += 1

    for p in hn_imgs:
        source_counts[f"hn_{p.stem.split('_')[0]}"] += 1
        sha = sha256_file(p)
        if sha in prot_sha:
            exact_leaks += 1
        with Image.open(p) as op:
            rgb = ImageOps.exif_transpose(op).convert("RGB")
        if max(rgb.size) > args.max_side:
            oversized += 1
        dh = dhash64_im(rgb)
        if any((dh ^ r).bit_count() <= 5 for r in prot_dh):
            near_leaks += 1
        boxes, errs = parse_yolo_label(hn_lbl_dir / f"{p.stem}.txt")
        schema_errors.extend(errs)
        if boxes:
            nonempty_hn += 1

    sheets_dir = REPO / "reports" / "v16_recovery" / "task4_sheets"
    render_48_sheet(pos_imgs, pos_lbl_dir, sheets_dir / "task4_positives_48.jpg")
    render_48_sheet(hn_imgs, hn_lbl_dir, sheets_dir / "task4_hard_negatives_48.jpg")

    failures = evaluate_pack_gates(
        pos_count=len(pos_imgs),
        hn_count=len(hn_imgs),
        min_pos=args.min_pos,
        min_hn=args.min_hn,
        exact_leaks=exact_leaks,
        near_leaks=near_leaks,
        oversized=oversized,
        max_side=args.max_side,
        schema_error_count=len(schema_errors),
        empty_pos=empty_pos,
        nonempty_hn=nonempty_hn,
    )

    report = {
        "pack_dir": str(args.pack_dir),
        "positive_images": len(pos_imgs),
        "positive_total_boxes": sum(cls_counts.values()),
        "positive_dense_ge4": dense_ge4,
        "positive_dense_ge6": dense_ge6,
        "hard_negative_images": len(hn_imgs),
        "oversized_gt_max_side": oversized,
        "protected_exact_leaks": exact_leaks,
        "protected_near_leaks": near_leaks,
        "schema_error_count": len(schema_errors),
        "class_boxes": {n: cls_counts.get(n, 0) for n in DETECTION_CLASS_NAMES},
        "source_breakdown": dict(sorted(source_counts.items())),
        "sheets": {
            "positives_48": str(sheets_dir / "task4_positives_48.jpg"),
            "hard_negatives_48": str(sheets_dir / "task4_hard_negatives_48.jpg"),
        },
        "gate_pass": len(failures) == 0,
        "failures": failures,
    }
    out_json = args.pack_dir / "verify_vn_field_pack.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.strict and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
