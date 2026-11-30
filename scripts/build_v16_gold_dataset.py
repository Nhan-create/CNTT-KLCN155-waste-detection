"""Task 5 (#7): Build hardlinked, zero-leakage `data/detection_v16_gold` + Checkpoint 2 (100-img audit sheets).

Combines:
  - Task 3: `data/v16_audited_existing`
  - Task 4: `data/v16_vn_field_pack/positives` & `hard_negatives`
  - Task 5: `data/v16_scarce_and_dense_pack` (clean scarce-class & dense real scenes + <=200 neural-seg Copy-Paste)
And hardlinks `data/benchmark_gold_v16` Gold Val into `val` split (keeping Gold Test & Locked Test 363 strictly outside).

Guarantees:
  - Uses NTFS hardlinks (`os.link`) for all images already <= 1280px to preserve >= 20 GB free on D:.
  - Downscales any oversized (>1280px) image once to JPEG q=90 so RTX 2050 training runs 3-4x faster.
  - Strict zero leakage (`SHA-256` & `dHash64 <= 5`) against Gold Val, Gold Test, V9 Val 259,
    Locked Test 363, independent_v4g, and D:\\Hinh_Anh_Rac.
  - Exports 4 x 25 = 100 random Checkpoint 2 audit contact sheets + a dedicated Copy-Paste QA sheet.
"""

from __future__ import annotations

import argparse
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

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.prelabel_yoloe_10cls import CLASS_COLORS
from scripts.verify_gold_benchmark import parse_yolo_label
from src.detection.schema import DETECTION_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SHORT_NAMES = ["bat", "bio", "crd", "clo", "gls", "mtl", "pap", "pls", "sho", "trs"]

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


def dhash64_file(path: Path) -> int:
    with Image.open(path) as op:
        return dhash64_im(ImageOps.exif_transpose(op))


def link_or_resize_image(src: Path, dst: Path, *, max_side: int = 1280) -> tuple[str, int, int, int]:
    """Hardlink `src` -> `dst` if <= max_side and same drive; otherwise resize to JPEG q=90.

    Returns (mode, width, height, post_dhash64).
    """
    with Image.open(src) as op:
        rgb = ImageOps.exif_transpose(op).convert("RGB")
        w, h = rgb.size
        needs_resize = max(w, h) > max_side
        exif_orient = op.getexif().get(274, 1) if hasattr(op, "getexif") else 1
        needs_reencode = needs_resize or exif_orient != 1 or src.suffix.lower() not in (".jpg", ".jpeg")

    if not needs_reencode:
        try:
            os.link(src, dst)
            return "hardlink", w, h, dhash64_im(rgb)
        except OSError:
            shutil.copy2(src, dst)
            return "copy", w, h, dhash64_im(rgb)

    if needs_resize:
        rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    jpg = buf.getvalue()
    dst.write_bytes(jpg)
    with Image.open(io.BytesIO(jpg)) as op2:
        post = op2.convert("RGB")
        return "resized_jpg", post.size[0], post.size[1], dhash64_im(post)


def dedup_garment_overlaps(
    boxes: list[tuple[int, float, float, float, float]],
    *,
    is_single_item_source: bool = False,
) -> list[tuple[int, float, float, float, float]]:
    """Suppress spurious cardboard/paper/plastic boxes overlapping clothes(3) or shoes(8) on garment photos."""
    if not is_single_item_source or len(boxes) <= 1:
        return boxes
    garments = [b for b in boxes if b[0] in (3, 8)]
    if not garments:
        return boxes

    def _xyxy(b: tuple[int, float, float, float, float]) -> tuple[float, float, float, float]:
        _, xc, yc, bw, bh = b
        return (xc - bw / 2.0, yc - bh / 2.0, xc + bw / 2.0, yc + bh / 2.0)

    kept: list[tuple[int, float, float, float, float]] = []
    for b in boxes:
        cid = b[0]
        if cid in (2, 6, 7):  # cardboard / paper / plastic false-overlap on clothes/shoes
            ax1, ay1, ax2, ay2 = _xyxy(b)
            a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            drop = False
            for g in garments:
                gx1, gy1, gx2, gy2 = _xyxy(g)
                g_area = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
                inter = max(0.0, min(ax2, gx2) - max(ax1, gx1)) * max(0.0, min(ay2, gy2) - max(ay1, gy1))
                if inter <= 0:
                    continue
                iou = inter / max(a_area + g_area - inter, 1e-9)
                cont_a = inter / max(a_area, 1e-9)
                cont_g = inter / max(g_area, 1e-9)
                if iou >= 0.35 or cont_a >= 0.55 or cont_g >= 0.55:
                    drop = True
                    break
            if drop:
                continue
        kept.append(b)
    return kept or boxes


def write_dataset_yaml(out_dir: Path) -> Path:
    yaml_path = out_dir / "dataset.yaml"
    lines = [
        f"path: {out_dir.as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(DETECTION_CLASS_NAMES)}",
        "names:",
    ]
    for idx, name in enumerate(DETECTION_CLASS_NAMES):
        lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def render_audit_sheet_25(img_paths: list[Path], lbl_dir: Path, out_path: Path, title_prefix: str = "") -> None:
    if not img_paths:
        return
    cols, tw, th = 5, 320, 240
    rows = (len(img_paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (18, 18, 18))
    font = ImageFont.load_default()
    for idx, p in enumerate(img_paths):
        try:
            with Image.open(p) as op:
                im = ImageOps.exif_transpose(op).convert("RGB")
        except Exception:
            continue
        w, h = im.size
        boxes, _ = parse_yolo_label(lbl_dir / f"{p.stem}.txt")
        draw = ImageDraw.Draw(im)
        lw = max(2, int(min(w, h) / 130))
        for cid, xc, yc, bw, bh in boxes:
            x1 = max(0.0, min(float(w), (xc - bw / 2) * w))
            y1 = max(0.0, min(float(h), (yc - bh / 2) * h))
            x2 = max(x1 + 1.0, min(float(w), (xc + bw / 2) * w))
            y2 = max(y1 + 1.0, min(float(h), (yc + bh / 2) * h))
            col = CLASS_COLORS[cid % 10]
            draw.rectangle([x1, y1, x2, y2], outline=col, width=lw)
            ty0 = max(0.0, y1 - 12.0)
            ty1 = max(ty0 + 12.0, y1)
            tx1 = min(float(w), x1 + 24.0)
            if tx1 > x1:
                draw.rectangle([x1, ty0, tx1, min(float(h), ty1)], fill=col)
            draw.text((x1 + 2, ty0 + 1), SHORT_NAMES[cid % 10], fill=(255, 255, 255), font=font)
        tile = ImageOps.contain(im, (tw, th - 16), Image.Resampling.BILINEAR)
        x0, y0 = (idx % cols) * tw, (idx // cols) * th
        sheet.paste(tile, (x0 + (tw - tile.width) // 2, y0 + 16 + (th - 16 - tile.height) // 2))
        sdraw = ImageDraw.Draw(sheet)
        tag = f"{title_prefix}#{idx+1} {p.stem[:26]} ({len(boxes)})"
        sdraw.text((x0 + 4, y0 + 2), tag, fill=(238, 238, 238), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)


def evaluate_dataset_gates(
    *,
    train_images: int,
    protected_exact_leaks: int,
    protected_near_leaks: int,
    schema_error_count: int,
    oversized_count: int,
    free_gb: float,
    class_boxes: dict[str, int],
    min_class_boxes: int = 1200,
    min_free_gb: float = 20.0,
) -> list[str]:
    failures: list[str] = []
    if protected_exact_leaks or protected_near_leaks:
        failures.append(f"Protected leakage: exact={protected_exact_leaks}, near_dhash={protected_near_leaks}")
    if schema_error_count > 0:
        failures.append(f"Label schema errors: {schema_error_count}")
    if oversized_count > 0:
        failures.append(f"Oversized images > 1280px: {oversized_count}")
    if free_gb < min_free_gb:
        failures.append(f"Drive free space {free_gb:.2f}GB < {min_free_gb:.1f}GB")
    if train_images < 4000:
        failures.append(f"Train image count too low: {train_images} < 4000")
    low_cls = {k: v for k, v in class_boxes.items() if v < min_class_boxes}
    if low_cls:
        failures.append(f"Classes below {min_class_boxes} boxes: {low_cls}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Build hardlinked zero-leakage data/detection_v16_gold.")
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "detection_v16_gold")
    parser.add_argument("--gold-dir", type=Path, default=REPO / "data" / "benchmark_gold_v16")
    parser.add_argument("--sheets-dir", type=Path, default=REPO / "reports" / "v16_recovery" / "checkpoint2_sheets")
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=1605)
    parser.add_argument("--min-class-boxes", type=int, default=1200)
    parser.add_argument(
        "--extra-pool",
        action="append",
        default=[],
        help="Optional extra training pool formatted as TAG|IMAGES_DIR|LABELS_DIR (repeatable)",
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()

    # 1. Index all protected benchmark images (must have ZERO exact or near-dHash overlap with Train)
    print("Indexing protected benchmark & holdout sets...", flush=True)
    prot_sha: set[str] = set()
    prot_dh: list[int] = []
    for d in PROTECTED_DIRS:
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                prot_sha.add(sha256_file(p))
                prot_dh.append(dhash64_file(p))
    print(f"Protected index ready: {len(prot_sha)} unique hashes ({time.perf_counter()-t0:.1f}s).", flush=True)

    # 2. Prepare clean destination directories
    out = args.out_dir
    if out.exists():
        shutil.rmtree(out)
    tr_img_dir = out / "images" / "train"
    tr_lbl_dir = out / "labels" / "train"
    va_img_dir = out / "images" / "val"
    va_lbl_dir = out / "labels" / "val"
    for d in (tr_img_dir, tr_lbl_dir, va_img_dir, va_lbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 3. Collect input training pools in priority order
    sources: list[tuple[str, Path, Path]] = [
        ("t3", REPO / "data" / "v16_audited_existing" / "images", REPO / "data" / "v16_audited_existing" / "labels"),
        ("t4pos", REPO / "data" / "v16_vn_field_pack" / "positives" / "images", REPO / "data" / "v16_vn_field_pack" / "positives" / "labels"),
        ("t4hn", REPO / "data" / "v16_vn_field_pack" / "hard_negatives" / "images", REPO / "data" / "v16_vn_field_pack" / "hard_negatives" / "labels"),
        ("t5rf", REPO / "data" / "v16_scarce_and_dense_pack" / "images", REPO / "data" / "v16_scarce_and_dense_pack" / "labels"),
    ]
    for spec in args.extra_pool:
        parts = spec.split("|")
        if len(parts) != 3:
            raise SystemExit(f"Invalid --extra-pool spec (expected TAG|IMAGES_DIR|LABELS_DIR): {spec}")
        sources.append((parts[0].strip(), Path(parts[1].strip()), Path(parts[2].strip())))

    train_sha: set[str] = set()
    link_modes = Counter()
    pool_counts = Counter()
    source_prefix_counts = Counter()
    skipped = Counter()
    cls_counts = Counter()
    schema_error_count = 0
    zero_box_imgs = 0
    dense_ge4 = 0
    dense_ge6 = 0
    oversized = 0
    train_paths: list[Path] = []
    copypaste_paths: list[Path] = []

    for pool_tag, s_img_dir, s_lbl_dir in sources:
        if not s_img_dir.is_dir():
            print(f"  [WARN] Missing source pool {s_img_dir}, skipping.", flush=True)
            continue
        imgs = sorted(p for p in s_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        print(f"Merging [{pool_tag}] ({len(imgs)} candidates)...", flush=True)
        for p in imgs:
            lbl_src = s_lbl_dir / f"{p.stem}.txt"
            boxes, errs = parse_yolo_label(lbl_src)
            if errs:
                skipped["bad_label"] += 1
                schema_error_count += len(errs)
                continue
            dst_stem = f"{pool_tag}__{p.stem}"
            dst_img = tr_img_dir / f"{dst_stem}.jpg"
            dst_lbl = tr_lbl_dir / f"{dst_stem}.txt"

            mode, w, h, post_dh = link_or_resize_image(p, dst_img, max_side=args.max_side)
            post_sha = sha256_file(dst_img)

            # Enforce strict zero leakage against Protected & zero exact dups inside Train
            if post_sha in prot_sha:
                dst_img.unlink(missing_ok=True)
                skipped["prot_exact_leak"] += 1
                continue
            if any((post_dh ^ r).bit_count() <= 5 for r in prot_dh):
                dst_img.unlink(missing_ok=True)
                skipped["prot_near_leak"] += 1
                continue
            if post_sha in train_sha:
                dst_img.unlink(missing_ok=True)
                skipped["train_exact_dup"] += 1
                continue

            if max(w, h) > args.max_side:
                oversized += 1

            # Clean cross-class garment overlaps on single-garment photos (hfkhoa / khptr)
            boxes = dedup_garment_overlaps(
                boxes, is_single_item_source=p.stem.startswith(("hfkhoa_", "khptr_"))
            )
            # Write clean normalized label text
            clean_lines = [f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in boxes]
            dst_lbl.write_text(("\n".join(clean_lines) + "\n") if clean_lines else "", encoding="utf-8")

            train_sha.add(post_sha)
            link_modes[mode] += 1
            pool_counts[pool_tag] += 1
            source_prefix_counts[f"{pool_tag}:{p.stem.split('_')[0]}"] += 1
            train_paths.append(dst_img)
            if p.stem.startswith("segcp_"):
                copypaste_paths.append(dst_img)

            if not boxes:
                zero_box_imgs += 1
            if len(boxes) >= 4:
                dense_ge4 += 1
            if len(boxes) >= 6:
                dense_ge6 += 1
            for cid, *_ in boxes:
                cls_counts[DETECTION_CLASS_NAMES[cid]] += 1

    # 4. Hardlink Gold Val cleanly into `images/val` & `labels/val`
    gold_val_imgs = sorted(
        p for p in (args.gold_dir / "images" / "val").iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    for p in gold_val_imgs:
        dst_img = va_img_dir / f"{p.stem}.jpg"
        dst_lbl = va_lbl_dir / f"{p.stem}.txt"
        link_or_resize_image(p, dst_img, max_side=args.max_side)
        src_lbl = args.gold_dir / "labels" / "val" / f"{p.stem}.txt"
        if src_lbl.is_file():
            shutil.copy2(src_lbl, dst_lbl)
        else:
            dst_lbl.write_text("", encoding="utf-8")

    yaml_path = write_dataset_yaml(out)

    # 5. Independent post-build zero-leakage re-verification on final `images/train`
    print("\nRunning independent post-build zero-leakage check on final train split...", flush=True)
    final_exact_leaks = 0
    final_near_leaks = 0
    for p in train_paths:
        if sha256_file(p) in prot_sha:
            final_exact_leaks += 1
        dh = dhash64_file(p)
        if any((dh ^ r).bit_count() <= 5 for r in prot_dh):
            final_near_leaks += 1

    assert final_exact_leaks == 0, f"FATAL: {final_exact_leaks} exact leaks found in detection_v16_gold!"
    assert final_near_leaks == 0, f"FATAL: {final_near_leaks} near-dHash leaks found in detection_v16_gold!"

    # 6. Export Checkpoint 2 Audit Sheets: 4 x 25 = 100 uniform random images + Copy-Paste QA sheet
    rng = random.Random(args.seed)
    audit_sample = list(train_paths)
    rng.shuffle(audit_sample)
    audit_100 = audit_sample[:100]
    sheets_written: list[str] = []
    for k in range(4):
        chunk = audit_100[k * 25 : (k + 1) * 25]
        if not chunk:
            continue
        sp = args.sheets_dir / f"checkpoint2_audit_{k*25+1:03d}_{(k+1)*25:03d}.jpg"
        render_audit_sheet_25(chunk, tr_lbl_dir, sp, title_prefix=f"S{k+1}:")
        sheets_written.append(str(sp))

    cp_sheet = None
    if copypaste_paths:
        rng.shuffle(copypaste_paths)
        cp_sp = args.sheets_dir / "checkpoint2_copypaste_25.jpg"
        render_audit_sheet_25(copypaste_paths[:25], tr_lbl_dir, cp_sp, title_prefix="CP:")
        cp_sheet = str(cp_sp)

    free_gb = round(shutil.disk_usage(out).free / (1024 ** 3), 2)
    class_boxes_dict = {n: cls_counts.get(n, 0) for n in DETECTION_CLASS_NAMES}
    failures = evaluate_dataset_gates(
        train_images=len(train_paths),
        protected_exact_leaks=final_exact_leaks,
        protected_near_leaks=final_near_leaks,
        schema_error_count=schema_error_count,
        oversized_count=oversized,
        free_gb=free_gb,
        class_boxes=class_boxes_dict,
        min_class_boxes=args.min_class_boxes,
    )

    stats = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "dataset_yaml": str(yaml_path),
        "train_images": len(train_paths),
        "val_images": len(gold_val_imgs),
        "train_total_boxes": sum(cls_counts.values()),
        "avg_boxes_per_train_image": round(sum(cls_counts.values()) / max(len(train_paths), 1), 2),
        "hard_negative_images": zero_box_imgs,
        "hard_negative_pct": round(100.0 * zero_box_imgs / max(len(train_paths), 1), 2),
        "dense_ge4_images": dense_ge4,
        "dense_ge4_pct": round(100.0 * dense_ge4 / max(len(train_paths), 1), 2),
        "dense_ge6_images": dense_ge6,
        "dense_ge6_pct": round(100.0 * dense_ge6 / max(len(train_paths), 1), 2),
        "copypaste_images": len(copypaste_paths),
        "class_boxes": class_boxes_dict,
        "pool_counts": dict(sorted(pool_counts.items())),
        "source_prefix_counts": dict(sorted(source_prefix_counts.items())),
        "link_modes": dict(sorted(link_modes.items())),
        "skipped_during_merge": dict(sorted(skipped.items())),
        "protected_exact_leaks": final_exact_leaks,
        "protected_near_leaks": final_near_leaks,
        "schema_error_count": schema_error_count,
        "oversized_gt_max_side": oversized,
        "drive_free_gb": free_gb,
        "checkpoint2_sheets": sheets_written,
        "checkpoint2_copypaste_sheet": cp_sheet,
        "gate_pass": len(failures) == 0,
        "failures": failures,
    }
    stats_path = out / "v16_dataset_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DETECTION V16 GOLD DATASET SUMMARY ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    if args.strict and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
