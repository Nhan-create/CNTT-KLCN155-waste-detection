"""Assemble initial YOLOE-draft Gold Benchmark & 20-image Calibration Pack for Task 2 human review.

Uses NTFS hardlinks (os.link) so disk space on D: is preserved. Every draft record starts with
`human_verified: false` until reviewed in `scripts/review_gold_app.py` (or CVAT/LabelImg).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.detection.schema import DETECTION_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

CALIBRATION_PRIORITY_SUBSTRINGS = (
    "kho_19_",
    "kho_20_",
    "kho_14_",
    "kho_17_",
    "kho_11_",
    "kho_12_",
    "kho_13_",
    "kho_18_",
    "images (17)",
    "images (15)",
    "1793934358083",
    "1793936071257",
    "1794326480808",
    "kho_01_",
    "kho_04_",
    "kho_07_",
)


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build draft Gold Benchmark + 20-image calibration pack.")
    parser.add_argument("--pos-img-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--pos-lbl-dir", type=Path, required=True)
    parser.add_argument("--hn-img-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "benchmark_gold_v16_draft")
    parser.add_argument("--val-ratio", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = args.out_dir
    for sub in ("images/val", "images/test", "labels/val", "labels/test", "calibration_20/images", "calibration_20/labels"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    seen_sha: set[str] = set()
    pos_items: list[tuple[Path, Path, str]] = []
    for d in args.pos_img_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            h = sha256_file(p)
            if h in seen_sha:
                continue
            seen_sha.add(h)
            lbl = args.pos_lbl_dir / f"{p.stem}.txt"
            pos_items.append((p, lbl, h))

    hn_items: list[tuple[Path, str]] = []
    if args.hn_img_dir.is_dir():
        for p in sorted(args.hn_img_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            h = sha256_file(p)
            if h in seen_sha:
                continue
            seen_sha.add(h)
            hn_items.append((p, h))

    rng = random.Random(args.seed)
    rng.shuffle(pos_items)
    rng.shuffle(hn_items)

    n_val_pos = int(round(len(pos_items) * args.val_ratio))
    n_val_hn = int(round(len(hn_items) * args.val_ratio))

    splits = {
        "val": [(p, lbl, h, False) for p, lbl, h in pos_items[:n_val_pos]]
        + [(p, None, h, True) for p, h in hn_items[:n_val_hn]],
        "test": [(p, lbl, h, False) for p, lbl, h in pos_items[n_val_pos:]]
        + [(p, None, h, True) for p, h in hn_items[n_val_hn:]],
    }

    records: list[dict] = []
    cls_totals = {"val": Counter(), "test": Counter()}
    for split, items in splits.items():
        for idx, (img_p, lbl_p, h, is_hn) in enumerate(items):
            safe_name = f"{'hn' if is_hn else 'pos'}_{idx:04d}_{img_p.name.replace(' ', '_')}"
            dst_im = out / "images" / split / safe_name
            dst_lb = out / "labels" / split / f"{Path(safe_name).stem}.txt"
            link_or_copy(img_p, dst_im)
            if is_hn or lbl_p is None or not lbl_p.is_file():
                dst_lb.write_text("", encoding="utf-8")
                n_boxes = 0
            else:
                text = lbl_p.read_text(encoding="utf-8", errors="ignore")
                dst_lb.write_text(text, encoding="utf-8")
                lines = [l.strip() for l in text.splitlines() if l.strip()]
                n_boxes = len(lines)
                for l in lines:
                    cid = int(l.split()[0])
                    if 0 <= cid < len(DETECTION_CLASS_NAMES):
                        cls_totals[split][DETECTION_CLASS_NAMES[cid]] += 1
            records.append(
                {
                    "key": f"{split}/{safe_name}",
                    "split": split,
                    "file": safe_name,
                    "source_file": str(img_p),
                    "sha256": h,
                    "hard_negative": is_hn,
                    "draft_boxes": n_boxes,
                    "human_verified": False,
                }
            )

    # Pick 20-image Calibration Batch (16 priority real waste + 4 Hard Negatives)
    cal_pos: list[tuple[Path, Path]] = []
    used_cal: set[Path] = set()
    for token in CALIBRATION_PRIORITY_SUBSTRINGS:
        for p, lbl, _ in pos_items:
            if p not in used_cal and token in p.name.lower():
                cal_pos.append((p, lbl))
                used_cal.add(p)
                break
        if len(cal_pos) >= 16:
            break
    for p, lbl, _ in pos_items:
        if len(cal_pos) >= 16:
            break
        if p not in used_cal:
            cal_pos.append((p, lbl))
            used_cal.add(p)

    for i, (p, lbl) in enumerate(cal_pos[:16], start=1):
        name = f"cal_{i:02d}_{p.name.replace(' ', '_')}"
        link_or_copy(p, out / "calibration_20" / "images" / name)
        txt = lbl.read_text(encoding="utf-8", errors="ignore") if lbl.is_file() else ""
        (out / "calibration_20" / "labels" / f"{Path(name).stem}.txt").write_text(txt, encoding="utf-8")

    for i, (p, _) in enumerate(hn_items[:4], start=17):
        name = f"cal_{i:02d}_hn_{p.name.replace(' ', '_')}"
        link_or_copy(p, out / "calibration_20" / "images" / name)
        (out / "calibration_20" / "labels" / f"{Path(name).stem}.txt").write_text("", encoding="utf-8")

    yaml_text = (
        f"path: {out.resolve().as_posix()}\n"
        f"val: images/val\n"
        f"test: images/test\n"
        "nc: 10\n"
        "names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(DETECTION_CLASS_NAMES))
        + "\n"
    )
    (out / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    (out / "gold_manifest.json").write_text(
        json.dumps({"records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "out_dir": str(out),
        "val_images": len(splits["val"]),
        "test_images": len(splits["test"]),
        "calibration_images": 20,
        "val_draft_class_boxes": {n: cls_totals["val"].get(n, 0) for n in DETECTION_CLASS_NAMES},
        "test_draft_class_boxes": {n: cls_totals["test"].get(n, 0) for n in DETECTION_CLASS_NAMES},
    }
    (out / "draft_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
