"""Build cluster-free V12 clean dataset (hardlinking V11 images, pruning bad cluster GT boxes that swallow >=2 inner GT objects)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
V11_DIR = REPO / "data" / "detection_v11_balanced"
V12_DIR = REPO / "data" / "detection_v12_clean"
V9_VAL = REPO / "data" / "detection_v9_quality_improved" / "images" / "val"
LOCKED_TEST = REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test"
CLASS_NAMES = (
    "battery", "biological", "cardboard", "clothes", "glass",
    "metal", "paper", "plastic", "shoes", "trash",
)


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prune_cluster_gt_lines(lines: list[str]) -> tuple[list[str], int]:
    parsed = []
    for ln in lines:
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        c = int(parts[0])
        xc, yc, w, h = (float(v) for v in parts[1:5])
        parsed.append((ln.strip(), c, xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2, w * h))
    if len(parsed) < 3:
        return [p[0] for p in parsed], 0

    drop = set()
    for i, b in enumerate(parsed):
        kids = 0
        for j, o in enumerate(parsed):
            if i == j or o[6] >= 0.75 * b[6] or o[6] <= 0:
                continue
            ix = max(0.0, min(b[4], o[4]) - max(b[2], o[2]))
            iy = max(0.0, min(b[5], o[5]) - max(b[3], o[3]))
            if (ix * iy) / o[6] >= 0.75:
                kids += 1
        if kids >= 2:
            drop.add(i)
    kept = [p[0] for idx, p in enumerate(parsed) if idx not in drop]
    return kept, len(drop)


def main() -> None:
    if V12_DIR.exists():
        shutil.rmtree(V12_DIR)
    img_out = V12_DIR / "images" / "train"
    lbl_out = V12_DIR / "labels" / "train"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    src_sharp_list = (V11_DIR / "train_v11_sharp.txt").read_text(encoding="utf-8").splitlines()
    unique_imgs = sorted({Path(p.strip()) for p in src_sharp_list if p.strip()})
    v11_lbl_dir = V11_DIR / "labels" / "train"

    pruned_boxes = 0
    pruned_files = 0
    path_map: dict[str, str] = {}
    for src_img in unique_imgs:
        dst_img = img_out / src_img.name
        link_or_copy(src_img, dst_img)
        path_map[src_img.resolve().as_posix()] = dst_img.resolve().as_posix()

        src_lbl = v11_lbl_dir / f"{src_img.stem}.txt"
        dst_lbl = lbl_out / f"{src_img.stem}.txt"
        raw_lines = src_lbl.read_text(encoding="utf-8").splitlines() if src_lbl.is_file() else []
        clean_lines, n_drop = prune_cluster_gt_lines(raw_lines)
        if n_drop:
            pruned_boxes += n_drop
            pruned_files += 1
        dst_lbl.write_text(("\n".join(clean_lines) + "\n") if clean_lines else "", encoding="utf-8")

    new_list = [path_map[Path(p.strip()).resolve().as_posix()] for p in src_sharp_list if p.strip()]
    train_txt = V12_DIR / "train_v12_clean.txt"
    train_txt.write_text("\n".join(new_list) + "\n", encoding="utf-8")

    yaml_text = "\n".join(
        [
            f"path: {V12_DIR.resolve().as_posix()}",
            f"train: {train_txt.resolve().as_posix()}",
            f"val: {V9_VAL.resolve().as_posix()}",
            f"test: {LOCKED_TEST.resolve().as_posix()}",
            "nc: 10",
            "names:",
            *[f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)],
            "",
        ]
    )
    (V12_DIR / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    summary = {
        "unique_images": len(unique_imgs),
        "epoch_entries": len(new_list),
        "cluster_gt_boxes_pruned": pruned_boxes,
        "files_cleaned": pruned_files,
        "dataset_yaml": str((V12_DIR / "dataset.yaml").resolve()),
    }
    (V12_DIR / "v12_clean_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== V12 CLEAN DATASET READY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
