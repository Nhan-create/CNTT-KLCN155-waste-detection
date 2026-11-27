"""Build leak-proof V11 detection dataset with cleaned Hard Negatives, verified staging additions, and exact 90/270-degree orientation + glare variants."""

from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

REPO = Path(__file__).resolve().parents[1]
V9_DIR = REPO / "data" / "detection_v9_quality_improved"
V10_DIR = REPO / "data" / "detection_v10_balanced"
LOCKED_TEST_DIR = REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test"
STAGING_DIR = REPO / "data" / "acquisition_staging"
QA_MANIFEST = REPO / "reports" / "autonomous_model_improvement" / "manifests" / "dataset_ai_qa_v4g.json"
REAL_AUDIT_DIR = Path(r"D:\Hinh_Anh_Rac")
V11_DIR = REPO / "data" / "detection_v11_balanced"

MAX_SIDE = 960

CLASS_NAMES = (
    "battery",
    "biological",
    "cardboard",
    "clothes",
    "glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
)

# Visually audited public_trash_bin images from V10 that actually contain visible trash/bags
CONTAMINATED_V10_HN_PREFIXES = (
    "v10_hn_public_trash_bin_000_",
    "v10_hn_public_trash_bin_002_",
    "v10_hn_public_trash_bin_012_",
    "v10_hn_public_trash_bin_016_",
    "v10_hn_public_trash_bin_017_",
)

# Verified clean real-waste staging subdirectories (explicitly excluding labels_auxiliary)
CLEAN_STAGING_LABEL_DIRS = (
    "batch_a_mini01/labels",
    "pilot_preview_3/labels",
    "task7_diverse_battery_batch/labels",
    "task8a_multiclass_batch/labels",
    "task8c_pm_review_representative_pack/labels",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_quarantined_hashes() -> set[str]:
    out: set[str] = set()
    if not QA_MANIFEST.is_file():
        return out
    payload = json.loads(QA_MANIFEST.read_text(encoding="utf-8"))
    records = payload if isinstance(payload, list) else payload.get("records", [])
    for rec in records:
        if not isinstance(rec, dict):
            continue
        status = str(
            rec.get("ai_qa_status") or rec.get("status") or rec.get("qa_status") or ""
        ).upper()
        if "QUARANTIN" in status or "REJECT" in status:
            h = rec.get("sha256") or rec.get("image_sha256")
            if isinstance(h, str) and len(h) >= 32:
                out.add(h.lower())
    return out


def hash_image_dir(directory: Path) -> set[str]:
    hashes: set[str] = set()
    if not directory.is_dir():
        return hashes
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            hashes.add(sha256_file(p))
    return hashes


def parse_valid_yolo_lines(label_path: Path) -> list[tuple[int, float, float, float, float]] | None:
    raw = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    clean: list[tuple[int, float, float, float, float]] = []
    for ln in raw:
        parts = ln.strip().split()
        if not parts:
            continue
        if len(parts) < 5:
            return None
        try:
            cls_id = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            return None
        if not (0 <= cls_id < len(CLASS_NAMES)):
            return None
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.005 <= w <= 1.0 and 0.005 <= h <= 1.0):
            return None
        clean.append((cls_id, xc, yc, w, h))
    return clean


def format_yolo_lines(boxes: list[tuple[int, float, float, float, float]]) -> str:
    if not boxes:
        return ""
    return "\n".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in boxes) + "\n"


def save_resized_copy(src: Path, dst: Path, max_side: int = MAX_SIDE) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as opened:
        im = ImageOps.exif_transpose(opened).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            im.save(dst, format="JPEG", quality=92)
            return
    # Already <= max_side and RGB-clean: copy directly (no hardlink to protect upstream dirs)
    shutil.copy2(src, dst)


def rotate_boxes_exact(
    boxes: list[tuple[int, float, float, float, float]], mode: str
) -> list[tuple[int, float, float, float, float]]:
    out: list[tuple[int, float, float, float, float]] = []
    for c, xc, yc, w, h in boxes:
        if mode == "rot90":  # 90 deg CCW
            nxc, nyc, nw, nh = yc, 1.0 - xc, h, w
        elif mode == "rot270":  # 90 deg CW
            nxc, nyc, nw, nh = 1.0 - yc, xc, h, w
        elif mode == "rot180":
            nxc, nyc, nw, nh = 1.0 - xc, 1.0 - yc, w, h
        else:
            raise ValueError(f"Unsupported rotation mode: {mode}")
        nxc = min(max(nxc, 0.001), 0.999)
        nyc = min(max(nyc, 0.001), 0.999)
        nw = min(max(nw, 0.005), 1.0)
        nh = min(max(nh, 0.005), 1.0)
        out.append((c, nxc, nyc, nw, nh))
    return out


def verify_rotation_math() -> None:
    # Point (0.2, 0.3) -> rot90 CCW: (0.3, 0.8), rot270 CW: (0.7, 0.2), rot180: (0.8, 0.7)
    sample = [(0, 0.2, 0.3, 0.1, 0.4)]
    r90 = rotate_boxes_exact(sample, "rot90")[0]
    r270 = rotate_boxes_exact(sample, "rot270")[0]
    r180 = rotate_boxes_exact(sample, "rot180")[0]
    assert abs(r90[1] - 0.3) < 1e-6 and abs(r90[2] - 0.8) < 1e-6 and abs(r90[3] - 0.4) < 1e-6
    assert abs(r270[1] - 0.7) < 1e-6 and abs(r270[2] - 0.2) < 1e-6 and abs(r270[4] - 0.1) < 1e-6
    assert abs(r180[1] - 0.8) < 1e-6 and abs(r180[2] - 0.7) < 1e-6 and abs(r180[3] - 0.1) < 1e-6


def create_rotated_glare_variant(
    src_img: Path,
    boxes: list[tuple[int, float, float, float, float]],
    dst_img: Path,
    dst_lbl: Path,
    mode: str,
    rng: random.Random,
) -> list[tuple[int, float, float, float, float]]:
    with Image.open(src_img) as opened:
        im = ImageOps.exif_transpose(opened).convert("RGB")
        if mode == "rot90":
            im = im.transpose(Image.Transpose.ROTATE_90)
        elif mode == "rot270":
            im = im.transpose(Image.Transpose.ROTATE_270)
        elif mode == "rot180":
            im = im.transpose(Image.Transpose.ROTATE_180)
        # Mild indoor glare / lighting variation (brightness + contrast)
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.84, 1.24))
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.86, 1.18))
        if max(im.size) > MAX_SIDE:
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst_img, format="JPEG", quality=90)
    rot_boxes = rotate_boxes_exact(boxes, mode)
    dst_lbl.write_text(format_yolo_lines(rot_boxes), encoding="utf-8")
    return rot_boxes


def main() -> None:
    verify_rotation_math()
    t0 = time.perf_counter()
    rng = random.Random(1101)

    img_train = V11_DIR / "images" / "train"
    lbl_train = V11_DIR / "labels" / "train"
    manifests_dir = V11_DIR / "manifests"

    if V11_DIR.exists():
        shutil.rmtree(V11_DIR)
    img_train.mkdir(parents=True, exist_ok=True)
    lbl_train.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # 1. Forbidden sets (zero-leakage guarantee)
    h_val = hash_image_dir(V9_DIR / "images" / "val")
    h_test = hash_image_dir(LOCKED_TEST_DIR)
    h_real = hash_image_dir(REAL_AUDIT_DIR)
    h_quar = load_quarantined_hashes()
    forbidden = h_val | h_test | h_real | h_quar
    print(
        f"Forbidden hashes: val={len(h_val)}, locked_test={len(h_test)}, "
        f"hinh_anh_rac={len(h_real)}, quarantined={len(h_quar)}",
        flush=True,
    )

    # Track original V9 hashes too so staging deduplicates cleanly even when V10 resized copies
    v9_train_hashes = hash_image_dir(V9_DIR / "images" / "train")
    seen_hashes: set[str] = set()
    v10_stems: set[str] = set()
    kept_entries: list[dict] = []

    # 2. Import clean V10 images, dropping the 5 visually contaminated trash-bin hard negatives
    v10_img_dir = V10_DIR / "images" / "train"
    v10_lbl_dir = V10_DIR / "labels" / "train"
    dropped_contaminated_hn = 0
    v10_imported = 0

    for img in sorted(v10_img_dir.iterdir()):
        if not img.is_file() or img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        if any(img.name.startswith(pref) for pref in CONTAMINATED_V10_HN_PREFIXES):
            dropped_contaminated_hn += 1
            continue
        h = sha256_file(img)
        if h in forbidden or h in seen_hashes:
            continue
        lbl = v10_lbl_dir / f"{img.stem}.txt"
        boxes = parse_valid_yolo_lines(lbl) if lbl.is_file() else []
        if boxes is None:
            continue
        seen_hashes.add(h)
        v10_stems.add(img.stem)
        dst_img = img_train / img.name
        dst_lbl = lbl_train / f"{img.stem}.txt"
        save_resized_copy(img, dst_img)
        dst_lbl.write_text(format_yolo_lines(boxes), encoding="utf-8")
        kept_entries.append(
            {
                "img": dst_img,
                "lbl": dst_lbl,
                "classes": {b[0] for b in boxes},
                "boxes": boxes,
                "source": "v10_clean_hn" if not boxes else "v10_base",
                "is_synthetic_aug": False,
            }
        )
        v10_imported += 1

    print(
        f"Imported V10 base: {v10_imported} images (dropped {dropped_contaminated_hn} contaminated trash-bin HNs)",
        flush=True,
    )

    # 3. Add verified clean real-waste staging batches (not labels_auxiliary)
    staging_added = 0
    for rel_lbl_dir in CLEAN_STAGING_LABEL_DIRS:
        s_lbl = STAGING_DIR / rel_lbl_dir
        s_img = s_lbl.parent / "images"
        if not (s_lbl.is_dir() and s_img.is_dir()):
            continue
        batch_tag = s_lbl.parent.name[:10]
        for lbl in sorted(s_lbl.glob("*.txt")):
            boxes = parse_valid_yolo_lines(lbl)
            if not boxes:
                continue
            src_img = next(
                (
                    s_img / (lbl.stem + ext)
                    for ext in (".jpg", ".jpeg", ".png", ".webp")
                    if (s_img / (lbl.stem + ext)).is_file()
                ),
                None,
            )
            if src_img is None:
                continue
            orig_h = sha256_file(src_img)
            if orig_h in forbidden or orig_h in v9_train_hashes or orig_h in seen_hashes:
                continue
            if any(orig_h[:8] in st for st in v10_stems):
                continue
            seen_hashes.add(orig_h)
            stem = f"v11_stg_{batch_tag}_{staging_added:04d}_{orig_h[:8]}"
            dst_img = img_train / f"{stem}.jpg"
            dst_lbl = lbl_train / f"{stem}.txt"
            save_resized_copy(src_img, dst_img)
            dst_lbl.write_text(format_yolo_lines(boxes), encoding="utf-8")
            kept_entries.append(
                {
                    "img": dst_img,
                    "lbl": dst_lbl,
                    "classes": {b[0] for b in boxes},
                    "boxes": boxes,
                    "source": f"staging:{s_lbl.parent.name}",
                    "is_synthetic_aug": False,
                }
            )
            staging_added += 1

    print(f"Added verified clean staging real-waste images: +{staging_added}", flush=True)

    # 4. Generate exact 90/270/180-deg + indoor glare offline variants for scarce & indoor-confused classes
    # Priority: biological(1), clothes(3), glass(4), paper(6), shoes(8), battery(0), plus multi-object metal(5)/plastic(7)
    aug_entries: list[dict] = []
    rot_modes = ("rot90", "rot270", "rot180")
    aug_idx = 0
    for entry in list(kept_entries):
        boxes = entry["boxes"]
        if not boxes or len(boxes) > 10:
            continue
        classes = entry["classes"]
        want_aug = False
        if classes.intersection({1, 3}):  # biological, clothes (scarcest)
            want_aug = True
        elif classes.intersection({4, 6, 8}) and rng.random() < 0.55:  # glass, paper, shoes
            want_aug = True
        elif classes.intersection({0, 5}) and rng.random() < 0.30:  # battery, metal
            want_aug = True
        elif 7 in classes and len(boxes) >= 2 and rng.random() < 0.25:  # multi-object plastic scenes
            want_aug = True
        if not want_aug:
            continue
        mode = rot_modes[aug_idx % len(rot_modes)]
        stem = f"v11_rot_{mode}_{aug_idx:04d}_{entry['img'].stem[:24]}"
        dst_img = img_train / f"{stem}.jpg"
        dst_lbl = lbl_train / f"{stem}.txt"
        rot_boxes = create_rotated_glare_variant(entry["img"], boxes, dst_img, dst_lbl, mode, rng)
        aug_entries.append(
            {
                "img": dst_img,
                "lbl": dst_lbl,
                "classes": {b[0] for b in rot_boxes},
                "boxes": rot_boxes,
                "source": f"offline_{mode}_glare",
                "is_synthetic_aug": True,
            }
        )
        aug_idx += 1

    all_entries = kept_entries + aug_entries
    print(f"Created exact 90/270/180 + glare offline variants: +{len(aug_entries)}", flush=True)

    # 5. Final zero-leakage verification across every file written to V11 train
    final_train_hashes = hash_image_dir(img_train)
    leak_val = len(final_train_hashes & h_val)
    leak_test = len(final_train_hashes & h_test)
    leak_real = len(final_train_hashes & h_real)
    leak_quar = len(final_train_hashes & h_quar)
    assert leak_val == 0 and leak_test == 0 and leak_real == 0 and leak_quar == 0, (
        f"LEAKAGE DETECTED: val={leak_val}, test={leak_test}, real={leak_real}, quar={leak_quar}"
    )

    # 6. Build balanced train list (target >= 600 effective boxes/class, ~4,500-4,800 entries/epoch)
    unique_orig_boxes = collections.Counter()
    total_disk_boxes = collections.Counter()
    effective_boxes = collections.Counter()
    neg_count = 0

    for entry in kept_entries:
        if not entry["boxes"]:
            neg_count += 1
        for b in entry["boxes"]:
            unique_orig_boxes[CLASS_NAMES[b[0]]] += 1

    for entry in all_entries:
        for b in entry["boxes"]:
            total_disk_boxes[CLASS_NAMES[b[0]]] += 1

    train_list_paths: list[str] = []
    ssdlite_train_records: list[dict] = []

    for entry in all_entries:
        rel_img = entry["img"].resolve().as_posix()
        rel_lbl = entry["lbl"].resolve().as_posix()
        classes = entry["classes"]
        copies = 1
        # Only mild oversampling on original biological/clothes if still below target
        if not entry["is_synthetic_aug"]:
            if 1 in classes:  # biological
                copies = 2
            elif 3 in classes and rng.random() < 0.65:  # clothes
                copies = 2
            elif classes.intersection({0, 6, 8}) and rng.random() < 0.25:
                copies = 2
        for _ in range(copies):
            train_list_paths.append(rel_img)
            ssdlite_train_records.append(
                {
                    "image": rel_img,
                    "labels": rel_lbl,
                    "source": entry["source"],
                    "object_count": len(entry["boxes"]),
                }
            )
            for b in entry["boxes"]:
                effective_boxes[CLASS_NAMES[b[0]]] += 1

    order = list(range(len(train_list_paths)))
    rng.shuffle(order)
    train_list_paths = [train_list_paths[i] for i in order]
    ssdlite_train_records = [ssdlite_train_records[i] for i in order]

    train_txt = V11_DIR / "train_v11_balanced.txt"
    train_txt.write_text("\n".join(train_list_paths) + "\n", encoding="utf-8")

    # 7. Write dataset.yaml
    yaml_text = "\n".join(
        [
            f"path: {V11_DIR.resolve().as_posix()}",
            f"train: {train_txt.resolve().as_posix()}",
            f"val: {(V9_DIR / 'images' / 'val').resolve().as_posix()}",
            f"test: {LOCKED_TEST_DIR.resolve().as_posix()}",
            "nc: 10",
            "names:",
            *[f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)],
            "",
        ]
    )
    (V11_DIR / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    # 8. Write clean originals list (for MobileNetV3 V11 crop extraction — no synthetic duplicates)
    orig_records = [
        {
            "image": e["img"].resolve().as_posix(),
            "labels": e["lbl"].resolve().as_posix(),
            "source": e["source"],
            "object_count": len(e["boxes"]),
        }
        for e in kept_entries
        if e["boxes"]
    ]
    (manifests_dir / "v11_original_positives.json").write_text(
        json.dumps(orig_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (manifests_dir / "v11_ssdlite_train_records.json").write_text(
        json.dumps(ssdlite_train_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "created_elapsed_sec": round(time.perf_counter() - t0, 1),
        "original_unique_images": len(kept_entries),
        "v10_clean_imported": v10_imported,
        "dropped_contaminated_trash_bin_hn": dropped_contaminated_hn,
        "clean_staging_added": staging_added,
        "offline_rot_glare_variants": len(aug_entries),
        "total_images_on_disk": len(all_entries),
        "effective_epoch_images": len(train_list_paths),
        "hard_negative_images_in_train": neg_count,
        "hard_negative_ratio_original": round(neg_count / max(1, len(kept_entries)), 4),
        "leakage_checks": {
            "val_259": leak_val,
            "locked_test_363": leak_test,
            "hinh_anh_rac_151": leak_real,
            "quarantined_107": leak_quar,
        },
        "original_unique_per_class_boxes": dict(sorted(unique_orig_boxes.items())),
        "disk_per_class_boxes_with_rot": dict(sorted(total_disk_boxes.items())),
        "effective_epoch_per_class_boxes": dict(sorted(effective_boxes.items())),
    }
    (manifests_dir / "v11_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== V11 DATASET SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
