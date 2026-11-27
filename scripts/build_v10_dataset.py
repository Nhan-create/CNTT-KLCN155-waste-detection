"""Build leak-proof V10 detection dataset with expanded real-waste & targeted Hard Negatives."""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import io
import json
import os
import random
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
V9_DIR = REPO / "data" / "detection_v9_quality_improved"
LOCKED_TEST_DIR = REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test"
STAGING_DIR = REPO / "data" / "acquisition_staging"
QA_MANIFEST = REPO / "reports" / "autonomous_model_improvement" / "manifests" / "dataset_ai_qa_v4g.json"
REAL_AUDIT_DIR = Path(r"D:\Hinh_Anh_Rac")
V10_DIR = REPO / "data" / "detection_v10_balanced"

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

USER_AGENT = "CNTT-KLCN155-WasteDetection-V10Research/1.0 (academic thesis project)"

# Targeted distractors addressing real-world false positives observed in visual audit
HARD_NEGATIVE_QUERIES = [
    ("dog_outdoors", ["stray dog street", "dog sitting sidewalk", "dog lying grass park"], 28),
    ("pedestrian_street", ["pedestrians walking sidewalk", "person walking street back"], 28),
    ("utility_cabinet", ["street utility box cabinet", "electrical cabinet sidewalk green"], 26),
    ("public_trash_bin", ["empty public litter bin street", "public recycling bin park"], 26),
    ("clean_beach_sand", ["empty sandy beach shoreline", "pebble beach sand close up"], 26),
    ("forest_grass_ground", ["pine needles forest floor", "park lawn grass fallen leaves"], 26),
    ("clean_sidewalk", ["empty brick sidewalk pavement", "empty urban asphalt road"], 24),
]

ALLOWED_LICENSE_TOKENS = ("cc0", "cc-by", "cc by", "public domain", "pd-")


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


def load_quarantined_hashes() -> set[str]:
    out: set[str] = set()
    if not QA_MANIFEST.is_file():
        return out
    try:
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
    except Exception as exc:
        print(f"Warning: could not parse QA quarantine manifest: {exc}", flush=True)
    return out


def hash_image_dir(directory: Path) -> set[str]:
    hashes: set[str] = set()
    if not directory.is_dir():
        return hashes
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            hashes.add(sha256_file(p))
    return hashes


def parse_valid_yolo_lines(label_path: Path) -> list[str] | None:
    raw = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    clean: list[str] = []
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
        clean.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return clean


def fetch_wikimedia_candidates(query: str, limit: int = 35) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrnamespace": "6",
            "gsrlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": "1024",
            "format": "json",
        }
    )
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"  Wikimedia query failed ({query}): {exc}", flush=True)
        return []

    pages = data.get("query", {}).get("pages", {})
    out: list[dict] = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = str(info.get("mime", "")).lower()
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        w = int(info.get("width", 0) or 0)
        h = int(info.get("height", 0) or 0)
        if min(w, h) < 300:
            continue
        ext = info.get("extmetadata") or {}
        lic = str(ext.get("LicenseShortName", {}).get("value", "")).strip()
        lic_low = lic.lower()
        if not any(tok in lic_low for tok in ALLOWED_LICENSE_TOKENS):
            continue
        # Skip images whose title explicitly mentions trash/litter/garbage/waste
        title = str(page.get("title", ""))
        title_low = title.lower()
        if any(bad in title_low for bad in ("garbage", "littered", "dump", "landfill", "waste", "rubbish", "trash pile")):
            continue
        dl_url = info.get("thumburl") or info.get("url")
        if not dl_url:
            continue
        out.append({"title": title, "url": dl_url, "license": lic})
    return out


def download_one(item: dict) -> tuple[dict, bytes | None]:
    req = urllib.request.Request(item["url"], headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            rgb = im.convert("RGB")
            if min(rgb.size) < 220:
                return item, None
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=90)
            return item, buf.getvalue()
    except Exception:
        return item, None


def main() -> None:
    t0 = time.perf_counter()
    img_train = V10_DIR / "images" / "train"
    lbl_train = V10_DIR / "labels" / "train"
    manifests_dir = V10_DIR / "manifests"

    if V10_DIR.exists():
        shutil.rmtree(V10_DIR)
    img_train.mkdir(parents=True, exist_ok=True)
    lbl_train.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # 1. Forbidden hashes (zero leakage guarantee)
    h_val = hash_image_dir(V9_DIR / "images" / "val")
    h_test = hash_image_dir(LOCKED_TEST_DIR)
    h_real = hash_image_dir(REAL_AUDIT_DIR)
    h_quar = load_quarantined_hashes()
    forbidden = h_val | h_test | h_real | h_quar
    print(
        f"Forbidden sets: val={len(h_val)}, locked_test={len(h_test)}, "
        f"hinh_anh_rac={len(h_real)}, quarantined={len(h_quar)}",
        flush=True,
    )

    seen_train_hashes: set[str] = set()
    kept_entries: list[dict] = []  # {"img": Path, "classes": set[int], "source": str}

    # 2. Copy/hardlink all V9 clean train images (2,885 images)
    v9_img_dir = V9_DIR / "images" / "train"
    v9_lbl_dir = V9_DIR / "labels" / "train"
    v9_count = 0
    for img in sorted(v9_img_dir.iterdir()):
        if not img.is_file() or img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        h = sha256_file(img)
        if h in h_val or h in h_test or h in seen_train_hashes:
            continue
        lbl = v9_lbl_dir / f"{img.stem}.txt"
        lines = parse_valid_yolo_lines(lbl) if lbl.is_file() else []
        if lines is None:
            continue
        seen_train_hashes.add(h)
        dst_img = img_train / img.name
        dst_lbl = lbl_train / f"{img.stem}.txt"
        link_or_copy(img, dst_img)
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        cls_set = {int(ln.split()[0]) for ln in lines}
        kept_entries.append({"img": dst_img, "classes": cls_set, "source": "v9_base", "n_boxes": len(lines)})
        v9_count += 1
    print(f"Loaded V9 base train: {v9_count} images", flush=True)

    # 3. Add untapped clean real-waste images from roboflow_battery/reannotated_v2_full140
    rb_img_dir = STAGING_DIR / "roboflow_battery" / "reannotated_v2_full140" / "images"
    rb_lbl_dir = STAGING_DIR / "roboflow_battery" / "reannotated_v2_full140" / "labels"
    rb_added = 0
    if rb_img_dir.is_dir() and rb_lbl_dir.is_dir():
        for lbl in sorted(rb_lbl_dir.glob("*.txt")):
            lines = parse_valid_yolo_lines(lbl)
            if not lines:
                continue
            src_img = None
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                cand = rb_img_dir / (lbl.stem + ext)
                if cand.is_file():
                    src_img = cand
                    break
            if src_img is None:
                continue
            h = sha256_file(src_img)
            if h in forbidden or h in seen_train_hashes:
                continue
            seen_train_hashes.add(h)
            stem = f"v10_rbbat_{rb_added:04d}_{h[:8]}"
            dst_img = img_train / f"{stem}{src_img.suffix.lower()}"
            dst_lbl = lbl_train / f"{stem}.txt"
            link_or_copy(src_img, dst_img)
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            cls_set = {int(ln.split()[0]) for ln in lines}
            kept_entries.append({"img": dst_img, "classes": cls_set, "source": "roboflow_battery_v2", "n_boxes": len(lines)})
            rb_added += 1
    print(f"Added clean roboflow_battery_v2: {rb_added} images", flush=True)

    # 4. Add untapped clean labels_real_waste_pass across acquisition_staging
    aq_added = 0
    for sub in sorted(STAGING_DIR.iterdir()):
        if not sub.is_dir():
            continue
        s_img = sub / "images"
        s_lbl = sub / "labels_real_waste_pass"
        if not (s_img.is_dir() and s_lbl.is_dir()):
            continue
        for lbl in sorted(s_lbl.glob("*.txt")):
            lines = parse_valid_yolo_lines(lbl)
            if not lines:
                continue
            src_img = None
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                cand = s_img / (lbl.stem + ext)
                if cand.is_file():
                    src_img = cand
                    break
            if src_img is None:
                continue
            h = sha256_file(src_img)
            if h in forbidden or h in seen_train_hashes:
                continue
            seen_train_hashes.add(h)
            stem = f"v10_aq_{sub.name[:10]}_{aq_added:04d}_{h[:8]}"
            dst_img = img_train / f"{stem}{src_img.suffix.lower()}"
            dst_lbl = lbl_train / f"{stem}.txt"
            link_or_copy(src_img, dst_img)
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            cls_set = {int(ln.split()[0]) for ln in lines}
            kept_entries.append({"img": dst_img, "classes": cls_set, "source": f"aq:{sub.name}", "n_boxes": len(lines)})
            aq_added += 1
    print(f"Added untapped labels_real_waste_pass: {aq_added} images", flush=True)

    # 5. Download targeted CC-licensed Hard Negatives from Wikimedia Commons
    hn_provenance: list[dict] = []
    seen_urls: set[str] = set()
    hn_total = 0
    for cat, queries, target_n in HARD_NEGATIVE_QUERIES:
        candidates: list[dict] = []
        for q in queries:
            for item in fetch_wikimedia_candidates(q, limit=25):
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    candidates.append(item)
        cat_added = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for item, raw_bytes in pool.map(download_one, candidates[: target_n * 2]):
                if cat_added >= target_n:
                    break
                if not raw_bytes:
                    continue
                h = hashlib.sha256(raw_bytes).hexdigest()
                if h in forbidden or h in seen_train_hashes:
                    continue
                seen_train_hashes.add(h)
                stem = f"v10_hn_{cat}_{cat_added:03d}_{h[:8]}"
                dst_img = img_train / f"{stem}.jpg"
                dst_lbl = lbl_train / f"{stem}.txt"
                dst_img.write_bytes(raw_bytes)
                dst_lbl.write_text("", encoding="utf-8")
                kept_entries.append({"img": dst_img, "classes": set(), "source": f"wm_hn:{cat}", "n_boxes": 0})
                hn_provenance.append(
                    {"file": dst_img.name, "category": cat, "title": item["title"], "license": item["license"], "url": item["url"], "sha256": h}
                )
                cat_added += 1
                hn_total += 1
        print(f"  Hard negatives [{cat}]: +{cat_added} images", flush=True)
    print(f"Total new Wikimedia Hard Negatives added: {hn_total}", flush=True)

    # 6. Compute unique box stats & build class-balanced train_v10_balanced.txt
    unique_box_counts = collections.Counter()
    unique_img_counts = collections.Counter()
    neg_count = 0
    for entry in kept_entries:
        lbl = lbl_train / f"{entry['img'].stem}.txt"
        lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            neg_count += 1
            continue
        for c in entry["classes"]:
            unique_img_counts[CLASS_NAMES[c]] += 1
        for ln in lines:
            unique_box_counts[CLASS_NAMES[int(ln.split()[0])]] += 1

    # Mild, real-only oversampling for the scarcest classes so no class is starved
    # biological(1), clothes(3), paper(6), shoes(8) -> 2x; glass(4), battery(0) -> 1.5x (deterministic)
    rng = random.Random(42)
    train_list_paths: list[str] = []
    effective_box_counts = collections.Counter()
    for entry in kept_entries:
        rel = entry["img"].resolve().as_posix()
        lbl = lbl_train / f"{entry['img'].stem}.txt"
        lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        classes = entry["classes"]
        copies = 1
        if classes.intersection({1, 3}):  # biological, clothes (rarest)
            copies = 2
        elif classes.intersection({6, 8}) and rng.random() < 0.7:  # paper, shoes
            copies = 2
        elif classes.intersection({0, 4}) and rng.random() < 0.5:  # battery, glass
            copies = 2
        for _ in range(copies):
            train_list_paths.append(rel)
            for ln in lines:
                effective_box_counts[CLASS_NAMES[int(ln.split()[0])]] += 1

    rng.shuffle(train_list_paths)
    train_txt = V10_DIR / "train_v10_balanced.txt"
    train_txt.write_text("\n".join(train_list_paths) + "\n", encoding="utf-8")

    # 7. Write dataset.yaml pointing val -> V9 val (untouched), test -> Locked Test (untouched)
    yaml_text = "\n".join(
        [
            f"path: {V10_DIR.resolve().as_posix()}",
            f"train: {train_txt.resolve().as_posix()}",
            f"val: {(V9_DIR / 'images' / 'val').resolve().as_posix()}",
            f"test: {LOCKED_TEST_DIR.resolve().as_posix()}",
            "nc: 10",
            "names:",
            *[f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)],
            "",
        ]
    )
    (V10_DIR / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    summary = {
        "created_elapsed_sec": round(time.perf_counter() - t0, 1),
        "unique_train_images": len(kept_entries),
        "effective_epoch_images": len(train_list_paths),
        "v9_base_images": v9_count,
        "roboflow_battery_v2_added": rb_added,
        "acquisition_staging_added": aq_added,
        "new_wikimedia_hard_negatives": hn_total,
        "total_hard_negative_images_in_train": neg_count,
        "hard_negative_ratio_unique": round(neg_count / max(1, len(kept_entries)), 4),
        "zero_leakage_against_val_and_locked_test": True,
        "unique_per_class_images": dict(sorted(unique_img_counts.items())),
        "unique_per_class_boxes": dict(sorted(unique_box_counts.items())),
        "effective_epoch_per_class_boxes": dict(sorted(effective_box_counts.items())),
    }
    (manifests_dir / "v10_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (manifests_dir / "hard_negatives_provenance.json").write_text(
        json.dumps(hn_provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== V10 DATASET SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
