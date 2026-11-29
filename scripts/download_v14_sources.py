"""Download raw open-source 10-class waste datasets & pretrained YOLO11s weights into data/_raw_sources."""

from __future__ import annotations

import concurrent.futures
import io
import json
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
RAW_DIR = REPO / "data" / "_raw_sources"
USER_AGENT = "CNTT-KLCN155-WasteDetection/1.0 (academic thesis project)"

# TACO category IDs that are pure noise (3px cigarette butts / unlabeled) if alone in an image
TACO_NOISE_ONLY_CATS = {58, 59}  # Unlabeled litter, Cigarette
# High-value TACO categories (scarce & structured multi-object classes)
TACO_PRIORITY_CATS = {
    0, 1, 2, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 23, 25, 26, 30, 31, 32, 33, 34, 35, 38, 52, 53,
}

HARD_NEGATIVE_QUERIES = [
    ("indoor_floor", ["empty tiled floor room", "clean wooden floor room", "empty hallway floor"], 25),
    ("sidewalk_street", ["empty brick sidewalk pavement", "clean urban asphalt street"], 25),
    ("park_ground", ["park lawn grass fallen leaves", "soil dirt ground texture"], 25),
    ("table_surface", ["empty wooden table top", "empty kitchen countertop"], 25),
    ("clean_bin_wall", ["brick wall street clean", "empty concrete courtyard"], 25),
]
ALLOWED_LICENSES = ("cc0", "cc-by", "cc by", "public domain", "pd-")


def download_keremberke() -> None:
    dst = RAW_DIR / "keremberke"
    if (dst / "train" / "_annotations.coco.json").is_file() and (dst / "valid" / "_annotations.coco.json").is_file():
        print("[keremberke] Already extracted.", flush=True)
        return
    dst.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        sub = dst / split
        sub.mkdir(parents=True, exist_ok=True)
        print(f"[keremberke] Extracting data/{split}.zip -> {sub} ...", flush=True)
        zp = hf_hub_download(
            "keremberke/garbage-object-detection",
            f"data/{split}.zip",
            repo_type="dataset",
        )
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(sub)
    print("[keremberke] Extraction complete.", flush=True)


def download_omasteam_parquets() -> None:
    dst = RAW_DIR / "omasteam_parquet"
    dst.mkdir(parents=True, exist_ok=True)
    for idx in ("0000", "0001"):
        target = dst / f"train_{idx}.parquet"
        if target.is_file() and target.stat().st_size > 10_000_000:
            print(f"[omasteam] {target.name} already present.", flush=True)
            continue
        print(f"[omasteam] Downloading default/train/{idx}.parquet ...", flush=True)
        cached = hf_hub_download(
            "omasteam/waste-garbage-management-dataset",
            f"default/train/{idx}.parquet",
            repo_type="dataset",
            revision="refs/convert/parquet",
        )
        if not target.exists():
            target.symlink_to(Path(cached).resolve())
    print("[omasteam] Parquets ready.", flush=True)


def download_taco_subset(max_images: int = 750) -> None:
    dst = RAW_DIR / "taco"
    img_dir = dst / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dst = dst / "annotations.json"
    if not ann_dst.is_file():
        cached_ann = hf_hub_download(
            "RandyHuynh5815/TACO-Waste-Recognition",
            "annotations.json",
            repo_type="dataset",
        )
        ann_dst.write_bytes(Path(cached_ann).read_bytes())

    data = json.loads(ann_dst.read_text(encoding="utf-8"))
    by_img: dict[int, list[dict]] = {}
    for a in data["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    scored_imgs = []
    for im in data["images"]:
        anns = by_img.get(im["id"], [])
        if not anns:
            continue
        cids = {a["category_id"] for a in anns}
        if cids.issubset(TACO_NOISE_ONLY_CATS):
            continue
        has_priority = len(cids & TACO_PRIORITY_CATS)
        n_valid = sum(1 for a in anns if a["category_id"] not in TACO_NOISE_ONLY_CATS)
        if n_valid == 0:
            continue
        # Prioritize rare/diverse categories and multi-object scenes (2..15 objects)
        multi_score = min(n_valid, 10) if n_valid >= 2 else 0
        scored_imgs.append((-has_priority, -multi_score, im["id"], im))

    scored_imgs.sort()
    selected = [item[3] for item in scored_imgs[:max_images]]
    print(f"[taco] Selected {len(selected)} rich TACO scenes out of {len(data['images'])}.", flush=True)

    def fetch_taco_img(im_meta: dict) -> bool:
        rel = im_meta["file_name"]
        out_path = img_dir / rel.replace("/", "_")
        if out_path.is_file() and out_path.stat().st_size > 1000:
            return True
        try:
            cached = hf_hub_download(
                "RandyHuynh5815/TACO-Waste-Recognition",
                rel,
                repo_type="dataset",
            )
            with Image.open(cached) as opened:
                from PIL import ImageOps
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
                if max(rgb.size) > 960:
                    rgb.thumbnail((960, 960), Image.Resampling.LANCZOS)
                rgb.save(out_path, format="JPEG", quality=90)
            return True
        except Exception:
            return False

    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(fetch_taco_img, im) for im in selected]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            if fut.result():
                ok += 1
            if idx % 150 == 0 or idx == len(selected):
                print(f"[taco] Downloaded & resized {ok}/{idx} (target {len(selected)})", flush=True)


def download_hard_negatives() -> None:
    import requests

    dst = RAW_DIR / "hard_negatives"
    dst.mkdir(parents=True, exist_ok=True)
    existing = list(dst.glob("*.jpg"))
    if len(existing) >= 80:
        print(f"[hard_negatives] Already have {len(existing)} background images.", flush=True)
        return

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    candidates = []
    for tag, queries, quota in HARD_NEGATIVE_QUERIES:
        tag_items = []
        for q in queries:
            try:
                resp = session.get(
                    "https://commons.wikimedia.org/w/api.php",
                    params={
                        "action": "query",
                        "generator": "search",
                        "gsrsearch": f"{q} filetype:bitmap",
                        "gsrnamespace": "6",
                        "gsrlimit": "25",
                        "prop": "imageinfo",
                        "iiprop": "url|size|mime|extmetadata",
                        "iiurlwidth": "960",
                        "format": "json",
                    },
                    timeout=15,
                )
                payload = resp.json()
            except Exception:
                continue
            for page in payload.get("query", {}).get("pages", {}).values():
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]
                if str(info.get("mime", "")).lower() not in ("image/jpeg", "image/png", "image/webp"):
                    continue
                if min(int(info.get("width", 0) or 0), int(info.get("height", 0) or 0)) < 320:
                    continue
                title_low = str(page.get("title", "")).lower()
                if any(b in title_low for b in ("garbage", "trash", "litter", "waste", "dump", "rubbish", "bottle", "plastic", "shoe")):
                    continue
                lic = str((info.get("extmetadata") or {}).get("LicenseShortName", {}).get("value", "")).lower()
                if not any(tok in lic for tok in ALLOWED_LICENSES):
                    continue
                url = info.get("thumburl") or info.get("url")
                if url:
                    tag_items.append((tag, url))
        candidates.extend(tag_items[:quota])

    def fetch_bg(idx_item: tuple[int, tuple[str, str]]) -> bool:
        i, (tag, url) = idx_item
        out = dst / f"hn_{tag}_{i:03d}.jpg"
        if out.is_file():
            return True
        try:
            r = session.get(url, timeout=15)
            r.raise_for_status()
            with Image.open(io.BytesIO(r.content)) as im:
                rgb = im.convert("RGB")
                if min(rgb.size) < 240:
                    return False
                if max(rgb.size) > 960:
                    rgb.thumbnail((960, 960), Image.Resampling.LANCZOS)
                rgb.save(out, format="JPEG", quality=88)
            return True
        except Exception:
            return False

    saved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for ok in pool.map(fetch_bg, enumerate(candidates)):
            saved += int(ok)
    print(f"[hard_negatives] Saved {len(list(dst.glob('*.jpg')))} clean background scenes.", flush=True)


def download_yolo11s_coco() -> None:
    dst = RAW_DIR / "yolo11s.pt"
    if dst.is_file() and dst.stat().st_size > 15_000_000:
        print("[yolo11s.pt] Pretrained COCO weights already present.", flush=True)
        return
    print("[yolo11s.pt] Downloading official Ultralytics YOLO11s pretrained weights...", flush=True)
    from ultralytics import YOLO

    m = YOLO(str(dst))
    _ = m.names
    print(f"[yolo11s.pt] Ready at {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_yolo11s_coco()
    download_keremberke()
    download_omasteam_parquets()
    download_taco_subset(max_images=750)
    download_hard_negatives()
    print("=== ALL RAW V14 SOURCES READY ===", flush=True)


if __name__ == "__main__":
    main()
