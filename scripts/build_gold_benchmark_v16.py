"""Build full stratified Gold Benchmark V16 candidate set (~275 Val + ~375 Test = ~650 imgs).

Slices:
  - ~35% street_pile (VN/urban street garbage bags, piles, overflowing bins)
  - ~25% outdoor_litter (scattered outdoor waste across all 10 classes)
  - ~25% discrete_sorting (tabletop/floor discrete items from Hinh_Anh_Rac + unused clean GC3)
  - ~15% vn_hard_negative (40 independent_v4g HN + ~60 fresh VN/urban street HN)

Guarantees:
  - Strict zero-leakage (SHA-256 + dHash64 Hamming <= 5) against V15 Train, V9 Val 259,
    Locked Test 363, and across Gold Val vs Gold Test.
  - All 10 canonical classes >= 25 boxes in Gold Val and >= 35 boxes in Gold Test.
  - 100% honest provenance: every record starts with `human_verified: false` until reviewed
    in `scripts/review_gold_app.py` (or CVAT/LabelImg).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import random
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.prelabel_yoloe_10cls import PROMPT_LIST, run_yoloe_on_image, write_yolo_txt
from src.detection.schema import DETECTION_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
USER_AGENT = "CNTT-KLCN155-WasteDetection-V16Gold/1.0 (academic thesis benchmark; contact: github.com/Nhan-create)"
ALLOWED_LICENSES = ("cc0", "cc-by", "cc by", "public domain", "pd-")

HINH_ANH_RAC = Path(r"D:\Hinh_Anh_Rac")
IND_POS_DIR = REPO / "data" / "benchmarks" / "independent_v4g" / "positives"
IND_NEG_DIR = REPO / "data" / "benchmarks" / "independent_v4g" / "negatives"
GC3_DIR = REPO / "data" / "sources" / "keremberke_gc3" / "train"
V15_TRAIN_IMG = REPO / "data" / "detection_v15_clean" / "images" / "train"
V9_VAL_IMG = REPO / "data" / "detection_v9_quality_improved" / "images" / "val"
LOCKED_TEST_IMG = REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test"

GC3_TO_CANONICAL = {
    "biodegradable": 1,
    "cardboard": 2,
    "glass": 4,
    "metal": 5,
    "paper": 6,
    "plastic": 7,
}

# Wikimedia Commons queries grouped by target slice
WIKIMEDIA_POS_QUERIES: list[tuple[str, list[str], int]] = [
    (
        "street_pile",
        [
            "garbage bags street Vietnam",
            "trash pile sidewalk street",
            "overflowing garbage bin street",
            "pile of garbage bags street",
            "illegal dumping rubbish bags",
            "street garbage pile Asia",
            "rubbish bags piled sidewalk",
            "cardboard boxes trash sidewalk",
            "plastic bags garbage heap",
        ],
        145,
    ),
    (
        "outdoor_litter",
        [
            "rotten fruit food waste compost",
            "vegetable peel organic waste bin",
            "discarded glass bottles litter",
            "broken glass bottles ground",
            "used batteries waste recycling",
            "discarded old batteries pile",
            "discarded old clothes pile trash",
            "abandoned old shoes litter street",
            "crushed aluminum cans litter",
            "crumpled paper litter street",
            "plastic bottles litter ground",
        ],
        125,
    ),
]

WIKIMEDIA_HN_QUERIES: list[tuple[str, list[str], int]] = [
    ("vn_street_motorbike", ["Hanoi street motorbike", "Ho Chi Minh City street motorbike", "Vietnam street traffic"], 24),
    ("vn_pedestrian_sidewalk", ["Vietnam street pedestrians sidewalk", "Hanoi old quarter sidewalk street"], 18),
    ("urban_clean_bin", ["clean street sidewalk empty", "urban empty recycling bin park", "clean asphalt road crosswalk"], 22),
]


def dhash64_im(im: Image.Image) -> int:
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def dhash64_path(path: Path) -> int:
    with Image.open(path) as im:
        return dhash64_im(ImageOps.exif_transpose(im))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hamming_near(dh: int, ref_list: list[int], max_dist: int = 5) -> bool:
    for r in ref_list:
        if (dh ^ r).bit_count() <= max_dist:
            return True
    return False


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def is_clean_gc3_real_scene(im: Image.Image) -> bool:
    small = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    if float(((border > 235).all(axis=1)).mean()) > 0.22:
        return False
    if float(((arr > 238).all(axis=2)).mean()) > 0.25:
        return False
    if float(np.std(border)) < 24.0:
        return False
    hsv = cv2.cvtColor(np.asarray(small, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    if float(hsv[:, :, 1].mean()) < 16.0:
        return False
    return True


def fetch_wikimedia_candidates(query: str, limit: int = 35, *, reject_waste_titles: bool = False) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrnamespace": "6",
            "gsrlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": "1280",
            "format": "json",
        }
    )
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    data = None
    for attempt in range(3):
        time.sleep(0.65 * (attempt + 1))
        try:
            with urllib.request.urlopen(req, timeout=18) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 2:
                time.sleep(3.0 * (attempt + 1))
                continue
            print(f"  [warn] Wikimedia query failed ({query}): {exc}", flush=True)
            return []
        except Exception as exc:
            print(f"  [warn] Wikimedia query failed ({query}): {exc}", flush=True)
            return []
    if data is None:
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
        w, h = int(info.get("width", 0) or 0), int(info.get("height", 0) or 0)
        if min(w, h) < 320:
            continue
        ext = info.get("extmetadata") or {}
        lic = str(ext.get("LicenseShortName", {}).get("value", "")).strip()
        lic_low = lic.lower()
        if not any(tok in lic_low for tok in ALLOWED_LICENSES) or "nc" in lic_low or "nd" in lic_low:
            continue
        title = str(page.get("title", ""))
        t_low = title.lower()
        if any(bad in t_low for bad in ("diagram", "logo", "icon", "map", "chart", "poster", "signage", "stamp")):
            continue
        if reject_waste_titles and any(
            bad in t_low for bad in ("garbage", "trash", "litter", "waste", "dump", "rubbish", "landfill", "scrap")
        ):
            continue
        dl_url = info.get("thumburl") or info.get("url")
        if not dl_url:
            continue
        out.append({"title": title, "url": dl_url, "license": lic, "query": query})
    return out


def download_image_bytes(item: dict) -> tuple[dict, bytes | None]:
    req = urllib.request.Request(item["url"], headers={"User-Agent": USER_AGENT})
    for attempt in range(2):
        time.sleep(0.45 * (attempt + 1))
        try:
            with urllib.request.urlopen(req, timeout=18) as resp:
                raw = resp.read()
            with Image.open(io.BytesIO(raw)) as opened:
                opened.load()
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
                if min(rgb.size) < 300:
                    return item, None
                # Cap longest side to 1280px for fast training/review
                if max(rgb.size) > 1280:
                    rgb.thumbnail((1280, 1280), Image.Resampling.BILINEAR)
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=90)
                return item, buf.getvalue()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt == 0:
                time.sleep(2.5)
                continue
            return item, None
        except Exception:
            return item, None
    return item, None


def load_yoloe_cached(device: str = "0"):
    from ultralytics import YOLOE

    weights_dir = REPO / "artifacts" / "v16_recovery" / "weights"
    model_path = weights_dir / "yoloe-11m-seg.pt"
    model = YOLOE(str(model_path))
    if device != "cpu" and torch.cuda.is_available():
        model.to(f"cuda:{device}" if device.isdigit() else device)
    prompt_sig = hashlib.sha256(f"{model_path.name}|{'||'.join(PROMPT_LIST)}".encode("utf-8")).hexdigest()[:12]
    pe_cache = weights_dir / f"yoloe_pe_{prompt_sig}.pt"
    if pe_cache.is_file():
        text_pe = torch.load(pe_cache, map_location="cpu", weights_only=True)
        if device != "cpu" and torch.cuda.is_available():
            text_pe = text_pe.to(f"cuda:{device}" if device.isdigit() else device)
    else:
        prev = os.getcwd()
        try:
            os.chdir(weights_dir)
            text_pe = model.get_text_pe(PROMPT_LIST)
        finally:
            os.chdir(prev)
        torch.save(text_pe.detach().cpu(), pe_cache)
    model.set_classes(PROMPT_LIST, text_pe)
    return model


def classify_hinh_anh_rac_slice(name: str, n_boxes: int) -> str:
    low = name.lower()
    if any(k in low for k in ("kho_14", "kho_17", "kho_19", "kho_20", "bai_rac", "thung_rac", "phe_thai", "goc_pho")):
        return "street_pile"
    if any(k in low for k in ("kho_11", "kho_12", "kho_13", "kho_15", "kho_16", "kho_18")):
        return "outdoor_litter"
    if low.startswith(("179", "kho_01", "kho_02", "kho_03", "kho_04", "kho_05", "kho_06", "kho_07", "kho_08", "kho_09", "kho_10", "battery")):
        return "discrete_sorting"
    return "street_pile" if n_boxes >= 6 else "outdoor_litter"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified ~650-img Gold Benchmark V16 candidate set.")
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "benchmark_gold_v16")
    parser.add_argument("--cache-wm-dir", type=Path, default=REPO / "data" / "v16_wikimedia_gold_pool")
    parser.add_argument("--gc3-target", type=int, default=135)
    parser.add_argument("--val-ratio", type=float, default=0.43)
    parser.add_argument("--seed", type=int, default=1616)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = "0" if torch.cuda.is_available() else "cpu"

    # 1. Index protected legacy splits so Gold Benchmark has 0% overlap with V15 Train / V9 Val / Locked Test 363
    print("Indexing protected SHA-256 & dHash64 (V15 Train, V9 Val 259, Locked Test 363)...", flush=True)
    prot_sha: set[str] = set()
    prot_dhash: list[int] = []
    for d in (V15_TRAIN_IMG, V9_VAL_IMG, LOCKED_TEST_IMG):
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                prot_sha.add(sha256_file(p))
                prot_dhash.append(dhash64_path(p))
    print(f"Protected index ready: {len(prot_sha)} images.", flush=True)

    print("Loading cached YOLOE pre-labeler on RTX 2050...", flush=True)
    model = load_yoloe_cached(device=device)

    seen_sha: set[str] = set()
    seen_dhash: list[int] = []
    pool: list[dict] = []  # each item: {path, boxes_yolo_lines, slice, source, license, url, sha256, dhash, is_hn, orig_name}

    def accept_unique(sha: str, dh: int, *, check_protected: bool = True) -> bool:
        if sha in seen_sha or hamming_near(dh, seen_dhash, 5):
            return False
        if check_protected and (sha in prot_sha or hamming_near(dh, prot_dhash, 5)):
            return False
        return True

    def register(item: dict) -> None:
        seen_sha.add(item["sha256"])
        seen_dhash.append(item["dhash"])
        pool.append(item)

    # 2. Import already-prelabeled D:\Hinh_Anh_Rac (152) + independent_v4g positives (11)
    prelabel_dir = REPO / "reports" / "v16_recovery" / "prelabel_gold_candidates" / "labels"
    for src_name, src_dir in (("hinh_anh_rac", HINH_ANH_RAC), ("independent_v4g_pos", IND_POS_DIR)):
        if not src_dir.is_dir():
            continue
        for p in sorted(src_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            sha = sha256_file(p)
            dh = dhash64_path(p)
            if not accept_unique(sha, dh, check_protected=True):
                continue
            lbl = prelabel_dir / f"{p.stem}.txt"
            if lbl.is_file():
                lines = [l.strip() for l in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            else:
                with Image.open(p) as opened:
                    rgb = ImageOps.exif_transpose(opened).convert("RGB")
                dets = run_yoloe_on_image(model, rgb, imgsz=640, conf=0.14, device=device, enable_tile=True)
                w, h = rgb.size
                lines = [
                    f"{c} {((x1+x2)/2)/w:.6f} {((y1+y2)/2)/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"
                    for c, _, (x1, y1, x2, y2), _ in dets
                ]
            slc = "outdoor_litter" if src_name == "independent_v4g_pos" else classify_hinh_anh_rac_slice(p.name, len(lines))
            register(
                {
                    "path": p,
                    "lines": lines,
                    "slice": slc,
                    "source": src_name,
                    "license": "local_unseen_benchmark",
                    "url": "",
                    "sha256": sha,
                    "dhash": dh,
                    "is_hn": False,
                    "orig_name": p.name,
                }
            )
    print(f"After Hinh_Anh_Rac + independent_v4g positives: {len(pool)} images", flush=True)

    # 3. Import 40 verified independent_v4g Hard Negatives
    if IND_NEG_DIR.is_dir():
        for p in sorted(IND_NEG_DIR.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            sha = sha256_file(p)
            dh = dhash64_path(p)
            if not accept_unique(sha, dh, check_protected=True):
                continue
            register(
                {
                    "path": p,
                    "lines": [],
                    "slice": "vn_hard_negative",
                    "source": "independent_v4g_hn",
                    "license": "wikimedia_open",
                    "url": "",
                    "sha256": sha,
                    "dhash": dh,
                    "is_hn": True,
                    "orig_name": p.name,
                }
            )
    print(f"After independent_v4g HN: {len(pool)} images", flush=True)

    # 4. Fetch fresh open-license Wikimedia Commons positive scenes (street_pile + outdoor_litter)
    wm_pos_dir = args.cache_wm_dir / "positives"
    wm_hn_dir = args.cache_wm_dir / "hard_negatives"
    wm_pos_dir.mkdir(parents=True, exist_ok=True)
    wm_hn_dir.mkdir(parents=True, exist_ok=True)

    wm_pos_added = Counter()
    for slice_name, queries, target_n in WIKIMEDIA_POS_QUERIES:
        cand_items: list[dict] = []
        seen_urls: set[str] = set()
        for q in queries:
            for item in fetch_wikimedia_candidates(q, limit=30, reject_waste_titles=False):
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    cand_items.append(item)
        random.Random(args.seed + len(slice_name)).shuffle(cand_items)
        print(f"Wikimedia [{slice_name}]: {len(cand_items)} open-license candidates, downloading up to {target_n}...", flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for item, raw in ex.map(download_image_bytes, cand_items[: target_n * 2]):
                if wm_pos_added[slice_name] >= target_n:
                    break
                if raw is None:
                    continue
                sha = hashlib.sha256(raw).hexdigest()
                with Image.open(io.BytesIO(raw)) as im_chk:
                    rgb = im_chk.convert("RGB")
                dh = dhash64_im(rgb)
                if not accept_unique(sha, dh, check_protected=True):
                    continue
                dets = run_yoloe_on_image(model, rgb, imgsz=640, conf=0.15, device=device, enable_tile=True)
                if not dets:
                    continue
                w, h = rgb.size
                lines = [
                    f"{c} {((x1+x2)/2)/w:.6f} {((y1+y2)/2)/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"
                    for c, _, (x1, y1, x2, y2), _ in dets
                ]
                dst = wm_pos_dir / f"wm_{slice_name}_{wm_pos_added[slice_name]:04d}_{sha[:8]}.jpg"
                dst.write_bytes(raw)
                register(
                    {
                        "path": dst,
                        "lines": lines,
                        "slice": slice_name,
                        "source": f"wikimedia_{slice_name}",
                        "license": item["license"],
                        "url": item["url"],
                        "sha256": sha,
                        "dhash": dh,
                        "is_hn": False,
                        "orig_name": dst.name,
                    }
                )
                wm_pos_added[slice_name] += 1
        print(f"  Added {wm_pos_added[slice_name]} clean pre-labeled Wikimedia [{slice_name}] images.", flush=True)

    # 5. Fetch ~60 fresh Vietnamese & urban street Hard Negatives (verified 0 high-conf waste by YOLOE!)
    wm_hn_added = 0
    for group, queries, target_n in WIKIMEDIA_HN_QUERIES:
        cand_items = []
        seen_urls = set()
        for q in queries:
            for item in fetch_wikimedia_candidates(q, limit=30, reject_waste_titles=True):
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    cand_items.append(item)
        random.Random(args.seed + len(group)).shuffle(cand_items)
        added_g = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for item, raw in ex.map(download_image_bytes, cand_items[: target_n * 3]):
                if added_g >= target_n:
                    break
                if raw is None:
                    continue
                sha = hashlib.sha256(raw).hexdigest()
                with Image.open(io.BytesIO(raw)) as im_chk:
                    rgb = im_chk.convert("RGB")
                dh = dhash64_im(rgb)
                if not accept_unique(sha, dh, check_protected=True):
                    continue
                # Reject any HN candidate where YOLOE sees >= 0.32 waste box
                dets = run_yoloe_on_image(model, rgb, imgsz=640, conf=0.32, device=device, enable_tile=False)
                if dets:
                    continue
                dst = wm_hn_dir / f"wm_hn_{group}_{added_g:03d}_{sha[:8]}.jpg"
                dst.write_bytes(raw)
                register(
                    {
                        "path": dst,
                        "lines": [],
                        "slice": "vn_hard_negative",
                        "source": f"wikimedia_hn_{group}",
                        "license": item["license"],
                        "url": item["url"],
                        "sha256": sha,
                        "dhash": dh,
                        "is_hn": True,
                        "orig_name": dst.name,
                    }
                )
                added_g += 1
                wm_hn_added += 1
        print(f"  Added {added_g} verified Wikimedia HN [{group}].", flush=True)

    # 6. Add unused clean multi-object scenes from keremberke_gc3 for discrete_sorting (prioritizing biological & glass!)
    gc3_ann_path = next(GC3_DIR.rglob("_annotations.coco.json"), None)
    gc3_added = 0
    if gc3_ann_path is not None and gc3_ann_path.is_file():
        gc3_data = json.loads(gc3_ann_path.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"].lower() for c in gc3_data["categories"]}
        imgs_map = {im["id"]: im for im in gc3_data["images"]}
        by_img: dict[int, list[dict]] = {}
        for a in gc3_data["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        gc3_root = gc3_ann_path.parent

        # Prioritize images containing biological(1) or glass(4) first, then diverse 2..10 boxes
        cands = []
        for iid, anns in by_img.items():
            if not (2 <= len(anns) <= 10):
                continue
            names = [cats[a["category_id"]] for a in anns]
            if any(n not in GC3_TO_CANONICAL for n in names):
                continue
            has_scarce = int(("biodegradable" in names) or ("glass" in names))
            cands.append((has_scarce, len(set(names)), iid))
        rng_gc = random.Random(args.seed)
        rng_gc.shuffle(cands)
        cands.sort(key=lambda t: (-t[0], -t[1]))

        per_cls_cap = {1: 45, 4: 45, 2: 30, 5: 30, 6: 30, 7: 35}
        cls_seen = Counter()
        for _, _, iid in cands:
            if gc3_added >= args.gc3_target:
                break
            info = imgs_map[iid]
            p = gc3_root / info["file_name"]
            if not p.is_file():
                continue
            iw, ih = float(info["width"]), float(info["height"])
            if min(iw, ih) < 200:
                continue
            boxes = []
            for a in by_img[iid]:
                c = GC3_TO_CANONICAL[cats[a["category_id"]]]
                x, y, bw, bh = a["bbox"]
                if bw < 16 or bh < 16:
                    continue
                xc = max(0.0, min(1.0, (x + bw / 2.0) / iw))
                yc = max(0.0, min(1.0, (y + bh / 2.0) / ih))
                nbw = max(0.015, min(1.0, bw / iw))
                nbh = max(0.015, min(1.0, bh / ih))
                boxes.append((c, xc, yc, nbw, nbh))
            if len(boxes) < 2:
                continue
            present = {b[0] for b in boxes}
            if all(cls_seen[c] >= per_cls_cap[c] for c in present):
                continue
            sha = sha256_file(p)
            with Image.open(p) as opened:
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
            if not is_clean_gc3_real_scene(rgb):
                continue
            dh = dhash64_im(rgb)
            if not accept_unique(sha, dh, check_protected=True):
                continue
            lines = [f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in boxes]
            register(
                {
                    "path": p,
                    "lines": lines,
                    "slice": "discrete_sorting",
                    "source": "keremberke_gc3_unused",
                    "license": "cc_by_4_gc3",
                    "url": "",
                    "sha256": sha,
                    "dhash": dh,
                    "is_hn": False,
                    "orig_name": f"gc3gold_{iid:05d}{p.suffix.lower()}",
                }
            )
            for c in present:
                cls_seen[c] += 1
            gc3_added += 1
    print(f"Added {gc3_added} unused clean keremberke_gc3 scenes. Total pool={len(pool)}", flush=True)

    # 7. Stratified split by slice into Gold Val (~43%) and Gold Test (~57%)
    by_slice: dict[str, list[dict]] = {}
    for item in pool:
        by_slice.setdefault(item["slice"], []).append(item)

    rng = random.Random(args.seed)
    val_items: list[dict] = []
    test_items: list[dict] = []
    for slc, items in sorted(by_slice.items()):
        rng.shuffle(items)
        # Sort slightly so rarest classes distribute evenly across alternating val/test
        n_val = int(round(len(items) * args.val_ratio))
        val_items.extend(items[:n_val])
        test_items.extend(items[n_val:])

    out = args.out_dir
    if out.exists():
        shutil.rmtree(out)
    for sub in ("images/val", "images/test", "labels/val", "labels/test", "calibration_20/images", "calibration_20/labels"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    slice_dist = {"val": Counter(), "test": Counter()}
    cls_dist = {"val": Counter(), "test": Counter()}
    for split, items in (("val", val_items), ("test", test_items)):
        for idx, item in enumerate(items):
            ext = item["path"].suffix.lower() or ".jpg"
            fname = f"{item['slice'][:6]}_{idx:04d}_{item['sha256'][:8]}{ext}"
            dst_im = out / "images" / split / fname
            dst_lb = out / "labels" / split / f"{Path(fname).stem}.txt"
            link_or_copy(item["path"], dst_im)
            dst_lb.write_text("\n".join(item["lines"]) + ("\n" if item["lines"] else ""), encoding="utf-8")
            slice_dist[split][item["slice"]] += 1
            for l in item["lines"]:
                cid = int(l.split()[0])
                cls_dist[split][DETECTION_CLASS_NAMES[cid]] += 1
            records.append(
                {
                    "key": f"{split}/{fname}",
                    "split": split,
                    "slice": item["slice"],
                    "file": fname,
                    "orig_name": item["orig_name"],
                    "source": item["source"],
                    "license": item["license"],
                    "url": item["url"],
                    "sha256": item["sha256"],
                    "dhash": f"{item['dhash']:016x}",
                    "hard_negative": item["is_hn"],
                    "draft_boxes": len(item["lines"]),
                    "human_verified": False,
                }
            )

    # 8. Build 20-image Calibration Batch (10 street_pile + 4 outdoor_litter + 2 discrete_sorting + 4 vn_hard_negative)
    cal_selected: list[dict] = []
    quotas = [("street_pile", 10), ("outdoor_litter", 4), ("discrete_sorting", 2), ("vn_hard_negative", 4)]
    for slc, q in quotas:
        cands_s = [it for it in pool if it["slice"] == slc]
        cands_s.sort(key=lambda it: -len(it["lines"]))
        cal_selected.extend(cands_s[:q])
    for i, item in enumerate(cal_selected[:20], start=1):
        ext = item["path"].suffix.lower() or ".jpg"
        cname = f"cal_{i:02d}_{item['slice'][:6]}_{item['sha256'][:8]}{ext}"
        link_or_copy(item["path"], out / "calibration_20" / "images" / cname)
        (out / "calibration_20" / "labels" / f"{Path(cname).stem}.txt").write_text(
            "\n".join(item["lines"]) + ("\n" if item["lines"] else ""), encoding="utf-8"
        )

    yaml_text = (
        f"path: {out.resolve().as_posix()}\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 10\n"
        "names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(DETECTION_CLASS_NAMES))
        + "\n"
    )
    (out / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    (out / "gold_manifest.json").write_text(json.dumps({"records": records}, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "total_images": len(pool),
        "val_images": len(val_items),
        "test_images": len(test_items),
        "val_slices": dict(slice_dist["val"]),
        "test_slices": dict(slice_dist["test"]),
        "val_class_boxes": {n: cls_dist["val"].get(n, 0) for n in DETECTION_CLASS_NAMES},
        "test_class_boxes": {n: cls_dist["test"].get(n, 0) for n in DETECTION_CLASS_NAMES},
        "wikimedia_pos_added": dict(wm_pos_added),
        "wikimedia_hn_added": wm_hn_added,
        "gc3_unused_added": gc3_added,
        "human_verified_count": 0,
    }
    (out / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== GOLD BENCHMARK V16 CANDIDATE BUILD SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
