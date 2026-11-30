"""Acquire ~250-300 clean wide-angle street/plaza/sidewalk/stairs waste images for V16 offline VLM pseudo-labeling.

Sources (all public, non-gated, visually audited via contact sheet):
  1. Shynuaa/Street-garbage (`train/0.parquet` + `train/1.parquet` — unused in Task 4, dense street garbage scenes)
  2. LianhangZ/J-Litter (`train/0.parquet` — 1920x1080 real urban street/sidewalk scattered litter)
  3. Akhila-9849/waste_littering (`train/0.parquet` — outdoor ground/sidewalk littering scenes)
  4. Wikimedia Commons (`Category:Litter`, `Category:Illegal_dumping`, `Category:Waste_in_Vietnam` + street subcats)

Guarantees:
  - Every saved image capped to max_side <= 1280px (JPEG q=90) and min_side >= 360px.
  - Rejects white-background product cutouts, clipart, screenshots (`is_real_photo`).
  - Strict zero-leakage (`SHA-256` + `dHash64 Hamming <= 6`) against ALL 6 protected benchmark/holdout dirs,
    `data/v16_wikimedia_gold_pool`, AND existing `data/detection_v16_gold/images/train`.
  - Deletes temporary Parquet files immediately after streaming extraction.
  - Emits `contact_sheet_raw_01.jpg`.. for visual verification before running Gemini 2.5 Flash offline labeling.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.acquire_vn_field_pack import (
    ACQUIRE_DHASH_MAX_DIST,
    PROTECTED_DIRS,
    _extract_img_bytes,
    dhash64_im,
    download_parquet_shard,
    is_real_photo,
    normalize_image_bytes,
    safe_unlink,
    sha256_bytes,
    sha256_file,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
UA = "CNTT-KLCN155-WasteDetection-V16WidePack/1.0 (https://github.com/Nhan-create/CNTT-KLCN155-waste-detection)"

EXTRA_DEDUP_DIRS = (
    REPO / "data" / "v16_wikimedia_gold_pool",
    REPO / "data" / "detection_v16_gold" / "images" / "train",
)

WIKIMEDIA_CATEGORIES = (
    "Category:Litter",
    "Category:Illegal_dumping",
    "Category:Waste_in_Vietnam",
    "Category:Litter_by_country",
    "Category:Plastic_pollution",
)

WIKIMEDIA_BAD_TITLE_WORDS = (
    "logo",
    "icon",
    "sign",
    "poster",
    "diagram",
    "chart",
    "map",
    "svg",
    "flag",
    "stamp",
    "coin",
    "cartoon",
    "drawing",
    "painting",
    "microplastic",
    "microscope",
    "infographic",
    "no littering",
    "dont litter",
    "don't litter",
)


def build_seen_index(extra_dirs: tuple[Path, ...] = ()) -> tuple[set[str], list[int]]:
    seen_sha: set[str] = set()
    seen_dh: list[int] = []
    all_dirs = list(PROTECTED_DIRS) + list(EXTRA_DEDUP_DIRS) + list(extra_dirs)
    for d in all_dirs:
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                continue
            try:
                seen_sha.add(sha256_file(p))
                with Image.open(p) as op:
                    seen_dh.append(dhash64_im(ImageOps.exif_transpose(op)))
            except Exception:
                continue
    return seen_sha, seen_dh


def is_duplicate(sha: str, dh: int, seen_sha: set[str], seen_dh: list[int]) -> bool:
    if sha in seen_sha:
        return True
    return any((dh ^ prev).bit_count() <= ACQUIRE_DHASH_MAX_DIST for prev in seen_dh)


def check_and_save_candidate(
    raw_bytes: bytes,
    out_path: Path,
    seen_sha: set[str],
    seen_dh: list[int],
    *,
    min_short_side: int = 360,
    max_aspect: float = 2.6,
    max_side: int = 1280,
) -> tuple[bool, str, tuple[int, int] | None]:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            im = ImageOps.exif_transpose(opened).convert("RGB")
            w, h = im.size
    except Exception:
        return False, "decode_err", None

    short_s, long_s = min(w, h), max(w, h)
    if short_s < min_short_side or long_s < 480:
        return False, "too_small", None
    if (long_s / max(short_s, 1)) > max_aspect:
        return False, "bad_aspect", None
    if not is_real_photo(im):
        return False, "not_real_photo", None

    # Normalize to <=1280px JPEG q=90 and hash post-JPEG bytes for exact leakage safety
    try:
        if max(w, h) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        norm_bytes = buf.getvalue()
        with Image.open(io.BytesIO(norm_bytes)) as op2:
            post_rgb = op2.convert("RGB")
            nw, nh = post_rgb.size
            dh = dhash64_im(post_rgb)
    except Exception:
        return False, "norm_err", None

    sha = sha256_bytes(norm_bytes)
    if is_duplicate(sha, dh, seen_sha, seen_dh):
        return False, "duplicate_or_leak", None

    out_path.write_bytes(norm_bytes)
    seen_sha.add(sha)
    seen_dh.append(dh)
    return True, "ok", (nw, nh)


def harvest_hf_parquet(
    repo_id: str,
    split: str,
    shard_indices: list[int],
    prefix: str,
    target: int,
    img_dir: Path,
    tmp_dir: Path,
    seen_sha: set[str],
    seen_dh: list[int],
    rng: random.Random,
    reject_counts: Counter,
    manifest: list[dict],
    *,
    min_short_side: int = 360,
    prefer_landscape: bool = False,
) -> int:
    r = requests.get(f"https://huggingface.co/api/datasets/{repo_id}/parquet", timeout=20)
    r.raise_for_status()
    shards = r.json().get("default", {}).get(split, [])
    if not shards:
        print(f"  [WARN] No shards for {repo_id}/{split}", flush=True)
        return 0

    kept = 0
    for s_idx in shard_indices:
        if kept >= target or s_idx >= len(shards):
            break
        url = shards[s_idx]
        pq_path = tmp_dir / f"{prefix}_{split}_{s_idx}.parquet"
        print(f"[{prefix}] Downloading {repo_id} {split}/{s_idx}...", flush=True)
        try:
            download_parquet_shard(url, pq_path, f"{prefix}_{split}_{s_idx}")
            pf = pq.ParquetFile(pq_path)
            arrow_cols = list(pf.schema_arrow.names)
            img_col = "image" if "image" in arrow_cols else ("img" if "img" in arrow_cols else arrow_cols[0])

            # Collect row indices first to sample evenly across the shard (avoid consecutive video frames)
            all_rows: list[bytes] = []
            for batch in pf.iter_batches(batch_size=32, columns=[img_col]):
                for cell in batch.column(0).to_pylist():
                    b, _ = _extract_img_bytes(cell)
                    if b:
                        all_rows.append(b)
            del pf
            gc.collect()
        except Exception as exc:
            print(f"  [WARN] Failed shard {repo_id} {split}/{s_idx}: {exc}", flush=True)
            safe_unlink(pq_path)
            continue
        finally:
            safe_unlink(pq_path)

        indices = list(range(len(all_rows)))
        # Even stride + shuffle so we don't grab near-identical adjacent video frames in J-Litter
        if len(indices) > target * 3:
            step = max(1, len(indices) // (target * 3))
            indices = indices[::step]
        rng.shuffle(indices)

        for row_i in indices:
            if kept >= target:
                break
            raw = all_rows[row_i]
            if prefer_landscape:
                try:
                    with Image.open(io.BytesIO(raw)) as op:
                        w, h = ImageOps.exif_transpose(op).size
                    if w < h:
                        reject_counts["portrait_skip"] += 1
                        continue
                except Exception:
                    continue
            dst = img_dir / f"{prefix}_{s_idx}_{row_i:05d}.jpg"
            ok, reason, dims = check_and_save_candidate(
                raw, dst, seen_sha, seen_dh, min_short_side=min_short_side
            )
            if ok and dims is not None:
                kept += 1
                manifest.append(
                    {
                        "file": dst.name,
                        "source": f"hf:{repo_id}/{split}/{s_idx}",
                        "width": dims[0],
                        "height": dims[1],
                    }
                )
            else:
                reject_counts[f"{prefix}:{reason}"] += 1

        del all_rows
        gc.collect()
        print(f"  [{prefix}] kept={kept}/{target} after shard {s_idx}", flush=True)
    return kept


def fetch_wikimedia_category_urls(categories: tuple[str, ...], limit_per_cat: int = 80) -> list[tuple[str, str]]:
    """Fetch (title, image_url) pairs from Wikimedia Commons categories + 1 level of street/litter subcats."""
    session = requests.Session()
    session.headers.update({"User-Agent": UA})
    api = "https://commons.wikimedia.org/w/api.php"
    titles: list[str] = []
    seen_titles: set[str] = set()

    def _list_cat(cat: str, cmtype: str, limit: int) -> list[str]:
        try:
            resp = session.get(
                api,
                params={
                    "action": "query",
                    "list": "categorymembers",
                    "cmtitle": cat,
                    "cmtype": cmtype,
                    "cmlimit": min(limit, 500),
                    "format": "json",
                },
                timeout=20,
            )
            if not resp.ok:
                return []
            return [m["title"] for m in resp.json().get("query", {}).get("categorymembers", [])]
        except Exception:
            return []

    expanded_cats = list(categories)
    for base in ("Category:Litter", "Category:Illegal_dumping"):
        for sub in _list_cat(base, "subcat", 25):
            sl = sub.lower()
            if any(k in sl for k in ("street", "road", "park", "urban", "city", "vietnam", "asia", "plastic", "garbage", "dump", "bin")):
                if sub not in expanded_cats:
                    expanded_cats.append(sub)

    for cat in expanded_cats:
        for t in _list_cat(cat, "file", limit_per_cat):
            tl = t.lower()
            if not tl.endswith((".jpg", ".jpeg", ".png")):
                continue
            if any(bad in tl for bad in WIKIMEDIA_BAD_TITLE_WORDS):
                continue
            if t not in seen_titles:
                seen_titles.add(t)
                titles.append(t)

    # Resolve thumbnail/image URLs in batches of 30 (use 1280px thumburl to download fast)
    results: list[tuple[str, str]] = []
    for i in range(0, len(titles), 30):
        batch = titles[i : i + 30]
        try:
            resp = session.get(
                api,
                params={
                    "action": "query",
                    "titles": "|".join(batch),
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime",
                    "iiurlwidth": 1280,
                    "format": "json",
                },
                timeout=20,
            )
            if not resp.ok:
                continue
            pages = resp.json().get("query", {}).get("pages", {})
            for p in pages.values():
                info = (p.get("imageinfo") or [None])[0]
                if not info:
                    continue
                if info.get("width", 0) < 600 or info.get("height", 0) < 400:
                    continue
                url = info.get("thumburl") or info.get("url")
                if url:
                    results.append((p.get("title", ""), url))
        except Exception:
            continue
    return results


def harvest_wikimedia(
    target: int,
    img_dir: Path,
    seen_sha: set[str],
    seen_dh: list[int],
    rng: random.Random,
    reject_counts: Counter,
    manifest: list[dict],
) -> int:
    print("[wmwide] Querying Wikimedia Commons litter categories...", flush=True)
    candidates = fetch_wikimedia_category_urls(WIKIMEDIA_CATEGORIES, limit_per_cat=60)
    rng.shuffle(candidates)
    print(f"  [wmwide] Found {len(candidates)} candidate URLs, downloading up to {target}...", flush=True)
    session = requests.Session()
    session.headers.update({"User-Agent": UA})
    kept = 0
    consec_fail = 0
    for idx, (title, url) in enumerate(candidates):
        if kept >= target:
            break
        try:
            resp = session.get(url, timeout=8)
            if resp.status_code == 429:
                reject_counts["wmwide:http_429"] += 1
                consec_fail += 1
                if consec_fail >= 8:
                    print("  [wmwide] Wikimedia rate-limited (429), stopping Wikimedia early.", flush=True)
                    break
                time.sleep(1.5)
                continue
            if not resp.ok or len(resp.content) < 15_000:
                reject_counts["wmwide:http_or_tiny"] += 1
                consec_fail += 1
                if consec_fail >= 15:
                    break
                continue
            consec_fail = 0
        except Exception:
            reject_counts["wmwide:net_err"] += 1
            consec_fail += 1
            if consec_fail >= 12:
                break
            continue
        h8 = hashlib.md5(title.encode("utf-8")).hexdigest()[:8]
        dst = img_dir / f"wmwide_{idx:04d}_{h8}.jpg"
        ok, reason, dims = check_and_save_candidate(
            resp.content, dst, seen_sha, seen_dh, min_short_side=400
        )
        if ok and dims is not None:
            kept += 1
            manifest.append(
                {
                    "file": dst.name,
                    "source": f"wikimedia:{title}",
                    "width": dims[0],
                    "height": dims[1],
                }
            )
        else:
            reject_counts[f"wmwide:{reason}"] += 1
        time.sleep(0.25)
    print(f"  [wmwide] kept={kept}/{target}", flush=True)
    return kept


def render_raw_contact_sheets(img_paths: list[Path], out_dir: Path, per_sheet: int = 36) -> list[str]:
    sheets: list[str] = []
    cols, tw, th = 6, 260, 195
    font = ImageFont.load_default()
    for s_idx in range(0, len(img_paths), per_sheet):
        chunk = img_paths[s_idx : s_idx + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        for i, p in enumerate(chunk):
            try:
                with Image.open(p) as op:
                    tile = ImageOps.contain(op.convert("RGB"), (tw - 4, th - 18), Image.Resampling.BILINEAR)
            except Exception:
                continue
            x0, y0 = (i % cols) * tw, (i // cols) * th
            sheet.paste(tile, (x0 + (tw - tile.width) // 2, y0 + 16 + (th - 18 - tile.height) // 2))
            draw.text((x0 + 4, y0 + 2), p.stem[:32], fill=(235, 235, 235), font=font)
        sp = out_dir / f"contact_sheet_raw_{s_idx // per_sheet + 1:02d}.jpg"
        sheet.save(sp, quality=86)
        sheets.append(str(sp))
    return sheets


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire ~250-300 wide-angle street litter images (zero-leakage).")
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "v16_wide_street_pack")
    parser.add_argument("--target-shynuaa", type=int, default=130)
    parser.add_argument("--shynuaa-shards", type=str, default="0,1,2", help="Comma-separated train shard indices")
    parser.add_argument("--target-shynuaa-val", type=int, default=0)
    parser.add_argument("--target-datacluster", type=int, default=0)
    parser.add_argument("--target-jlitter", type=int, default=90)
    parser.add_argument("--target-akhila", type=int, default=50)
    parser.add_argument("--target-wikimedia", type=int, default=30)
    parser.add_argument("--extra-dedup-dir", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--clean", action="store_true", help="Remove existing output directory first")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    out = args.out_dir
    if args.clean and out.exists():
        shutil.rmtree(out)
    img_dir = out / "images"
    tmp_dir = out / "_tmp_parquet"
    img_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("Indexing protected benchmark/holdout sets + existing V16 train...", flush=True)
    seen_sha, seen_dh = build_seen_index(tuple(args.extra_dedup_dir))
    print(f"Dedup index ready: {len(seen_sha)} SHA-256 / {len(seen_dh)} dHash64 ({time.perf_counter()-t0:.1f}s)", flush=True)

    reject_counts: Counter = Counter()
    manifest: list[dict] = []
    shynuaa_shards = [int(x.strip()) for x in args.shynuaa_shards.split(",") if x.strip()]

    try:
        n_shy = (
            harvest_hf_parquet(
                "Shynuaa/Street-garbage",
                "train",
                shynuaa_shards,
                "shytr",
                args.target_shynuaa,
                img_dir,
                tmp_dir,
                seen_sha,
                seen_dh,
                rng,
                reject_counts,
                manifest,
                min_short_side=400,
            )
            if args.target_shynuaa > 0
            else 0
        )
        n_shy_val = (
            harvest_hf_parquet(
                "Shynuaa/Street-garbage",
                "validation",
                [0],
                "shyval",
                args.target_shynuaa_val,
                img_dir,
                tmp_dir,
                seen_sha,
                seen_dh,
                rng,
                reject_counts,
                manifest,
                min_short_side=400,
            )
            if args.target_shynuaa_val > 0
            else 0
        )
        n_dc = (
            harvest_hf_parquet(
                "Dataclusterlabspvtltd/Domestic-Trash-Garbage-Dataset",
                "train",
                [0, 1],
                "dctrs",
                args.target_datacluster,
                img_dir,
                tmp_dir,
                seen_sha,
                seen_dh,
                rng,
                reject_counts,
                manifest,
                min_short_side=400,
            )
            if args.target_datacluster > 0
            else 0
        )
        n_jlit = (
            harvest_hf_parquet(
                "LianhangZ/J-Litter",
                "train",
                [0],
                "jlitter",
                args.target_jlitter,
                img_dir,
                tmp_dir,
                seen_sha,
                seen_dh,
                rng,
                reject_counts,
                manifest,
                min_short_side=480,
                prefer_landscape=True,
            )
            if args.target_jlitter > 0
            else 0
        )
        n_akh = (
            harvest_hf_parquet(
                "Akhila-9849/waste_littering",
                "train",
                [0],
                "akhila",
                args.target_akhila,
                img_dir,
                tmp_dir,
                seen_sha,
                seen_dh,
                rng,
                reject_counts,
                manifest,
                min_short_side=400,
            )
            if args.target_akhila > 0
            else 0
        )
        n_wm = (
            harvest_wikimedia(
                args.target_wikimedia,
                img_dir,
                seen_sha,
                seen_dh,
                rng,
                reject_counts,
                manifest,
            )
            if args.target_wikimedia > 0
            else 0
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    saved_imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    sample_for_sheets = list(saved_imgs)
    rng.shuffle(sample_for_sheets)
    sheets = render_raw_contact_sheets(sample_for_sheets[:72], out)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "total_images": len(saved_imgs),
        "by_source": {
            "shynuaa_train": n_shy,
            "shynuaa_val0": n_shy_val,
            "datacluster_domestic_trash": n_dc,
            "jlitter": n_jlit,
            "akhila_waste_littering": n_akh,
            "wikimedia_commons": n_wm,
        },
        "rejected": dict(sorted(reject_counts.items())),
        "contact_sheets": sheets,
        "free_gb": round(shutil.disk_usage(out).free / (1024 ** 3), 2),
        "files": manifest,
    }
    (out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== WIDE STREET PACK ACQUISITION SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "files"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
