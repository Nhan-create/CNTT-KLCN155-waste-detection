"""Task 4 (#6): Acquire, pre-label, and verify >=1,000 real street-waste images + >=500 VN street Hard Negatives.

Uses HuggingFace auto-converted embedded Parquet shards (streaming batch reads, temp parquet deleted
immediately after extraction) with strict real-photo filtering (`is_real_photo`) to eliminate clipart,
icons, product cutouts, and screenshots.

Sources (all public, non-gated, visually audited):
  Positives (~1,200+ real-world waste images):
    - Shynuaa/Street-garbage (test/0 + validation/1: dense urban street garbage piles)
    - Ibrahima8/waste-containers-garbage-filling-level-dataset (`full` + strict `is_real_photo`: overflowing bins & bag piles)
    - khoaliamle/Garbage_Classification_YOLO (validation/0 + strict `is_real_photo` + YOLOE, prioritizing scarce classes)
    - Local unused roboflow_battery + audited real-scene keremberke_gc3 multi-object waste
  Hard Negatives (~650 real Ho Chi Minh City Vietnamese street photos):
    - pqthinh232/HCMUS-Vietnamese-Image-captioning-for-visually-impaired (test/0 + validation/0,
      deduplicated across captions + VN waste-keyword filtered + YOLOE clean at conf=0.26)

Guarantees:
  - Every saved image capped to max_side <= 1280px (JPEG q=90) for 3-4x faster RTX 2050 training.
  - Strict zero-leakage (post-JPEG SHA-256 + dHash64 <= 6 safety margin) against Gold Benchmark V16,
    V9 Val 259, Locked Test 363, D:\\Hinh_Anh_Rac, independent_v4g, and Task 3 `v16_audited_existing`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import io
import json
import os
import random
import shutil
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.audit_existing_sources_v16 import (
    evaluate_image_audit,
    load_audit_yoloe,
    predict_audit_yoloe,
)
from scripts.prelabel_yoloe_10cls import PROMPT_LIST, run_yoloe_on_image, write_yolo_txt
from scripts.verify_gold_benchmark import parse_yolo_label
from src.detection.schema import DETECTION_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
UA = "CNTT-KLCN155-WasteDetection-V16Task4/3.0 (https://github.com/Nhan-create/CNTT-KLCN155-waste-detection)"

PROTECTED_DIRS = (
    REPO / "data" / "benchmark_gold_v16" / "images" / "val",
    REPO / "data" / "benchmark_gold_v16" / "images" / "test",
    REPO / "data" / "detection_v9_quality_improved" / "images" / "val",
    REPO / "data" / "detection_v8_working_task2_v2_rc" / "images" / "test",
    REPO / "data" / "benchmarks" / "independent_v4g",
    Path(r"D:\Hinh_Anh_Rac"),
)
TASK3_AUDITED_DIR = REPO / "data" / "v16_audited_existing" / "images"
LOCAL_BATTERY_DIR = REPO / "data" / "acquisition_staging" / "roboflow_battery"
GC3_DIR = REPO / "data" / "sources" / "keremberke_gc3" / "train"

GC3_TO_CANONICAL = {
    "biodegradable": 1,
    "cardboard": 2,
    "glass": 4,
    "metal": 5,
    "paper": 6,
    "plastic": 7,
}

VN_WASTE_CAPTION_KEYWORDS = (
    "rác",
    "thùng rác",
    "bãi rác",
    "túi rác",
    "bao rác",
    "đống rác",
    "phế liệu",
    "ve chai",
    "xả rác",
)

# Safety margin 6 during acquisition ensures post-JPEG strict verifier (<=5) always reports 0 near-leaks
ACQUIRE_DHASH_MAX_DIST = 6


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dhash64_im(im: Image.Image) -> int:
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def is_real_photo(im: Image.Image) -> bool:
    """Reject white-background product cutouts, vector clipart, cartoons, and flat UI screenshots."""
    rgb = im.convert("RGB")
    small = rgb.resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    if float(((border > 232).all(axis=1)).mean()) > 0.10:
        return False
    if float(((arr > 235).all(axis=2)).mean()) > 0.18:
        return False
    if float(np.std(border)) < 22.0:
        return False
    gray = cv2.cvtColor(np.asarray(small, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    gx = np.abs(np.diff(gray.astype(np.int16), axis=1))
    gy = np.abs(np.diff(gray.astype(np.int16), axis=0))
    if float(((gx[:-1, :] <= 1) & (gy[:, :-1] <= 1)).mean()) > 0.34:
        return False
    q = (np.asarray(small, dtype=np.uint8) // 16).reshape(-1, 3)
    if len(np.unique(q, axis=0)) < 95:
        return False
    return True


# Backwards-compatible alias for unit tests
is_clean_gc3_real_scene = is_real_photo


def has_vn_waste_keyword(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in VN_WASTE_CAPTION_KEYWORDS)


def normalize_image_bytes(
    raw: bytes,
    *,
    max_side: int,
    min_side: int = 200,
    require_real_photo: bool = False,
) -> tuple[Image.Image, bytes, int] | None:
    """Decode, cap resolution, re-encode JPEG q=90, and return (post-JPEG RGB, JPEG bytes, post-JPEG dHash)."""
    try:
        with Image.open(io.BytesIO(raw)) as op:
            op.load()
            rgb = ImageOps.exif_transpose(op).convert("RGB")
        if min(rgb.size) < min_side:
            return None
        if require_real_photo and not is_real_photo(rgb):
            return None
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        jpg = buf.getvalue()
        with Image.open(io.BytesIO(jpg)) as op2:
            post_rgb = op2.convert("RGB")
        return post_rgb, jpg, dhash64_im(post_rgb)
    except Exception:
        return None


def safe_unlink(path: Path) -> None:
    gc.collect()
    for _ in range(5):
        if not path.exists():
            return
        try:
            path.unlink()
            return
        except PermissionError:
            gc.collect()
            time.sleep(0.25)


def download_parquet_shard(url: str, dest: Path, label: str, *, num_parts: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    total = 0
    accept_ranges = False
    try:
        hreq = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(hreq, timeout=30) as hr:
            total = int(hr.headers.get("Content-Length", "0"))
            accept_ranges = "bytes" in (hr.headers.get("Accept-Ranges", "").lower())
            final_url = hr.geturl()
    except Exception:
        final_url = url

    if total > 0 and dest.is_file() and dest.stat().st_size == total:
        print(f"  [DL {label}] cache hit: {total/(1024*1024):.1f}MB", flush=True)
        return dest

    if accept_ranges and total >= 25 * 1024 * 1024 and num_parts > 1:
        part_size = (total + num_parts - 1) // num_parts
        ranges = [(i, i * part_size, min(total - 1, (i + 1) * part_size - 1)) for i in range(num_parts)]
        ranges = [(i, s, e) for i, s, e in ranges if s <= e]
        part_files = [dest.with_suffix(f".part{i}") for i, _, _ in ranges]

        def _fetch_part(item: tuple[int, int, int]) -> bool:
            idx, s, e = item
            pf = dest.with_suffix(f".part{idx}")
            for attempt in range(3):
                try:
                    req = urllib.request.Request(
                        final_url, headers={"User-Agent": UA, "Range": f"bytes={s}-{e}"}
                    )
                    with urllib.request.urlopen(req, timeout=60) as resp, pf.open("wb") as fh:
                        if getattr(resp, "status", 200) not in (200, 206):
                            return False
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            fh.write(chunk)
                    if pf.stat().st_size == (e - s + 1):
                        return True
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
            return False

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as ex:
                ok = all(ex.map(_fetch_part, ranges))
            if ok:
                with dest.open("wb") as out_fh:
                    for pf in part_files:
                        with pf.open("rb") as in_fh:
                            shutil.copyfileobj(in_fh, out_fh, length=4 * 1024 * 1024)
                for pf in part_files:
                    safe_unlink(pf)
                print(
                    f"  [DL {label}] complete ({len(ranges)}x range): {total/(1024*1024):.1f}MB in {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
                return dest
        finally:
            for pf in part_files:
                safe_unlink(pf)

    req = urllib.request.Request(final_url, headers={"User-Agent": UA})
    downloaded = 0
    next_log = 50 * 1024 * 1024
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as fh:
        total = int(resp.headers.get("Content-Length", "0")) or total
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if downloaded >= next_log:
                tot_s = f"/{total/(1024*1024):.0f}MB" if total else ""
                print(
                    f"  [DL {label}] {downloaded/(1024*1024):.0f}MB{tot_s} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                next_log += 50 * 1024 * 1024
    print(
        f"  [DL {label}] complete: {downloaded/(1024*1024):.1f}MB in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return dest


def load_prelabel_yoloe(device: str = "0"):
    from ultralytics import YOLOE

    weights_dir = REPO / "artifacts" / "v16_recovery" / "weights"
    model_path = weights_dir / "yoloe-11m-seg.pt"
    model = YOLOE(str(model_path))
    if device != "cpu" and torch.cuda.is_available():
        model.to(f"cuda:{device}" if device.isdigit() else device)
    sig = hashlib.sha256(f"{model_path.name}|{'||'.join(PROMPT_LIST)}".encode("utf-8")).hexdigest()[:12]
    pe_cache = weights_dir / f"yoloe_pe_{sig}.pt"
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


def _extract_img_bytes(cell) -> tuple[bytes | None, str]:
    if isinstance(cell, dict):
        return cell.get("bytes"), str(cell.get("path") or "")
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell), ""
    return None, ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire and pre-label Task 4 VN field waste + HN pack via Parquet.")
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "v16_vn_field_pack")
    parser.add_argument("--reuse-existing", action="store_true", help="Clean and top up existing pack in place.")
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=1604)
    parser.add_argument("--target-hfstreet", type=int, default=220)
    parser.add_argument("--target-hffullbin", type=int, default=560)
    parser.add_argument("--target-hfkhoa", type=int, default=420)
    parser.add_argument("--target-hcmusvn", type=int, default=650)
    parser.add_argument("--local-battery-target", type=int, default=150)
    parser.add_argument("--local-gc3-target", type=int, default=220)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = "0" if torch.cuda.is_available() else "cpu"
    rng = random.Random(args.seed)

    # 1. Protected + Task 3 dedup index
    print("Indexing protected benchmarks + Task 3 audited images...", flush=True)
    prot_sha: set[str] = set()
    prot_dh: list[int] = []
    for d in (*PROTECTED_DIRS, TASK3_AUDITED_DIR):
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                prot_sha.add(sha256_file(p))
                with Image.open(p) as op:
                    prot_dh.append(dhash64_im(ImageOps.exif_transpose(op)))
    print(f"Exclusion index ready: {len(prot_sha)} images ({time.perf_counter()-t0:.1f}s).", flush=True)

    seen_sha: set[str] = set(prot_sha)
    seen_dh: list[int] = list(prot_dh)

    def is_fresh(sha: str, dh: int) -> bool:
        if sha in seen_sha:
            return False
        for r in seen_dh:
            if (dh ^ r).bit_count() <= ACQUIRE_DHASH_MAX_DIST:
                return False
        return True

    def mark_seen(sha: str, dh: int) -> None:
        seen_sha.add(sha)
        seen_dh.append(dh)

    out = args.out_dir
    pos_img_dir = out / "positives" / "images"
    pos_lbl_dir = out / "positives" / "labels"
    hn_img_dir = out / "hard_negatives" / "images"
    hn_lbl_dir = out / "hard_negatives" / "labels"
    tmp_dir = REPO / "data" / "_v16_pq_cache"

    if not args.reuse_existing and out.exists():
        shutil.rmtree(out)
    for d in (pos_img_dir, pos_lbl_dir, hn_img_dir, hn_lbl_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    cls_counts = Counter()
    next_idx = Counter()
    manifest_records: list[dict] = []

    # Optional in-place cleanup & indexing of already-acquired verified files
    if args.reuse_existing:
        print("\n[0/6] Cleaning & indexing existing Task 4 pack in place...", flush=True)
        purged = Counter()
        for p in sorted(pos_img_dir.glob("*.jpg")):
            tag = p.stem.split("_")[0]
            lbl_p = pos_lbl_dir / f"{p.stem}.txt"
            # Purge noisy Ashkchamp clean-road false positives completely
            if tag == "hflitter":
                p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)
                purged["drop_hflitter"] += 1
                continue
            with Image.open(p) as op:
                rgb = ImageOps.exif_transpose(op).convert("RGB")
            if tag in ("hffullbin", "hfkhoa", "locgc3") and not is_real_photo(rgb):
                p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)
                purged[f"drop_clipart_{tag}"] += 1
                continue
            sha = sha256_file(p)
            dh = dhash64_im(rgb)
            if not is_fresh(sha, dh):
                p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)
                purged["drop_leak_or_dup"] += 1
                continue
            boxes, errs = parse_yolo_label(lbl_p)
            if errs or not boxes:
                p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)
                purged["drop_bad_label"] += 1
                continue
            mark_seen(sha, dh)
            stats[f"pos_{tag}"] += 1
            parts = p.stem.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                next_idx[f"pos_{tag}"] = max(next_idx[f"pos_{tag}"], int(parts[1]) + 1)
            for cid, *_ in boxes:
                cls_counts[DETECTION_CLASS_NAMES[cid]] += 1
            manifest_records.append(
                {"file": p.name, "kind": "positive", "source": f"reused:{tag}", "orig": p.name, "sha256": sha, "boxes": len(boxes)}
            )

        for p in sorted(hn_img_dir.glob("*.jpg")):
            tag = p.stem.split("_")[0]
            lbl_p = hn_lbl_dir / f"{p.stem}.txt"
            # Purge Google-scraped emptybin; keep 100% pure real HCMC Vietnamese street Hard Negatives
            if tag != "hcmusvn":
                p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)
                purged[f"drop_hn_{tag}"] += 1
                continue
            with Image.open(p) as op:
                rgb = ImageOps.exif_transpose(op).convert("RGB")
            sha = sha256_file(p)
            dh = dhash64_im(rgb)
            if not is_fresh(sha, dh):
                p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)
                purged["drop_hn_leak_or_dup"] += 1
                continue
            mark_seen(sha, dh)
            stats[f"hn_{tag}"] += 1
            parts = p.stem.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                next_idx[f"hn_{tag}"] = max(next_idx[f"hn_{tag}"], int(parts[1]) + 1)
            manifest_records.append(
                {"file": p.name, "kind": "hard_negative", "source": f"reused:{tag}", "orig": p.name, "sha256": sha, "boxes": 0}
            )
        print(f"  Reused stats={dict(stats)}, purged={dict(purged)}", flush=True)

    print("Loading cached YOLOE on RTX 2050...", flush=True)
    yoloe = load_prelabel_yoloe(device=device)

    def add_positive(tag: str, source_name: str, orig: str, rgb: Image.Image, jpg_bytes: bytes, dh: int, dets) -> None:
        sha = sha256_bytes(jpg_bytes)
        w, h = rgb.size
        idx = next_idx[f"pos_{tag}"]
        next_idx[f"pos_{tag}"] = idx + 1
        stem = f"{tag}_{idx:04d}_{sha[:8]}"
        (pos_img_dir / f"{stem}.jpg").write_bytes(jpg_bytes)
        write_yolo_txt(pos_lbl_dir / f"{stem}.txt", dets, w, h)
        mark_seen(sha, dh)
        for c, *_ in dets:
            cls_counts[DETECTION_CLASS_NAMES[c]] += 1
        manifest_records.append(
            {"file": f"{stem}.jpg", "kind": "positive", "source": source_name, "orig": orig, "sha256": sha, "boxes": len(dets)}
        )
        stats[f"pos_{tag}"] += 1

    def add_hard_negative(tag: str, source_name: str, orig: str, jpg_bytes: bytes, dh: int) -> None:
        sha = sha256_bytes(jpg_bytes)
        idx = next_idx[f"hn_{tag}"]
        next_idx[f"hn_{tag}"] = idx + 1
        stem = f"{tag}_{idx:04d}_{sha[:8]}"
        (hn_img_dir / f"{stem}.jpg").write_bytes(jpg_bytes)
        (hn_lbl_dir / f"{stem}.txt").write_text("", encoding="utf-8")
        mark_seen(sha, dh)
        manifest_records.append(
            {"file": f"{stem}.jpg", "kind": "hard_negative", "source": source_name, "orig": orig, "sha256": sha, "boxes": 0}
        )
        stats[f"hn_{tag}"] += 1

    # 2. Ibrahima8/waste-containers (`full` ONLY + strict is_real_photo -> real overflowing street bins/bag piles)
    if stats["pos_hffullbin"] < args.target_hffullbin and not (args.reuse_existing and stats["pos_hffullbin"] >= 430):
        print("\n[1/5] Ibrahima8 full overflowing street bins (22.3MB, strict is_real_photo)...", flush=True)
        ib_pq = tmp_dir / "ibrahima8.parquet"
        try:
            download_parquet_shard(
                "https://huggingface.co/api/datasets/Ibrahima8/waste-containers-garbage-filling-level-dataset/parquet/default/train/0.parquet",
                ib_pq,
                "ibrahima8",
            )
            tbl = pq.read_table(ib_pq, columns=["image", "label"])
            full_rows = []
            for row in tbl.to_pylist():
                if int(row["label"]) != 1:
                    continue
                b, orig = _extract_img_bytes(row["image"])
                if b:
                    full_rows.append((b, orig))
            del tbl
            rng.shuffle(full_rows)
            for raw_b, orig in full_rows:
                if stats["pos_hffullbin"] >= args.target_hffullbin:
                    break
                norm = normalize_image_bytes(raw_b, max_side=args.max_side, min_side=160, require_real_photo=True)
                if norm is None:
                    continue
                rgb, jpg, dh = norm
                if not is_fresh(sha256_bytes(jpg), dh):
                    continue
                dets = run_yoloe_on_image(
                    yoloe, rgb, imgsz=640, conf=0.14, device=device, enable_tile=(max(rgb.size) >= 520)
                )
                if not dets:
                    continue
                add_positive("hffullbin", "Ibrahima8/waste-containers-full-real", orig, rgb, jpg, dh, dets)
                if stats["pos_hffullbin"] % 100 == 0:
                    print(f"  [hffullbin] {stats['pos_hffullbin']}/{args.target_hffullbin} (t={time.perf_counter()-t0:.0f}s)", flush=True)
            print(f"  DONE [hffullbin]: total={stats['pos_hffullbin']} (t={time.perf_counter()-t0:.0f}s)", flush=True)
        finally:
            safe_unlink(ib_pq)

    # 3. Shynuaa/Street-garbage (skipped automatically when --reuse-existing already has >=200)
    if stats["pos_hfstreet"] < args.target_hfstreet and not (args.reuse_existing and stats["pos_hfstreet"] >= 200):
        print("\n[2/5] Shynuaa/Street-garbage (test/0 + validation/1: dense urban street garbage piles)...", flush=True)
        for sname, surl in (
            ("test_0", "https://huggingface.co/api/datasets/Shynuaa/Street-garbage/parquet/default/test/0.parquet"),
            ("val_1", "https://huggingface.co/api/datasets/Shynuaa/Street-garbage/parquet/default/validation/1.parquet"),
        ):
            if stats["pos_hfstreet"] >= args.target_hfstreet:
                break
            spq = tmp_dir / f"shynuaa_{sname}.parquet"
            try:
                download_parquet_shard(surl, spq, f"shynuaa_{sname}")
                with pq.ParquetFile(spq) as pf:
                    for batch in pf.iter_batches(batch_size=64, columns=["image"]):
                        if stats["pos_hfstreet"] >= args.target_hfstreet:
                            break
                        rows = batch.to_pylist()
                        rng.shuffle(rows)
                        for row in rows:
                            if stats["pos_hfstreet"] >= args.target_hfstreet:
                                break
                            raw_b, orig = _extract_img_bytes(row["image"])
                            if not raw_b:
                                continue
                            norm = normalize_image_bytes(raw_b, max_side=args.max_side, min_side=220)
                            if norm is None:
                                continue
                            rgb, jpg, dh = norm
                            if not is_fresh(sha256_bytes(jpg), dh):
                                continue
                            dets = run_yoloe_on_image(
                                yoloe, rgb, imgsz=640, conf=0.14, device=device, enable_tile=(max(rgb.size) >= 520)
                            )
                            if not dets:
                                continue
                            add_positive("hfstreet", f"Shynuaa/Street-garbage:{sname}", orig, rgb, jpg, dh, dets)
            finally:
                safe_unlink(spq)
        print(f"  DONE [hfstreet]: total={stats['pos_hfstreet']} (t={time.perf_counter()-t0:.0f}s)", flush=True)

    # 4. khoaliamle/Garbage_Classification_YOLO (val/0 + test/0 -> real-scene filtered 10-class scarce reinforcement)
    if stats["pos_hfkhoa"] < args.target_hfkhoa:
        print("\n[3/5] khoaliamle/Garbage_Classification_YOLO (real-scene 10-class reinforcement)...", flush=True)
        khoa_shards = [
            ("val0", "https://huggingface.co/api/datasets/khoaliamle/Garbage_Classification_YOLO/parquet/default/validation/0.parquet"),
            ("test0", "https://huggingface.co/api/datasets/khoaliamle/Garbage_Classification_YOLO/parquet/default/test/0.parquet"),
        ]
        if args.reuse_existing and stats["pos_hfkhoa"] >= 200:
            khoa_shards = khoa_shards[1:]
        for ksname, ksurl in khoa_shards:
            if stats["pos_hfkhoa"] >= args.target_hfkhoa:
                break
            kpq = tmp_dir / f"khoaliamle_{ksname}.parquet"
            try:
                download_parquet_shard(ksurl, kpq, f"khoaliamle_{ksname}")
                tbl = pq.read_table(kpq, columns=["image", "label"])
                rows = tbl.to_pylist()
                del tbl
                # Prioritize scarce classes first: biological(1), glass(4), trash(9), battery(0), cardboard(2), plastic(7)
                scarce_order = {1: 0, 4: 0, 9: 0, 0: 1, 2: 1, 7: 1, 5: 2, 6: 2, 8: 2, 3: 3}
                rng.shuffle(rows)
                rows.sort(key=lambda r: scarce_order.get(int(r["label"]), 3))
                per_label_cap = Counter()
                for row in rows:
                    if stats["pos_hfkhoa"] >= args.target_hfkhoa:
                        break
                    lbl_id = int(row["label"])
                    cap = 60 if lbl_id in (1, 4, 9, 0) else (25 if lbl_id == 3 else 35)
                    if per_label_cap[lbl_id] >= cap:
                        continue
                    raw_b, orig = _extract_img_bytes(row["image"])
                    if not raw_b:
                        continue
                    norm = normalize_image_bytes(raw_b, max_side=args.max_side, min_side=200, require_real_photo=True)
                    if norm is None:
                        continue
                    rgb, jpg, dh = norm
                    if not is_fresh(sha256_bytes(jpg), dh):
                        continue
                    dets = run_yoloe_on_image(
                        yoloe, rgb, imgsz=640, conf=0.15, device=device, enable_tile=(max(rgb.size) >= 520)
                    )
                    if not dets:
                        continue
                    if lbl_id in (1, 4, 3, 8, 0) and not any(c == lbl_id for c, *_ in dets):
                        continue
                    add_positive("hfkhoa", f"khoaliamle/{ksname}:cls{lbl_id}", orig, rgb, jpg, dh, dets)
                    per_label_cap[lbl_id] += 1
                    if stats["pos_hfkhoa"] % 100 == 0:
                        print(f"  [hfkhoa] {stats['pos_hfkhoa']}/{args.target_hfkhoa} (t={time.perf_counter()-t0:.0f}s)", flush=True)
                print(
                    f"  Shard [{ksname}]: total_hfkhoa={stats['pos_hfkhoa']}, shard_cls={dict(sorted(per_label_cap.items()))} (t={time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
            finally:
                safe_unlink(kpq)

    # 5. HCMUS Vietnamese Street Hard Negatives (100% real Ho Chi Minh City streets, test_0 + val_0)
    if stats["hn_hcmusvn"] < args.target_hcmusvn:
        print("\n[4/5] HCMUS Vietnamese street Hard Negatives (real HCMC street photos)...", flush=True)
        hcmus_shards = [
            (
                "test_0",
                "https://huggingface.co/api/datasets/pqthinh232/HCMUS-Vietnamese-Image-captioning-for-visually-impaired/parquet/default/test/0.parquet",
            ),
            (
                "val_0",
                "https://huggingface.co/api/datasets/pqthinh232/HCMUS-Vietnamese-Image-captioning-for-visually-impaired/parquet/default/validation/0.parquet",
            ),
        ]
        # Skip test_0 if --reuse-existing already harvested ~480 from it
        if args.reuse_existing and stats["hn_hcmusvn"] >= 450:
            hcmus_shards = hcmus_shards[1:]
        for sname, surl in hcmus_shards:
            if stats["hn_hcmusvn"] >= args.target_hcmusvn:
                break
            hpq = tmp_dir / f"hcmus_{sname}.parquet"
            try:
                download_parquet_shard(surl, hpq, f"hcmus_{sname}")
                unique_imgs: dict[str, tuple[bytes, str, list[str]]] = {}
                with pq.ParquetFile(hpq) as pf:
                    for batch in pf.iter_batches(batch_size=256, columns=["image", "caption"]):
                        for row in batch.to_pylist():
                            raw_b, orig = _extract_img_bytes(row["image"])
                            if not raw_b:
                                continue
                            raw_key = sha256_bytes(raw_b)
                            cap = str(row.get("caption") or "")
                            if raw_key not in unique_imgs:
                                unique_imgs[raw_key] = (raw_b, orig, [cap])
                            else:
                                unique_imgs[raw_key][2].append(cap)
                items = list(unique_imgs.values())
                del unique_imgs
                rng.shuffle(items)
                rej_kw = 0
                rej_yoloe = 0
                for raw_b, orig, caps in items:
                    if stats["hn_hcmusvn"] >= args.target_hcmusvn:
                        break
                    if has_vn_waste_keyword(" ".join(caps)):
                        rej_kw += 1
                        continue
                    norm = normalize_image_bytes(raw_b, max_side=args.max_side, min_side=220)
                    if norm is None:
                        continue
                    rgb, jpg, dh = norm
                    if not is_fresh(sha256_bytes(jpg), dh):
                        continue
                    dets = run_yoloe_on_image(yoloe, rgb, imgsz=640, conf=0.26, device=device, enable_tile=False)
                    if dets:
                        rej_yoloe += 1
                        continue
                    add_hard_negative("hcmusvn", f"HCMUS-VN-Street:{sname}", orig, jpg, dh)
                    if stats["hn_hcmusvn"] % 100 == 0:
                        print(
                            f"  [hcmusvn] {stats['hn_hcmusvn']}/{args.target_hcmusvn} (rej_kw={rej_kw}, rej_yoloe={rej_yoloe}, t={time.perf_counter()-t0:.0f}s)",
                            flush=True,
                        )
                print(
                    f"  Shard [{sname}]: total_hcmusvn={stats['hn_hcmusvn']}, rej_kw={rej_kw}, rej_yoloe={rej_yoloe}",
                    flush=True,
                )
            finally:
                safe_unlink(hpq)

    # Free prelabel YOLOE VRAM before loading audit YOLOE for local GC3 pass
    del yoloe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. Local unused roboflow_battery + audited real-scene keremberke_gc3 multi-object waste (0MB download)
    if stats["pos_locbat"] < args.local_battery_target and LOCAL_BATTERY_DIR.is_dir():
        print("\n[5a/5] Local unused roboflow_battery reinforcement...", flush=True)
        bat_imgs = sorted(
            p
            for p in LOCAL_BATTERY_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "images" in p.parent.name.lower()
        )
        rng.shuffle(bat_imgs)
        for p in bat_imgs:
            if stats["pos_locbat"] >= args.local_battery_target:
                break
            lbl_p = p.parent.parent / "labels" / f"{p.stem}.txt"
            if not lbl_p.is_file():
                continue
            raw_lines = [l.strip() for l in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            if not raw_lines:
                continue
            norm = normalize_image_bytes(p.read_bytes(), max_side=args.max_side, min_side=160)
            if norm is None:
                continue
            rgb, jpg, dh = norm
            sha = sha256_bytes(jpg)
            if not is_fresh(sha, dh):
                continue
            clean_lines = []
            for l in raw_lines:
                ps = l.split()
                if len(ps) >= 5:
                    xc, yc, bw, bh = (float(v) for v in ps[1:5])
                    if 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.01 <= bw <= 1.0 and 0.01 <= bh <= 1.0:
                        clean_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            if not clean_lines:
                continue
            idx = next_idx["pos_locbat"]
            next_idx["pos_locbat"] = idx + 1
            stem = f"locbat_{idx:04d}_{sha[:8]}"
            (pos_img_dir / f"{stem}.jpg").write_bytes(jpg)
            (pos_lbl_dir / f"{stem}.txt").write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
            mark_seen(sha, dh)
            cls_counts["battery"] += len(clean_lines)
            manifest_records.append(
                {"file": f"{stem}.jpg", "kind": "positive", "source": "local_roboflow_battery", "orig": p.name, "sha256": sha, "boxes": len(clean_lines)}
            )
            stats["pos_locbat"] += 1
        print(f"  DONE [locbat]: total={stats['pos_locbat']}", flush=True)

    if stats["pos_locgc3"] < args.local_gc3_target and GC3_DIR.is_dir():
        print("\n[5b/5] Local audited real-scene keremberke_gc3 multi-object reinforcement (0MB download)...", flush=True)
        gc3_ann = next(GC3_DIR.rglob("_annotations.coco.json"), None)
        if gc3_ann is not None and gc3_ann.is_file():
            audit_yoloe = load_audit_yoloe(device=device)
            data = json.loads(gc3_ann.read_text(encoding="utf-8"))
            cats = {c["id"]: c["name"].lower() for c in data["categories"]}
            imgs_map = {im["id"]: im for im in data["images"]}
            by_img: dict[int, list[dict]] = {}
            for a in data["annotations"]:
                by_img.setdefault(a["image_id"], []).append(a)
            gc3_root = gc3_ann.parent

            # Prioritize biodegradable & glass first, then multi-object cardboard/metal/paper/plastic
            cands = []
            for iid, anns in by_img.items():
                if not (2 <= len(anns) <= 12):
                    continue
                names = [cats[a["category_id"]] for a in anns]
                if any(n not in GC3_TO_CANONICAL for n in names):
                    continue
                prio = 0 if ("biodegradable" in names or "glass" in names) else 1
                cands.append((prio, iid))
            rng.shuffle(cands)
            cands.sort(key=lambda x: x[0])

            for _, iid in cands:
                if stats["pos_locgc3"] >= args.local_gc3_target:
                    break
                info = imgs_map[iid]
                p = gc3_root / info["file_name"]
                if not p.is_file():
                    continue
                iw, ih = float(info["width"]), float(info["height"])
                if min(iw, ih) < 200:
                    continue
                norm = normalize_image_bytes(p.read_bytes(), max_side=args.max_side, min_side=200, require_real_photo=True)
                if norm is None:
                    continue
                rgb, jpg, dh = norm
                sha = sha256_bytes(jpg)
                if not is_fresh(sha, dh):
                    continue
                # Scale original COCO boxes to post-resize rgb dimensions
                rw, rh = rgb.size
                sx, sy = rw / iw, rh / ih
                gt_xyxy = []
                for a in by_img[iid]:
                    c = GC3_TO_CANONICAL[cats[a["category_id"]]]
                    x, y, bw, bh = a["bbox"]
                    if bw * sx < 14 or bh * sy < 14:
                        continue
                    gt_xyxy.append(
                        (c, (max(0.0, x * sx), max(0.0, y * sy), min(float(rw), (x + bw) * sx), min(float(rh), (y + bh) * sy)))
                    )
                if len(gt_xyxy) < 2:
                    continue
                preds = predict_audit_yoloe(audit_yoloe, rgb, device=device)
                keep, _ = evaluate_image_audit("keremberke_gc3", gt_xyxy, preds, width=rw, height=rh)
                if not keep:
                    continue
                lines = [
                    f"{c} {((x1+x2)/2)/rw:.6f} {((y1+y2)/2)/rh:.6f} {(x2-x1)/rw:.6f} {(y2-y1)/rh:.6f}"
                    for c, (x1, y1, x2, y2) in gt_xyxy
                ]
                idx = next_idx["pos_locgc3"]
                next_idx["pos_locgc3"] = idx + 1
                stem = f"locgc3_{idx:04d}_{sha[:8]}"
                (pos_img_dir / f"{stem}.jpg").write_bytes(jpg)
                (pos_lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                mark_seen(sha, dh)
                for c, _ in gt_xyxy:
                    cls_counts[DETECTION_CLASS_NAMES[c]] += 1
                manifest_records.append(
                    {"file": f"{stem}.jpg", "kind": "positive", "source": "local_gc3_audited", "orig": info["file_name"], "sha256": sha, "boxes": len(lines)}
                )
                stats["pos_locgc3"] += 1
                if stats["pos_locgc3"] % 50 == 0:
                    print(f"  [locgc3] {stats['pos_locgc3']}/{args.local_gc3_target} (t={time.perf_counter()-t0:.0f}s)", flush=True)
            print(f"  DONE [locgc3]: total={stats['pos_locgc3']}", flush=True)

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    (out / "pack_manifest.json").write_text(
        json.dumps({"records": manifest_records}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "positive_total": sum(v for k, v in stats.items() if k.startswith("pos_")),
        "hard_negative_total": sum(v for k, v in stats.items() if k.startswith("hn_")),
        "per_source": dict(sorted(stats.items())),
        "class_boxes": {n: cls_counts.get(n, 0) for n in DETECTION_CLASS_NAMES},
        "total_boxes": sum(cls_counts.values()),
    }
    (out / "acquire_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== TASK 4 ACQUISITION SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
