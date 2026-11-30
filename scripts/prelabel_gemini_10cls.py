"""Offline 10-class waste pseudo-labeler using Gemini 2.5 Flash structured 2D bounding-box detection.

Strictly for OFFLINE dataset preparation (VLM-Assisted Pseudo-Labeling) — never imported by the web app.
Follows docs/ANNOTATION_CONTRACT_10CLS.md:
  - Maps detections exclusively to the 10 canonical classes (src.detection.schema.DETECTION_CLASS_NAMES).
  - Enforces exhaustive labeling on wide-angle street/plaza/sidewalk litter while rejecting hard distractors
    (people, worn clothes/shoes, vehicles, fixed bins, trees, buildings, clean concrete).
  - Reads GEMINI_API_KEY (or GOOGLE_API_KEY) from environment or gitignored `.env.local` / `.env`.
  - Resumable per-image checkpointing (`.meta.json`), rate-limit throttling (`--rpm`), retry/backoff on 429/503,
    deterministic `temperature=0.0` + `thinkingBudget=0`, and visual contact-sheet QA export.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.prelabel_yoloe_10cls import (
    build_contact_sheet,
    draw_overlay,
    filter_and_dedup,
    resolve_input_images,
    write_yolo_txt,
)
from src.detection.schema import DETECTION_CLASS_NAMES

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(DETECTION_CLASS_NAMES)}
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

CONTRACT_PROMPT = """You are a strict 10-class urban waste object-detection annotator.
Detect ALL visible discarded waste items and street garbage piles in this image and return a JSON array of objects with fields:
- "label": strictly one of ["battery", "biological", "cardboard", "clothes", "glass", "metal", "paper", "plastic", "shoes", "trash"]
- "box_2d": [ymin, xmin, ymax, xmax] as integers in range 0..1000 (normalized to 1000x1000)
- "confidence": float in 0.5..1.0 reflecting visual certainty

STRICT 10-CLASS CONTRACT:
- battery: discarded AA/AAA/9V/phone/car batteries.
- biological: discarded food scraps, fruit peels, rotten produce, organic kitchen waste in litter. NEVER living plants, grass, trees, or fresh meals on plates.
- cardboard: cardboard boxes (intact or flattened), brown shipping cartons, egg cartons, milk cartons.
- clothes: discarded clothing, rags, fabric scraps lying on ground/in garbage. NEVER clothes worn by people.
- glass: discarded glass bottles, jars, broken glass. NEVER clear PET plastic bottles (those are plastic), car headlights, or windows.
- metal: aluminum soda/beer cans, tin cans, scrap metal, aerosol cans, foil balls. NEVER vehicles, poles, manhole covers, or fixed municipal bins.
- paper: crumpled paper, newspaper litter, flyers, paper cups, tissue paper, thin paper bags. NEVER signs, posters, or books on shelves.
- plastic: PET plastic bottles, plastic cups, styrofoam food boxes, plastic wrappers, plastic grocery bags (white/blue/red/clear), plastic tarps/sheeting, woven plastic sacks, plastic containers.
- shoes: discarded shoes, sneakers, sandals, flip-flops lying on ground/in garbage. NEVER shoes worn by people.
- trash: tied/sealed black or opaque garbage bags, dense inseparable mixed garbage piles/heaps/mounds on streets/sidewalks/stairs, disposable face masks, cigarette butts, multi-layer snack pouches, diapers, miscellaneous mixed litter clusters.

WIDE-ANGLE STREET LITTER RULES (CRITICAL):
1. Label distinct foreground waste items (>= 1.5% of image side) with tight bounding boxes around each visible item (bottles, cans, bags, wrappers, cups, cardboard boxes, white plastic tarps/bags).
2. EXHAUSTIVE PILE RULE: NEVER leave a dense heap of mixed street trash or sealed garbage bags unlabeled. Wrap inseparable mixed litter mounds as "trash" (distinct foreground items may overlap the edge of a "trash" pile box).
3. HARD DISTRACTOR EXCLUSION: NEVER label people, vehicles, motorcycles, bicycles, backpacks, fixed public trash cans/dumpsters (label ONLY overflowing trash spilling outside/visible in the opening), buildings, stairs, clean pavement, trees, or animals.
4. Return tight boxes (<= 5% background margin), no duplicate boxes on the same object, and at most 35 boxes (prioritize the clearest & largest waste items/piles). If no waste is visible, return [].
"""

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "label": {
                "type": "STRING",
                "enum": list(DETECTION_CLASS_NAMES),
            },
            "box_2d": {
                "type": "ARRAY",
                "items": {"type": "INTEGER"},
                "minItems": 4,
                "maxItems": 4,
            },
            "confidence": {
                "type": "NUMBER",
            },
        },
        "required": ["label", "box_2d"],
    },
}


def load_gemini_api_key(repo_root: Path = REPO) -> str:
    """Resolve GEMINI_API_KEY / GOOGLE_API_KEY from environment or gitignored .env.local / .env."""
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val

    for env_file in (repo_root / ".env.local", repo_root / ".env"):
        if not env_file.is_file():
            continue
        for raw_line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                val = v.strip().strip('"').strip("'").strip()
                if val:
                    return val
    return ""


def encode_image_jpeg_b64(rgb: Image.Image, max_side: int = 1024, quality: int = 85) -> str:
    im = rgb.copy()
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_gemini_detections(
    raw_text: str,
    width: int,
    height: int,
    *,
    ox: int = 0,
    oy: int = 0,
    min_px: int = 12,
    max_area_ratio: float = 0.94,
) -> list[tuple[int | None, float, tuple[float, float, float, float], str]]:
    """Parse Gemini JSON response into pixel-space tuples compatible with filter_and_dedup()."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # Salvage leading JSON array if trailing text exists
        m = re.search(r"\[.*\]", text, flags=re.DOTALL)
        if not m:
            return []
        try:
            payload = json.loads(m.group(0))
        except json.JSONDecodeError:
            return []

    if not isinstance(payload, list):
        return []

    parsed: list[tuple[int | None, float, tuple[float, float, float, float], str]] = []
    img_area = float(max(1, width * height))
    for item in payload:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip().lower()
        if label not in CLASS_TO_IDX:
            continue
        coords = item.get("box_2d")
        if not isinstance(coords, list) or len(coords) != 4:
            continue
        try:
            ymin, xmin, ymax, xmax = (float(c) for c in coords)
        except (TypeError, ValueError):
            continue
        # Clamp to Gemini 0..1000 coordinate frame
        ymin = max(0.0, min(1000.0, ymin))
        xmin = max(0.0, min(1000.0, xmin))
        ymax = max(0.0, min(1000.0, ymax))
        xmax = max(0.0, min(1000.0, xmax))
        if xmax <= xmin or ymax <= ymin:
            continue

        x1 = (xmin / 1000.0) * width
        y1 = (ymin / 1000.0) * height
        x2 = (xmax / 1000.0) * width
        y2 = (ymax / 1000.0) * height
        if (x2 - x1) < min_px or (y2 - y1) < min_px:
            continue
        area_ratio = ((x2 - x1) * (y2 - y1)) / img_area
        if area_ratio > max_area_ratio and label != "trash":
            continue

        conf_raw = item.get("confidence", 0.80)
        try:
            conf = float(conf_raw)
        except (TypeError, ValueError):
            conf = 0.80
        conf = max(0.10, min(1.0, conf))

        parsed.append(
            (
                CLASS_TO_IDX[label],
                conf,
                (x1 + ox, y1 + oy, x2 + ox, y2 + oy),
                f"gemini:{label}",
            )
        )
    return parsed


class RateLimiter:
    """Simple thread-safe minimum-interval rate limiter for API calls."""

    def __init__(self, rpm: float) -> None:
        self.min_interval = (60.0 / rpm) if rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_s = self._next_allowed - now
                self._next_allowed += self.min_interval
            else:
                sleep_s = 0.0
                self._next_allowed = now + self.min_interval
        if sleep_s > 0:
            time.sleep(sleep_s)


def _thinking_config_for_model(model: str) -> dict[str, Any] | None:
    m = model.lower()
    if "2.5" in m:
        return {"thinkingBudget": 0}
    if "gemini-3-flash" in m or "gemini-3.1-flash-lite" in m:
        return {"thinkingLevel": "MINIMAL"}
    if "gemini-3.8-flash" in m or "gemini-3.7-flash" in m or "gemini-3.6-flash" in m:
        return {"thinkingLevel": "LOW"}
    return None


def call_gemini_detect(
    api_key: str,
    rgb: Image.Image,
    *,
    model: str = "gemini-3-flash-preview",
    max_side: int = 1024,
    timeout_s: float = 60.0,
    max_retries: int = 5,
    limiter: RateLimiter | None = None,
) -> tuple[str, dict[str, int]]:
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    b64 = encode_image_jpeg_b64(rgb, max_side=max_side)
    body: dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": CONTRACT_PROMPT},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 4096,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }
    tcfg = _thinking_config_for_model(model)
    if tcfg is not None:
        body["generationConfig"]["thinkingConfig"] = tcfg

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    last_err = ""
    for attempt in range(max_retries):
        if limiter is not None:
            limiter.wait()
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=timeout_s)
        except requests.RequestException as exc:
            last_err = f"network_error: {exc}"
            time.sleep(min(30.0, 2.0 ** (attempt + 1)))
            continue

        if resp.status_code == 200:
            data = resp.json()
            candidates = data.get("candidates") or []
            text = ""
            if candidates:
                parts = candidates[0].get("content", {}).get("parts") or []
                text = "".join(str(p.get("text", "")) for p in parts)
            usage = data.get("usageMetadata") or {}
            tokens = {
                "prompt": int(usage.get("promptTokenCount", 0)),
                "output": int(usage.get("candidatesTokenCount", 0)),
                "total": int(usage.get("totalTokenCount", 0)),
            }
            return text, tokens

        if resp.status_code in (429, 500, 502, 503, 504):
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else min(45.0, 3.0 * (2 ** attempt))
            last_err = f"HTTP {resp.status_code}: {resp.text[:220]}"
            time.sleep(wait_s)
            continue

        # Non-retryable client error (e.g. 400 invalid key / 403 permission)
        raise RuntimeError(f"Gemini API error HTTP {resp.status_code}: {resp.text[:300]}")

    raise RuntimeError(f"Gemini API failed after {max_retries} retries: {last_err}")


def verify_api_key(api_key: str, model: str) -> tuple[bool, str]:
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": "Reply with OK"}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 16},
    }
    tcfg = _thinking_config_for_model(model)
    if tcfg is not None:
        body["generationConfig"]["thinkingConfig"] = tcfg
    try:
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            json=body,
            timeout=20,
        )
        if resp.status_code == 200:
            return True, "OK"
        return False, f"HTTP {resp.status_code}: {resp.text[:240]}"
    except requests.RequestException as exc:
        return False, str(exc)


def run_gemini_on_image(
    api_key: str,
    rgb: Image.Image,
    *,
    model: str = "gemini-3-flash-preview",
    max_side: int = 1024,
    enable_tile: bool = False,
    limiter: RateLimiter | None = None,
) -> tuple[list[tuple[int, float, tuple[float, float, float, float], str]], dict[str, int]]:
    w, h = rgb.size
    raw: list[tuple[int | None, float, tuple[float, float, float, float], str]] = []
    tot_tokens = Counter()

    txt, tok = call_gemini_detect(api_key, rgb, model=model, max_side=max_side, limiter=limiter)
    tot_tokens.update(tok)
    raw.extend(parse_gemini_detections(txt, w, h, ox=0, oy=0))

    if enable_tile and max(w, h) >= 500:
        tw = int(round(w * 0.625))
        th = int(round(h * 0.625))
        for y0 in (0, max(0, h - th)):
            for x0 in (0, max(0, w - tw)):
                crop = rgb.crop((x0, y0, min(w, x0 + tw), min(h, y0 + th)))
                if crop.width >= 160 and crop.height >= 160:
                    ctxt, ctok = call_gemini_detect(
                        api_key, crop, model=model, max_side=max_side, limiter=limiter
                    )
                    tot_tokens.update(ctok)
                    raw.extend(parse_gemini_detections(ctxt, crop.width, crop.height, ox=x0, oy=y0))

    cleaned = filter_and_dedup(raw, w, h, same_class_iou=0.55, cross_class_iou=0.72, min_px=12)
    return cleaned, dict(tot_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline 10-class waste pseudo-labeler using Gemini 2.5 Flash.")
    parser.add_argument("--input", type=Path, nargs="+", help="Image file(s) or directory(s)")
    parser.add_argument("--out-dir", type=Path, help="Output directory for labels/, overlays/, meta/")
    parser.add_argument("--model", type=str, default="gemini-3-flash-preview")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--tile", action="store_true", help="Also query 2x2 overlapping tiles (5x API calls/img)")
    parser.add_argument("--rpm", type=float, default=14.0, help="Max requests per minute (default 14 for free tier)")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent worker threads")
    parser.add_argument("--limit", type=int, default=0, help="Optional max images (0 = all)")
    parser.add_argument("--overwrite", action="store_true", help="Re-label images even if already completed")
    parser.add_argument("--no-overlays", action="store_true")
    parser.add_argument("--verify-key", action="store_true", help="Verify GEMINI_API_KEY connectivity and exit")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs & config without calling API")
    args = parser.parse_args()

    api_key = load_gemini_api_key()
    if args.verify_key:
        if not api_key:
            raise SystemExit("ERROR: GEMINI_API_KEY not found in environment or .env.local")
        ok, msg = verify_api_key(api_key, args.model)
        print(f"API key check ({args.model}): {'PASS' if ok else 'FAIL'} — {msg}", flush=True)
        raise SystemExit(0 if ok else 1)

    if not args.input or not args.out_dir:
        raise SystemExit("ERROR: --input and --out-dir are required unless --verify-key is set.")

    images = resolve_input_images(args.input, args.limit)
    if not images:
        raise SystemExit("No input images found.")

    if args.dry_run:
        print(
            f"DRY-RUN OK: {len(images)} images resolved | model={args.model} | "
            f"key_present={bool(api_key)} | rpm={args.rpm} | workers={args.workers} | tile={args.tile}",
            flush=True,
        )
        return

    if not api_key:
        raise SystemExit(
            "ERROR: GEMINI_API_KEY not set. Add `GEMINI_API_KEY=...` to D:\\CNTT-KLCN155-waste-detection\\.env.local"
        )

    lbl_dir = args.out_dir / "labels"
    ov_dir = args.out_dir / "overlays"
    meta_dir = args.out_dir / "meta"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_overlays:
        ov_dir.mkdir(parents=True, exist_ok=True)

    limiter = RateLimiter(args.rpm)
    t0 = time.perf_counter()
    lock = threading.Lock()
    done_count = 0
    errors: list[dict] = []

    def _process_one(img_path: Path) -> dict:
        nonlocal done_count
        meta_path = meta_dir / f"{img_path.stem}.json"
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        ov_path = ov_dir / f"{img_path.stem}.jpg"

        if not args.overwrite and meta_path.is_file() and lbl_path.is_file():
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            with lock:
                done_count += 1
            return cached

        with Image.open(img_path) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
        w, h = rgb.size
        t_img = time.perf_counter()
        dets, tokens = run_gemini_on_image(
            api_key,
            rgb,
            model=args.model,
            max_side=args.max_side,
            enable_tile=args.tile,
            limiter=limiter,
        )
        ms = (time.perf_counter() - t_img) * 1000.0
        write_yolo_txt(lbl_path, dets, w, h)
        if not args.no_overlays:
            draw_overlay(rgb, dets).save(ov_path, quality=86)

        rec = {
            "file": img_path.name,
            "size": [w, h],
            "num_boxes": len(dets),
            "ms": round(ms, 1),
            "classes": dict(Counter(DETECTION_CLASS_NAMES[d[0]] for d in dets)),
            "tokens": tokens,
        }
        meta_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        with lock:
            done_count += 1
            cls_str = ", ".join(f"{k}:{v}" for k, v in rec["classes"].items())
            print(
                f"[{done_count:03d}/{len(images):03d}] {img_path.name} ({w}x{h}) -> "
                f"{len(dets)} boxes ({ms:.0f}ms, tok={tokens.get('total', 0)}) | {cls_str}",
                flush=True,
            )
        return rec

    per_image: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {pool.submit(_process_one, p): p for p in images}
        for fut in concurrent.futures.as_completed(future_map):
            p = future_map[fut]
            try:
                per_image.append(fut.result())
            except Exception as exc:
                err = {"file": p.name, "error": str(exc)}
                errors.append(err)
                print(f"  [ERROR] {p.name}: {exc}", flush=True)

    per_image.sort(key=lambda r: r["file"])
    cls_counts = Counter()
    zero_imgs: list[str] = []
    tot_tokens = Counter()
    for r in per_image:
        if r["num_boxes"] == 0:
            zero_imgs.append(r["file"])
        cls_counts.update(r["classes"])
        tot_tokens.update(r.get("tokens", {}))

    sheets: list[str] = []
    if not args.no_overlays:
        ov_files = sorted(ov_dir.glob("*.jpg"))
        for idx in range(0, min(len(ov_files), 72), 24):
            sp = args.out_dir / f"contact_sheet_labeled_{idx // 24 + 1:02d}.jpg"
            build_contact_sheet(ov_files[idx : idx + 24], sp)
            sheets.append(str(sp))

    elapsed_s = round(time.perf_counter() - t0, 1)
    summary = {
        "teacher": f"gemini:{args.model}",
        "max_side": args.max_side,
        "tile": args.tile,
        "num_requested": len(images),
        "num_completed": len(per_image),
        "num_errors": len(errors),
        "total_boxes": sum(cls_counts.values()),
        "avg_boxes_per_image": round(sum(cls_counts.values()) / max(1, len(per_image)), 2),
        "zero_box_images": zero_imgs,
        "class_counts": dict(sorted(cls_counts.items())),
        "tokens": dict(tot_tokens),
        "elapsed_s": elapsed_s,
        "contact_sheets": sheets,
        "errors": errors,
    }
    (args.out_dir / "gemini_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== GEMINI OFFLINE PRELABEL SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "zero_box_images"}, ensure_ascii=False, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
