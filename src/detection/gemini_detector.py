"""Transparent Gemini VLM detector & Local-WBF + Gemini Hybrid detector (10 canonical waste classes).

External API usage is strictly opt-in and transparently labeled in the UI.
API keys are loaded exclusively from environment variables (`GEMINI_API_KEY` / `GOOGLE_API_KEY`)
or gitignored `.env.local` / `.env` files — never hardcoded in source code.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import io
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import requests
from PIL import Image, ImageDraw
from requests.adapters import HTTPAdapter

from src.detection.coordinates import ensure_exif_orientation, padded_crop_box
from src.detection.fusion import (
    Detector,
    box_containment,
    box_iou,
    class_wise_nms,
    fuse_consensus_detections,
    suppress_cluster_boxes,
    suppress_coincident_cross_class,
    suppress_nested_same_class,
)
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.types import BoundingBox, Detection, DetectionResult

REPO_ROOT = Path(__file__).resolve().parents[2]
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(DETECTION_CLASS_NAMES)}
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite-preview",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
)
BOX_CACHE_VERSION = "v2"

_HTTP_SESSION = requests.Session()
_HTTP_ADAPTER = HTTPAdapter(pool_connections=8, pool_maxsize=16)
_HTTP_SESSION.mount("https://", _HTTP_ADAPTER)
_HTTP_SESSION.mount("http://", _HTTP_ADAPTER)

_CACHE_LOCK = threading.Lock()
_RESPONSE_CACHE: OrderedDict[tuple[str, str, str], str] = OrderedDict()
_MAX_CACHE_ENTRIES = 128
_BOX_CLASS_CACHE: OrderedDict[tuple[str, str, int, int, int, int], str] = OrderedDict()
_MAX_BOX_CACHE_ENTRIES = 512
OFFLINE_CACHE_PATH = REPO_ROOT / "outputs" / "gemini_offline_cache.json"
_DISK_CACHE_LOADED_FOR: Path | None = None

_COOLDOWN_LOCK = threading.Lock()
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
_NETWORK_OFFLINE_UNTIL: float = 0.0

GEMINI_WASTE_PROMPT = (
    "Detect all visible discarded waste items in 10 classes: "
    "battery (AA/AAA/9V/button/phone/car batteries ONLY), "
    "biological (food scraps/fruit & veg peels/rotten produce, NOT living plants/grass/trees), "
    "cardboard (thick brown/kraft corrugated boxes, flattened shipping cardboard, cereal/milk/egg cartons, NOT thin paper), "
    "clothes (discarded garments/towels/rags, NOT worn by people), "
    "glass (rigid thick glass beer/wine/sauce bottles, jars, broken glass, NOT thin ribbed PET plastic), "
    "metal (aluminum/tin cans, foil, metal lids, scrap metal, NOT fixed bins/vehicles), "
    "paper (thin paper sheets/newspapers/paper cups/tissue/paper bags, NOT thick corrugated cartons or signs), "
    "plastic (thin PET bottles/HDPE pump or detergent jugs/plastic cups/styrofoam/wrappers/plastic bags/tarps), "
    "shoes (discarded shoes/sneakers/sandals, NOT worn by people), "
    "trash (ONLY dark garbage bags/inseparable mixed litter piles/masks/cigarette butts/diapers; NEVER dump single-material items into trash). "
    "Green/brown glass beer bottles are glass, NOT battery or metal. "
    "Exclude people, vehicles, fixed public bins, buildings, clean ground. "
    "Return JSON array of {label, box_2d:[ymin,xmin,ymax,xmax] 0..1000, confidence:0.5..0.99}. "
    "Max 22 clearest items. [] if clean."
)

GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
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
        "required": ["label", "box_2d", "confidence"],
    },
}

GEMINI_CLASSIFY_PROMPT = (
    "Classify the primary household waste item into 10 classes: "
    "[battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes, trash]. "
    "Return JSON {top_predictions:[{label, probability}]} with top 3 classes descending (PET/bags/styrofoam->plastic, "
    "glass bottles->glass, cartons->cardboard, paper/tissue/cups->paper, cans->metal, food scraps->biological, "
    "discarded clothes/shoes, batteries, mixed/black bags/other->trash)."
)

GEMINI_CLASSIFY_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "top_predictions": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "label": {"type": "STRING", "enum": list(DETECTION_CLASS_NAMES)},
                    "probability": {"type": "NUMBER"},
                },
                "required": ["label", "probability"],
            },
        }
    },
    "required": ["top_predictions"],
}

GEMINI_BOX_CLASSIFY_PROMPT = (
    "Classify each of the {count} numbered bounding boxes (#0..#{last_id}) into strictly ONE of 10 waste classes.\n"
    "Image 1 is the FULL SCENE with numbered boxes (#0..#{last_id}) drawn directly on each target.\n"
    "Image 2 is a high-resolution crop grid showing each exact box (#0..#{last_id}) up close.\n"
    "Inspect BOTH Image 1 (exact scene location & scale) and Image 2 (material texture) for every ID.\n"
    "CRITICAL MATERIAL RULES:\n"
    "1. battery: AA/AAA/9V/button/cylindrical/lithium/phone/car batteries ONLY.\n"
    "2. biological: food scraps, fruit/veg peels, leftover food, eggshells, rotten produce, organic matter.\n"
    "3. cardboard: THICK brown/kraft corrugated boxes, shipping cartons, cardboard rolls/tubes, rigid thick product cartons "
    "(cereal/milk/shoe/egg boxes). Even flattened brown corrugated sheets or folded brown shipping boxes are CARDBOARD, NOT paper.\n"
    "4. paper: THIN flexible paper sheets, white/printed office paper, newspapers, magazines, receipts, paper cups, tissue/napkins, thin paper bags.\n"
    "5. clothes: discarded garments, shirts, pants, sweaters, socks, towels, cloth rags, fabric items.\n"
    "6. glass: RIGID thick shiny glass bottles (clear, green, brown beer/wine/sauce/liquor bottles), glass jars, drinking glasses, broken glass. "
    "Rigid smooth/heavy glass necks/bases are GLASS, NOT plastic, metal, or battery.\n"
    "7. metal: aluminum/tin beverage or food cans, aerosol cans, foil, metal caps/lids, cutlery, scrap metal.\n"
    "8. plastic: thin clear/colored PET water/soda bottles (horizontal ribs/plastic screw caps), HDPE jugs/detergent/pump bottles, "
    "plastic cups, styrofoam, plastic bags/wrappers/films, plastic tubs/containers.\n"
    "9. shoes: discarded shoes, sneakers, sandals, slippers, boots.\n"
    "10. trash: ONLY black/dark garbage bags, inseparable mixed-litter piles, dirty diapers, face masks, cigarette butts, "
    "or unidentifiable non-recyclable composite waste. NEVER dump a clear single-material item into trash.\n"
    "Return JSON array of {{id, label}} for every ID 0..{last_id}."
)

GEMINI_BOX_CLASSIFY_SCHEMA: dict[str, Any] = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "INTEGER"},
            "label": {"type": "STRING", "enum": list(DETECTION_CLASS_NAMES)},
        },
        "required": ["id", "label"],
    },
}


def load_gemini_api_key(repo_root: Path | None = None) -> str:
    """Resolve GEMINI_API_KEY / GOOGLE_API_KEY from environment or gitignored .env.local / .env."""
    root = REPO_ROOT if repo_root is None else repo_root
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    for env_file in (root / ".env.local", root / ".env"):
        if not env_file.is_file():
            continue
        for raw_line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                val = v.strip().strip('"').strip("'").strip()
                if val:
                    return val
    return ""


def thinking_config_for_model(
    model: str, *, box_classification: bool = False
) -> dict[str, Any] | None:
    m = model.lower()
    if "2.5" in m:
        return {"thinkingBudget": 0}
    if box_classification and ("3.5-flash-lite" in m or "flash-lite-latest" in m):
        return {"thinkingLevel": "LOW"}
    if "flash-lite" in m or "gemini-3-flash" in m:
        return {"thinkingLevel": "MINIMAL"}
    if any(tag in m for tag in ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash")):
        return {"thinkingLevel": "LOW"}
    return None


def clear_model_cooldowns() -> None:
    """Reset per-model temporary cooldown and offline network circuit-breaker state."""
    global _NETWORK_OFFLINE_UNTIL
    with _COOLDOWN_LOCK:
        _MODEL_COOLDOWN_UNTIL.clear()
        _NETWORK_OFFLINE_UNTIL = 0.0


def _is_network_marked_offline() -> bool:
    with _COOLDOWN_LOCK:
        return time.monotonic() < _NETWORK_OFFLINE_UNTIL


def _mark_network_offline(seconds: float = 15.0) -> None:
    global _NETWORK_OFFLINE_UNTIL
    if seconds <= 0.0:
        return
    with _COOLDOWN_LOCK:
        _NETWORK_OFFLINE_UNTIL = max(_NETWORK_OFFLINE_UNTIL, time.monotonic() + seconds)


def _mark_network_online() -> None:
    global _NETWORK_OFFLINE_UNTIL
    with _COOLDOWN_LOCK:
        _NETWORK_OFFLINE_UNTIL = 0.0


def _is_model_cooled_down(model_name: str) -> bool:
    now = time.monotonic()
    with _COOLDOWN_LOCK:
        until = _MODEL_COOLDOWN_UNTIL.get(model_name, 0.0)
        if until <= now:
            _MODEL_COOLDOWN_UNTIL.pop(model_name, None)
            return False
        return True


def _mark_model_cooldown(model_name: str, seconds: float) -> None:
    if seconds <= 0.0:
        return
    with _COOLDOWN_LOCK:
        _MODEL_COOLDOWN_UNTIL[model_name] = max(
            _MODEL_COOLDOWN_UNTIL.get(model_name, 0.0),
            time.monotonic() + seconds,
        )


def encode_image_jpeg_b64(rgb: Image.Image, max_side: int = 640, quality: int = 72) -> str:
    im = rgb.copy()
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _ensure_disk_cache_loaded_locked() -> None:
    global _DISK_CACHE_LOADED_FOR
    path = OFFLINE_CACHE_PATH
    if _DISK_CACHE_LOADED_FOR == path:
        return
    _DISK_CACHE_LOADED_FOR = path
    if not path.is_file():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(payload, dict):
        return
    resp_map = payload.get("responses")
    if isinstance(resp_map, dict):
        for raw_key, raw_val in resp_map.items():
            if not isinstance(raw_key, str) or not isinstance(raw_val, str):
                continue
            parts = raw_key.split("|", 2)
            if len(parts) == 3:
                k = (parts[0], parts[1], parts[2])
                if k not in _RESPONSE_CACHE:
                    _RESPONSE_CACHE[k] = raw_val
        while len(_RESPONSE_CACHE) > _MAX_CACHE_ENTRIES:
            _RESPONSE_CACHE.popitem(last=False)
    box_map = payload.get("boxes")
    if isinstance(box_map, dict):
        for raw_key, label in box_map.items():
            if not isinstance(raw_key, str) or not isinstance(label, str) or label not in CLASS_TO_IDX:
                continue
            parts = raw_key.split("|")
            if len(parts) == 6:
                try:
                    k = (parts[0], parts[1], int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]))
                except ValueError:
                    continue
                if k not in _BOX_CLASS_CACHE:
                    _BOX_CLASS_CACHE[k] = label
        while len(_BOX_CLASS_CACHE) > _MAX_BOX_CACHE_ENTRIES:
            _BOX_CLASS_CACHE.popitem(last=False)


def _persist_disk_cache_locked() -> None:
    path = OFFLINE_CACHE_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "responses": {"|".join(k): v for k, v in _RESPONSE_CACHE.items()},
            "boxes": {
                f"{k[0]}|{k[1]}|{k[2]}|{k[3]}|{k[4]}|{k[5]}": v
                for k, v in _BOX_CLASS_CACHE.items()
            },
        }
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError:
        pass


def _cache_get(cache_key: tuple[str, str, str]) -> str | None:
    with _CACHE_LOCK:
        _ensure_disk_cache_loaded_locked()
        val = _RESPONSE_CACHE.get(cache_key)
        if val is not None:
            _RESPONSE_CACHE.move_to_end(cache_key)
        return val


def _cache_set(cache_key: tuple[str, str, str], value: str) -> None:
    with _CACHE_LOCK:
        _ensure_disk_cache_loaded_locked()
        _RESPONSE_CACHE[cache_key] = value
        _RESPONSE_CACHE.move_to_end(cache_key)
        while len(_RESPONSE_CACHE) > _MAX_CACHE_ENTRIES:
            _RESPONSE_CACHE.popitem(last=False)
        _persist_disk_cache_locked()


def clear_box_class_cache(*, clear_disk: bool = True) -> None:
    """Clear the per-box Gemini class label cache (in-memory, and optionally on disk)."""
    global _DISK_CACHE_LOADED_FOR
    with _CACHE_LOCK:
        _BOX_CLASS_CACHE.clear()
        _DISK_CACHE_LOADED_FOR = None
        if clear_disk:
            try:
                if OFFLINE_CACHE_PATH.is_file():
                    payload = json.loads(OFFLINE_CACHE_PATH.read_text(encoding="utf-8"))
                    if isinstance(payload, dict):
                        payload["boxes"] = {}
                        OFFLINE_CACHE_PATH.write_text(
                            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                        )
            except (OSError, ValueError):
                pass


def _box_cache_get(key: tuple[str, str, int, int, int, int]) -> str | None:
    with _CACHE_LOCK:
        _ensure_disk_cache_loaded_locked()
        val = _BOX_CLASS_CACHE.get(key)
        if val is not None:
            _BOX_CLASS_CACHE.move_to_end(key)
        return val


def _box_cache_set(key: tuple[str, str, int, int, int, int], label: str) -> None:
    with _CACHE_LOCK:
        _ensure_disk_cache_loaded_locked()
        _BOX_CLASS_CACHE[key] = label
        _BOX_CLASS_CACHE.move_to_end(key)
        while len(_BOX_CLASS_CACHE) > _MAX_BOX_CACHE_ENTRIES:
            _BOX_CLASS_CACHE.popitem(last=False)
        _persist_disk_cache_locked()


def draw_numbered_boxes_overlay(
    image: Image.Image,
    boxes: Sequence[BoundingBox],
    *,
    max_side: int = 768,
) -> Image.Image:
    """Draw high-contrast Set-of-Mark numbered boxes (#0, #1, ...) onto the scene context image."""
    im = image.copy()
    scale = 1.0
    if max(im.size) > max_side:
        scale = max_side / float(max(im.size))
        im = im.resize(
            (max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    draw = ImageDraw.Draw(im)
    palette = (
        (255, 50, 50),
        (0, 210, 255),
        (255, 220, 0),
        (50, 235, 90),
        (255, 110, 220),
        (255, 145, 0),
        (170, 120, 255),
        (0, 235, 175),
    )
    for idx, box in enumerate(boxes):
        x1 = int(round(box.x1 * scale))
        y1 = int(round(box.y1 * scale))
        x2 = int(round(box.x2 * scale))
        y2 = int(round(box.y2 * scale))
        color = palette[idx % len(palette)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        tag = f"#{idx}"
        tw = 7 * len(tag) + 6
        th = 14
        ty = max(0, y1 - th)
        draw.rectangle(
            (x1, ty, min(im.width - 1, x1 + tw), min(im.height - 1, ty + th)),
            fill=color,
        )
        draw.text((x1 + 3, ty + 2), tag, fill=(0, 0, 0))
    return im


def build_numbered_crop_grid(
    image: Image.Image,
    boxes: Sequence[BoundingBox],
    *,
    cell_size: int = 192,
    pad_ratio: float = 0.16,
) -> Image.Image:
    """Arrange padded bounding-box crops into a numbered contact sheet (#0, #1, ...) for single-call VLM classification."""
    n = len(boxes)
    cols = min(4, max(1, math.ceil(math.sqrt(n))))
    rows = max(1, math.ceil(n / cols))
    header_h = 24
    grid = Image.new("RGB", (cols * cell_size, rows * (cell_size + header_h)), (242, 242, 242))
    draw = ImageDraw.Draw(grid)
    for idx, box in enumerate(boxes):
        r, c = divmod(idx, cols)
        x0 = c * cell_size
        y0 = r * (cell_size + header_h)
        draw.rectangle((x0, y0, x0 + cell_size - 1, y0 + header_h - 1), fill=(20, 40, 80))
        draw.text((x0 + 8, y0 + 6), f"#{idx}", fill=(255, 255, 255))
        crop_coords = padded_crop_box(box, image.width, image.height, pad_ratio)
        if crop_coords is not None:
            crop = image.crop(crop_coords)
            crop.thumbnail((cell_size - 6, cell_size - 6), Image.Resampling.LANCZOS)
            ox = x0 + (cell_size - crop.width) // 2
            oy = y0 + header_h + (cell_size - crop.height) // 2
            grid.paste(crop, (ox, oy))
        draw.rectangle(
            (x0, y0, x0 + cell_size - 1, y0 + header_h + cell_size - 1),
            outline=(140, 140, 140),
            width=2,
        )
    return grid


def reclassify_boxes_offline(
    prepared: Image.Image,
    detections: Sequence[Detection],
    indices: Sequence[int],
    offline_classifier: Any | None,
    *,
    pad_ratios: tuple[float, ...] = (0.06, 0.20),
    use_hflip: bool = True,
    min_cond_prob: float = 0.42,
    weak_det_override_conf: float = 0.50,
    weak_min_cond_prob: float = 0.30,
) -> dict[int, str]:
    """Offline box class refinement via conditional 10-class waste probabilities + multi-scale TTA.

    Normalizes probabilities conditionally across the 10 canonical waste classes so any 11th
    `background_not_waste` output in local models never suppresses valid waste class overrides.
    """
    if offline_classifier is None or not indices:
        return {}
    raw_names = [str(n).strip().lower() for n in getattr(offline_classifier, "class_names", ())]
    waste_slots = [
        (col_idx, CLASS_TO_IDX[name]) for col_idx, name in enumerate(raw_names) if name in CLASS_TO_IDX
    ]
    if not waste_slots:
        return {}

    pads = tuple(pad_ratios) if pad_ratios else (0.14,)
    flips = (False, True) if use_hflip else (False,)
    valid_indices: list[int] = []
    view_crops: list[Image.Image] = []
    views_per_box = len(pads) * len(flips)

    for idx in indices:
        box = detections[idx].box
        box_views: list[Image.Image] = []
        for pad in pads:
            cb = padded_crop_box(box, prepared.width, prepared.height, pad)
            if cb is None:
                continue
            crop = prepared.crop(cb)
            for flip in flips:
                box_views.append(
                    crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else crop
                )
        if len(box_views) == views_per_box:
            valid_indices.append(idx)
            view_crops.extend(box_views)
    if not valid_indices:
        return {}

    try:
        probs_all = offline_classifier.predict_proba(view_crops)
    except Exception:
        return {}
    if len(probs_all) != len(view_crops):
        return {}

    refined: dict[int, str] = {}
    num_classes = len(DETECTION_CLASS_NAMES)
    for pos, det_idx in enumerate(valid_indices):
        accum = [0.0] * num_classes
        start = pos * views_per_box
        for view_row in probs_all[start : start + views_per_box]:
            waste_vec = [0.0] * num_classes
            waste_sum = 0.0
            for col_idx, canon_idx in waste_slots:
                if col_idx < len(view_row):
                    val = max(0.0, float(view_row[col_idx]))
                    waste_vec[canon_idx] = val
                    waste_sum += val
            if waste_sum > 1e-6:
                inv = 1.0 / waste_sum
                for c_i in range(num_classes):
                    accum[c_i] += waste_vec[c_i] * inv
        best_c = max(range(num_classes), key=accum.__getitem__)
        best_cond_prob = accum[best_c] / float(views_per_box)
        det_conf = detections[det_idx].confidence
        if best_cond_prob >= min_cond_prob or (
            det_conf < weak_det_override_conf and best_cond_prob >= weak_min_cond_prob
        ):
            refined[det_idx] = DETECTION_CLASS_NAMES[best_c]
    return refined


def parse_gemini_box_labels(raw_text: str) -> dict[int, str]:
    """Parse Gemini [{id, label}] JSON output into a validated {id: canonical_class_id} mapping."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    if not isinstance(payload, list):
        return {}
    mapping: dict[int, str] = {}
    for item in payload:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip().lower()
        if label not in CLASS_TO_IDX:
            continue
        try:
            idx = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if idx >= 0:
            mapping[idx] = label
    return mapping


def _extract_response_text(data: dict[str, Any]) -> str:
    """Extract non-thought text content from a Gemini generateContent response payload."""
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and not p.get("thought"))


def parse_gemini_json_to_detections(
    raw_text: str,
    width: int,
    height: int,
    *,
    confidence_threshold: float = 0.20,
    min_px: int = 10,
    max_area_ratio: float = 0.985,
) -> list[Detection]:
    """Parse Gemini 0..1000 `[ymin, xmin, ymax, xmax]` JSON output into validated Detection objects."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, flags=re.DOTALL)
        if not match:
            return []
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []

    if not isinstance(payload, list):
        return []

    detections: list[Detection] = []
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
        if (((x2 - x1) * (y2 - y1)) / img_area) > max_area_ratio and label != "trash":
            continue

        try:
            conf = float(item.get("confidence", 0.78))
        except (TypeError, ValueError):
            conf = 0.78
        conf = max(0.05, min(1.0, conf))
        if conf < confidence_threshold:
            continue

        clipped = BoundingBox(x1, y1, x2, y2).clip(width, height)
        if clipped is None:
            continue
        cls_idx = CLASS_TO_IDX[label]
        detections.append(Detection(cls_idx, label, conf, clipped))

    detections = class_wise_nms(detections, iou_threshold=0.55)
    detections = suppress_coincident_cross_class(detections, iou_threshold=0.72)
    detections = suppress_cluster_boxes(detections, exempt_classes=("trash",))
    return detections


class GeminiWasteDetector:
    """Transparent external Gemini VLM object detector for 10 canonical waste classes."""

    def __init__(
        self,
        *,
        model: str | None = None,
        fallback_models: tuple[str, ...] | None = None,
        api_key: str | None = None,
        confidence_threshold: float = 0.25,
        max_detections: int = 100,
        max_side: int = 640,
        jpeg_quality: int = 72,
        timeout_s: float = 10.0,
        connect_timeout_s: float = 4.0,
        max_retries: int = 1,
    ) -> None:
        self.model = (
            (model or os.environ.get("GEMINI_DETECTOR_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        )
        raw_fallbacks = FALLBACK_GEMINI_MODELS if fallback_models is None else fallback_models
        candidates: list[str] = [self.model]
        for fb in raw_fallbacks:
            cleaned = str(fb).strip()
            if cleaned and cleaned not in candidates:
                candidates.append(cleaned)
        self.model_candidates: tuple[str, ...] = tuple(candidates)
        self.api_key = (api_key if api_key is not None else load_gemini_api_key()).strip()
        self.confidence_threshold = float(confidence_threshold)
        self.max_detections = int(max_detections)
        self.max_side = int(max_side)
        self.jpeg_quality = int(jpeg_quality)
        self.timeout_s = float(timeout_s)
        self.connect_timeout_s = float(connect_timeout_s)
        self.max_retries = int(max_retries)
        self.last_used_model: str = self.model
        self.last_execution_mode: Literal["online_gemini", "offline_cache", "offline_local"] = "online_gemini"

    def _ordered_candidates(self) -> list[str]:
        active = [m for m in self.model_candidates if not _is_model_cooled_down(m)]
        cooled = [m for m in self.model_candidates if m not in active]
        return active + cooled

    def _call_single_model(
        self,
        model_name: str,
        key: str,
        b64: str,
        *,
        has_fallback: bool,
    ) -> tuple[str | None, str]:
        """Call one Gemini model candidate. Returns (raw_text, '') on success or (None, retryable_err)."""
        url = f"{GEMINI_API_BASE}/{model_name}:generateContent"
        body: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": GEMINI_WASTE_PROMPT},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 1280,
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_RESPONSE_SCHEMA,
            },
        }
        tcfg = thinking_config_for_model(model_name)
        if tcfg is not None:
            body["generationConfig"]["thinkingConfig"] = tcfg

        attempts = 1 if has_fallback else max(1, self.max_retries)
        last_err = ""
        for attempt in range(attempts):
            try:
                resp = _HTTP_SESSION.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": key},
                    json=body,
                    timeout=(self.connect_timeout_s, self.timeout_s),
                )
            except requests.RequestException as exc:
                last_err = f"Lỗi kết nối Gemini API ({model_name}): {exc}"
                _mark_model_cooldown(model_name, 20.0)
                if isinstance(exc, (requests.ConnectionError, requests.ConnectTimeout)):
                    _mark_network_offline(10.0)
                    break
                if has_fallback:
                    break
                if attempt + 1 < attempts:
                    time.sleep(0.4 * (attempt + 1))
                continue

            if resp.status_code == 200:
                _mark_network_online()
                raw_text = _extract_response_text(resp.json())
                return (raw_text if raw_text else "[]"), ""

            if resp.status_code in (404, 429, 500, 502, 503, 504):
                last_err = (
                    f"Gemini API ({model_name}) tạm bận hoặc không khả dụng (HTTP {resp.status_code})."
                )
                cooldown = 300.0 if resp.status_code == 404 else (60.0 if resp.status_code == 429 else 20.0)
                _mark_model_cooldown(model_name, cooldown)
                if resp.status_code in (404, 429) or has_fallback:
                    break
                if attempt + 1 < attempts:
                    time.sleep(0.5 * (attempt + 1))
                continue

            raise RuntimeError(f"Gemini API trả về lỗi HTTP {resp.status_code}: {resp.text[:200]}")

        return None, last_err

    def _call_api(self, rgb: Image.Image) -> str:
        b64 = encode_image_jpeg_b64(rgb, max_side=self.max_side, quality=self.jpeg_quality)
        cache_key = ("detect_v2", self.model, hashlib.sha256(b64.encode("ascii")).hexdigest())
        cached = _cache_get(cache_key)
        if cached is not None:
            self.last_execution_mode = "offline_cache"
            return cached

        key = self.api_key or load_gemini_api_key()
        if not key:
            raise RuntimeError(
                "Chưa cấu hình GEMINI_API_KEY (trong biến môi trường hoặc tệp .env.local)."
            )
        if _is_network_marked_offline():
            raise RuntimeError("Không có kết nối mạng tới Gemini API (đang ở chế độ ngoại tuyến).")

        ordered = self._ordered_candidates()
        last_err = ""
        for idx, candidate in enumerate(ordered):
            has_next = (idx + 1) < len(ordered)
            raw_text, err = self._call_single_model(candidate, key, b64, has_fallback=has_next)
            if raw_text is not None:
                self.last_used_model = candidate
                self.last_execution_mode = "online_gemini"
                _cache_set(cache_key, raw_text)
                return raw_text
            last_err = err or last_err
            if _is_network_marked_offline():
                break

        raise RuntimeError(last_err or "Không thể gọi Gemini API.")

    def prefill_cache(self, images: Sequence[Image.Image], *, max_workers: int = 4) -> None:
        """Warm the shared response cache concurrently for multi-image uploads."""
        prepared = [ensure_exif_orientation(im) for im in images]
        if len(prepared) <= 1:
            return

        def _warm_one(im: Image.Image) -> None:
            try:
                self._call_api(im)
            except Exception:
                # Defer surfacing errors to per-image detect_pil calls so UI reporting stays uniform.
                pass

        workers = max(1, min(int(max_workers), len(prepared)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_warm_one, prepared))

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        prepared = ensure_exif_orientation(image)
        width, height = prepared.size
        started = time.perf_counter()
        raw_text = self._call_api(prepared)
        detections = parse_gemini_json_to_detections(
            raw_text,
            width,
            height,
            confidence_threshold=self.confidence_threshold,
        )[: self.max_detections]
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return DetectionResult(tuple(detections), width, height, elapsed_ms)


def fuse_semantic_gemini_detections(
    local_result: DetectionResult,
    gemini_result: DetectionResult,
    *,
    local_coord_weight: float = 0.25,
    coord_snap_iou: float = 0.50,
    same_class_iou: float = 0.35,
    cross_class_iou: float = 0.30,
    agree_bonus: float = 0.12,
    cross_agree_bonus: float = 0.05,
    unmatched_local_min_conf: float = 0.72,
    unmatched_local_scale: float = 0.80,
    empty_gemini_extra_margin: float = 0.15,
    output_threshold: float = 0.0,
    max_detections: int = 100,
) -> DetectionResult:
    """Gemini-guided semantic verification & fusion for lightweight local detectors (SSDLite / YOLOv8n).

    - Same-class overlap: boosts consensus confidence and refines coordinates when tightly aligned.
    - Cross-class overlap: Gemini arbitrates the semantic class (fixing mislabels like battery/metal on glass),
      while exempting distinct foreground items nested inside a larger `trash` pile box.
    - Unmatched solo Gemini detections: preserved to recover full recall missed by local detectors.
    - Unmatched solo local detections: gated by a profile-specific confidence floor (stricter when Gemini
      reports a clean scene) to suppress local false positives and hard-negative noise.
    """
    width, height = gemini_result.image_width, gemini_result.image_height
    if (local_result.image_width, local_result.image_height) != (width, height):
        raise ValueError("Cannot fuse boxes from different image dimensions")

    started = time.perf_counter()
    g_dets = sorted(gemini_result.detections, key=lambda d: (-d.confidence, d.class_index))
    l_dets = sorted(local_result.detections, key=lambda d: (-d.confidence, d.class_index))
    used_local: set[int] = set()
    fused: list[Detection] = []

    for g in g_dets:
        best_same_idx, best_same_iou = -1, 0.0
        best_cross_idx, best_cross_score = -1, 0.0
        for li, loc in enumerate(l_dets):
            if li in used_local:
                continue
            ov = box_iou(loc.box, g.box)
            ios_l = box_containment(loc.box, g.box)
            ios_g = box_containment(g.box, loc.box)
            if loc.class_index == g.class_index:
                if ov >= same_class_iou and ov > best_same_iou:
                    best_same_iou, best_same_idx = ov, li
            else:
                area_ratio = min(loc.box.area, g.box.area) / max(1.0, max(loc.box.area, g.box.area))
                is_trash_hierarchy = (
                    (g.class_id == "trash" or loc.class_id == "trash") and area_ratio < 0.45
                )
                if not is_trash_hierarchy and (
                    ov >= cross_class_iou or (max(ios_l, ios_g) >= 0.65 and area_ratio >= 0.40)
                ):
                    score_ov = max(ov, 0.5 * max(ios_l, ios_g))
                    if score_ov > best_cross_score:
                        best_cross_score, best_cross_idx = score_ov, li

        if best_same_idx >= 0:
            loc = l_dets[best_same_idx]
            used_local.add(best_same_idx)
            box = g.box
            if local_coord_weight > 0.0 and best_same_iou >= coord_snap_iou:
                lw = local_coord_weight
                gw = 1.0 - lw
                box = (
                    BoundingBox(
                        lw * loc.box.x1 + gw * g.box.x1,
                        lw * loc.box.y1 + gw * g.box.y1,
                        lw * loc.box.x2 + gw * g.box.x2,
                        lw * loc.box.y2 + gw * g.box.y2,
                    ).clip(width, height)
                    or g.box
                )
            conf = min(
                0.99,
                max(g.confidence, loc.confidence) + agree_bonus * min(g.confidence, loc.confidence),
            )
            fused.append(Detection(g.class_index, g.class_id, conf, box))
        elif best_cross_idx >= 0:
            loc = l_dets[best_cross_idx]
            used_local.add(best_cross_idx)
            box = g.box
            if local_coord_weight > 0.0 and box_iou(loc.box, g.box) >= coord_snap_iou:
                lw = local_coord_weight * 0.7
                gw = 1.0 - lw
                box = (
                    BoundingBox(
                        lw * loc.box.x1 + gw * g.box.x1,
                        lw * loc.box.y1 + gw * g.box.y1,
                        lw * loc.box.x2 + gw * g.box.x2,
                        lw * loc.box.y2 + gw * g.box.y2,
                    ).clip(width, height)
                    or g.box
                )
            conf = min(0.98, g.confidence + cross_agree_bonus * loc.confidence)
            fused.append(Detection(g.class_index, g.class_id, conf, box))
        else:
            fused.append(g)

    req_conf = (
        unmatched_local_min_conf
        if g_dets
        else min(0.92, unmatched_local_min_conf + empty_gemini_extra_margin)
    )
    for li, loc in enumerate(l_dets):
        if li in used_local:
            continue
        overlaps_gemini = False
        for g in g_dets:
            ov = box_iou(loc.box, g.box)
            ios_l = box_containment(loc.box, g.box)
            area_ratio = min(loc.box.area, g.box.area) / max(1.0, max(loc.box.area, g.box.area))
            if loc.class_index == g.class_index and (ov >= 0.30 or ios_l >= 0.65):
                overlaps_gemini = True
                break
            is_trash_child = (
                g.class_id == "trash" and loc.class_id != "trash" and area_ratio < 0.45
            )
            if not is_trash_child and (ov >= cross_class_iou or ios_l >= 0.65):
                overlaps_gemini = True
                break
        if overlaps_gemini:
            continue
        if loc.confidence >= req_conf:
            scaled_conf = min(0.99, loc.confidence * unmatched_local_scale)
            if scaled_conf >= output_threshold:
                fused.append(Detection(loc.class_index, loc.class_id, scaled_conf, loc.box))

    fused = [d for d in fused if d.confidence >= output_threshold]
    fused = class_wise_nms(fused, iou_threshold=0.55, max_detections=max_detections)
    fused = suppress_coincident_cross_class(
        fused, iou_threshold=0.68, max_detections=max_detections
    )
    fused = suppress_cluster_boxes(fused, exempt_classes=("trash",))
    fused = suppress_nested_same_class(fused)[:max_detections]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if local_result.inference_ms is not None and gemini_result.inference_ms is not None:
        elapsed_ms += max(local_result.inference_ms, gemini_result.inference_ms)
    return DetectionResult(tuple(fused), width, height, elapsed_ms)


class GeminiHybridDetector:
    """Transparent Hybrid detector: runs local detector in parallel with 1 full-frame Gemini VLM call.

    - Supports `fusion_strategy="consensus"` (for strong local WBF ensembles) and
      `fusion_strategy="semantic"` (for lightweight SSDLite / YOLOv8n detectors where Gemini
      arbitrates class labels and suppresses local misclassifications & background noise).
    - Never runs multiple Gemini calls per image even when SAHI tiling is enabled on the local branch.
    """

    def __init__(
        self,
        local_detector: Detector,
        gemini_detector: GeminiWasteDetector,
        *,
        fusion_strategy: Literal["consensus", "semantic"] = "consensus",
        local_weight: float = 1.00,
        gemini_weight: float = 0.88,
        iou_threshold: float = 0.50,
        single_factor: float = 0.88,
        agree_bonus: float = 0.14,
        local_coord_weight: float = 0.25,
        unmatched_local_min_conf: float = 0.72,
        unmatched_local_scale: float = 0.80,
        cross_class_iou: float = 0.30,
        output_threshold: float = 0.0,
        max_detections: int = 100,
        offline_classifier: Any | None = None,
    ) -> None:
        if fusion_strategy not in ("consensus", "semantic"):
            raise ValueError("fusion_strategy must be 'consensus' or 'semantic'")
        self.local_detector = local_detector
        self.gemini_detector = gemini_detector
        self.detectors = (local_detector,)
        self.fusion_strategy = fusion_strategy
        self.local_weight = local_weight
        self.gemini_weight = gemini_weight
        self.iou_threshold = iou_threshold
        self.single_factor = single_factor
        self.agree_bonus = agree_bonus
        self.local_coord_weight = local_coord_weight
        self.unmatched_local_min_conf = unmatched_local_min_conf
        self.unmatched_local_scale = unmatched_local_scale
        self.cross_class_iou = cross_class_iou
        self.output_threshold = output_threshold
        self.max_detections = max_detections
        self.offline_classifier = offline_classifier
        self.last_execution_mode: Literal["online_gemini", "offline_cache", "offline_local"] = "online_gemini"

    def with_local_detector(self, local_detector: Detector) -> GeminiHybridDetector:
        """Clone hybrid detector configuration with a wrapped local detector (e.g. SAHI TiledDetector)."""
        return GeminiHybridDetector(
            local_detector,
            self.gemini_detector,
            fusion_strategy=self.fusion_strategy,
            local_weight=self.local_weight,
            gemini_weight=self.gemini_weight,
            iou_threshold=self.iou_threshold,
            single_factor=self.single_factor,
            agree_bonus=self.agree_bonus,
            local_coord_weight=self.local_coord_weight,
            unmatched_local_min_conf=self.unmatched_local_min_conf,
            unmatched_local_scale=self.unmatched_local_scale,
            cross_class_iou=self.cross_class_iou,
            output_threshold=self.output_threshold,
            max_detections=self.max_detections,
            offline_classifier=self.offline_classifier,
        )

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        prepared = ensure_exif_orientation(image)
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_local = pool.submit(self.local_detector.detect_pil, prepared)
            f_gemini = pool.submit(self.gemini_detector.detect_pil, prepared)
            local_res = f_local.result()
            # Refine local boxes while Gemini HTTP call is still in-flight (zero extra online latency
            # and ready immediately if Gemini falls back offline).
            if local_res.detections and self.offline_classifier is not None:
                refined = reclassify_boxes_offline(
                    prepared,
                    local_res.detections,
                    list(range(len(local_res.detections))),
                    self.offline_classifier,
                )
                if refined:
                    local_res = DetectionResult(
                        tuple(
                            Detection(CLASS_TO_IDX[refined[i]], refined[i], d.confidence, d.box)
                            if i in refined
                            else d
                            for i, d in enumerate(local_res.detections)
                        ),
                        local_res.image_width,
                        local_res.image_height,
                        local_res.inference_ms,
                    )
            try:
                gemini_res = f_gemini.result()
            except RuntimeError:
                self.last_execution_mode = "offline_local"
                kept = tuple(
                    d for d in local_res.detections if d.confidence >= self.output_threshold
                )[: self.max_detections]
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return DetectionResult(kept, local_res.image_width, local_res.image_height, elapsed_ms)

        self.last_execution_mode = getattr(
            self.gemini_detector, "last_execution_mode", "online_gemini"
        )

        if self.fusion_strategy == "semantic":
            fused = fuse_semantic_gemini_detections(
                local_res,
                gemini_res,
                local_coord_weight=self.local_coord_weight,
                cross_class_iou=self.cross_class_iou,
                agree_bonus=self.agree_bonus,
                unmatched_local_min_conf=self.unmatched_local_min_conf,
                unmatched_local_scale=self.unmatched_local_scale,
                output_threshold=self.output_threshold,
                max_detections=self.max_detections,
            )
        else:
            fused = fuse_consensus_detections(
                (local_res, gemini_res),
                weights=(self.local_weight, self.gemini_weight),
                score_powers=(1.0, 1.0),
                coord_weights=(0.65, 0.35),
                single_factor=self.single_factor,
                agree_bonus=self.agree_bonus,
                iou_threshold=self.iou_threshold,
                confidence_threshold=0.05,
                output_threshold=self.output_threshold,
                max_detections=self.max_detections,
                cluster_exempt_classes=("trash",),
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return DetectionResult(
            fused.detections,
            fused.image_width,
            fused.image_height,
            elapsed_ms,
        )


class GeminiBoxClassifierDetector:
    """Local-box + Gemini class-only re-classifier (Two-Stage VLM classification).

    - Bounding boxes and confidence scores come strictly from `local_detector` (so the UI confidence
      threshold slider, overlapping boxes, and NMS behave natively like the trained local model).
    - Gemini API is invoked ONLY to classify the class labels of the detected local boxes using
      a single full-context + numbered-crop-grid call per uncached batch (zero API call if 0 boxes).
    - Caches classified labels per `(model, image_hash, rounded_box)` so adjusting the confidence
      threshold upward hits cache in 0 ms and lowering it classifies only newly exposed boxes.
    """

    def __init__(
        self,
        local_detector: Detector,
        *,
        model: str | None = None,
        fallback_models: tuple[str, ...] | None = None,
        api_key: str | None = None,
        offline_classifier: Any | None = None,
        offline_min_prob: float = 0.42,
        context_max_side: int = 768,
        grid_max_side: int = 1024,
        cell_size: int = 192,
        pad_ratio: float = 0.16,
        max_boxes_per_call: int = 25,
        timeout_s: float = 12.0,
        connect_timeout_s: float = 4.0,
    ) -> None:
        self.local_detector = local_detector
        self.detectors = (local_detector,)
        self.model = (
            (model or os.environ.get("GEMINI_DETECTOR_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        )
        raw_fallbacks = FALLBACK_GEMINI_MODELS if fallback_models is None else fallback_models
        candidates: list[str] = [self.model]
        for fb in raw_fallbacks:
            cleaned = str(fb).strip()
            if cleaned and cleaned not in candidates:
                candidates.append(cleaned)
        self.model_candidates: tuple[str, ...] = tuple(candidates)
        self.api_key = (api_key if api_key is not None else load_gemini_api_key()).strip()
        self.offline_classifier = offline_classifier
        self.offline_min_prob = float(offline_min_prob)
        self.context_max_side = int(context_max_side)
        self.grid_max_side = int(grid_max_side)
        self.cell_size = int(cell_size)
        self.pad_ratio = float(pad_ratio)
        self.max_boxes_per_call = max(1, int(max_boxes_per_call))
        self.timeout_s = float(timeout_s)
        self.connect_timeout_s = float(connect_timeout_s)
        self.last_used_model: str = self.model
        self.last_execution_mode: Literal["online_gemini", "offline_cache", "offline_local"] = "online_gemini"

    def with_local_detector(self, local_detector: Detector) -> GeminiBoxClassifierDetector:
        """Clone configuration with a wrapped local detector (e.g. SAHI TiledDetector)."""
        return GeminiBoxClassifierDetector(
            local_detector,
            model=self.model,
            fallback_models=self.model_candidates[1:],
            api_key=self.api_key,
            offline_classifier=self.offline_classifier,
            offline_min_prob=self.offline_min_prob,
            context_max_side=self.context_max_side,
            grid_max_side=self.grid_max_side,
            cell_size=self.cell_size,
            pad_ratio=self.pad_ratio,
            max_boxes_per_call=self.max_boxes_per_call,
            timeout_s=self.timeout_s,
            connect_timeout_s=self.connect_timeout_s,
        )

    def _ordered_candidates(self) -> list[str]:
        active = [m for m in self.model_candidates if not _is_model_cooled_down(m)]
        cooled = [m for m in self.model_candidates if m not in active]
        return active + cooled

    def _classify_crop_batch(
        self,
        full_image: Image.Image,
        boxes: Sequence[BoundingBox],
        *,
        context_b64: str | None = None,
    ) -> dict[int, str]:
        if not boxes:
            return {}
        key = self.api_key or load_gemini_api_key()
        if not key:
            raise RuntimeError(
                "Chưa cấu hình GEMINI_API_KEY (trong biến môi trường hoặc tệp .env.local)."
            )
        if _is_network_marked_offline():
            raise RuntimeError("Không có kết nối mạng tới Gemini API (đang ở chế độ ngoại tuyến).")
        som_ctx = draw_numbered_boxes_overlay(
            full_image, boxes, max_side=self.context_max_side
        )
        b64_ctx = encode_image_jpeg_b64(som_ctx, max_side=self.context_max_side, quality=78)
        grid = build_numbered_crop_grid(
            full_image,
            boxes,
            cell_size=self.cell_size,
            pad_ratio=self.pad_ratio,
        )
        b64_grid = encode_image_jpeg_b64(grid, max_side=self.grid_max_side, quality=82)
        prompt = GEMINI_BOX_CLASSIFY_PROMPT.format(
            count=len(boxes), last_id=len(boxes) - 1
        )

        ordered = self._ordered_candidates()
        last_err = ""
        for idx, model_name in enumerate(ordered):
            has_next = (idx + 1) < len(ordered)
            url = f"{GEMINI_API_BASE}/{model_name}:generateContent"
            body: dict[str, Any] = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64_ctx}},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64_grid}},
                        ],
                    }
                ],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": 768,
                    "responseMimeType": "application/json",
                    "responseSchema": GEMINI_BOX_CLASSIFY_SCHEMA,
                },
            }
            tcfg = thinking_config_for_model(model_name, box_classification=True)
            if tcfg is not None:
                body["generationConfig"]["thinkingConfig"] = tcfg

            try:
                resp = _HTTP_SESSION.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": key},
                    json=body,
                    timeout=(self.connect_timeout_s, self.timeout_s),
                )
            except requests.RequestException as exc:
                last_err = f"Lỗi kết nối Gemini API ({model_name}): {exc}"
                _mark_model_cooldown(model_name, 20.0)
                if isinstance(exc, (requests.ConnectionError, requests.ConnectTimeout)):
                    _mark_network_offline(10.0)
                    break
                if has_next:
                    continue
                break

            if resp.status_code == 200:
                _mark_network_online()
                self.last_used_model = model_name
                return parse_gemini_box_labels(_extract_response_text(resp.json()))

            if resp.status_code in (404, 429, 500, 502, 503, 504):
                last_err = (
                    f"Gemini API ({model_name}) tạm bận hoặc không khả dụng (HTTP {resp.status_code})."
                )
                cooldown = 300.0 if resp.status_code == 404 else (60.0 if resp.status_code == 429 else 20.0)
                _mark_model_cooldown(model_name, cooldown)
                if has_next:
                    continue
                break

            raise RuntimeError(f"Gemini API trả về lỗi HTTP {resp.status_code}: {resp.text[:200]}")

        raise RuntimeError(last_err or "Không thể gọi Gemini API để phân loại khung bao.")

    def _offline_reclassify_indices(
        self,
        prepared: Image.Image,
        detections: Sequence[Detection],
        indices: Sequence[int],
    ) -> dict[int, str]:
        """Fallback offline class refinement using conditional 10-class TTA probabilities."""
        return reclassify_boxes_offline(
            prepared,
            detections,
            indices,
            self.offline_classifier,
            min_cond_prob=self.offline_min_prob,
        )

    def classify_boxes(
        self,
        prepared: Image.Image,
        detections: Sequence[Detection],
    ) -> list[Detection]:
        """Re-classify local detections online via Gemini, auto-falling back to offline cache / local model."""
        if not detections:
            return []
        # Hash the unannotated scene image so per-box cache stays stable when slider changes box count.
        b64_hash_src = encode_image_jpeg_b64(prepared, max_side=512, quality=70)
        img_hash = hashlib.sha256(b64_hash_src.encode("ascii")).hexdigest()
        model_cache_tag = f"{self.model}:{BOX_CACHE_VERSION}"

        resolved: list[str | None] = [None] * len(detections)
        uncached_indices: list[int] = []
        cache_keys: list[tuple[str, str, int, int, int, int]] = []
        for idx, det in enumerate(detections):
            ckey = (
                model_cache_tag,
                img_hash,
                int(round(det.box.x1)),
                int(round(det.box.y1)),
                int(round(det.box.x2)),
                int(round(det.box.y2)),
            )
            cache_keys.append(ckey)
            hit = _box_cache_get(ckey)
            if hit is not None:
                resolved[idx] = hit
            else:
                uncached_indices.append(idx)

        if not uncached_indices:
            self.last_execution_mode = "offline_cache"
        else:
            chunks = [
                uncached_indices[start : start + self.max_boxes_per_call]
                for start in range(0, len(uncached_indices), self.max_boxes_per_call)
            ]

            def _run_chunk(chunk_idxs: list[int]) -> tuple[list[int], dict[int, str]]:
                boxes = [detections[i].box for i in chunk_idxs]
                labels = self._classify_crop_batch(prepared, boxes)
                return chunk_idxs, labels

            try:
                if len(chunks) == 1:
                    chunk_results = [_run_chunk(chunks[0])]
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, len(chunks))) as pool:
                        chunk_results = list(pool.map(_run_chunk, chunks))

                for chunk_idxs, labels in chunk_results:
                    for local_id, det_idx in enumerate(chunk_idxs):
                        pred = labels.get(local_id)
                        if pred is not None and pred in CLASS_TO_IDX:
                            resolved[det_idx] = pred
                            _box_cache_set(cache_keys[det_idx], pred)
                self.last_execution_mode = "online_gemini"
            except RuntimeError:
                self.last_execution_mode = "offline_local"
                offline_labels = self._offline_reclassify_indices(
                    prepared, detections, uncached_indices
                )
                for det_idx, pred in offline_labels.items():
                    resolved[det_idx] = pred

        updated: list[Detection] = []
        for det, new_label in zip(detections, resolved, strict=True):
            if new_label is not None and new_label in CLASS_TO_IDX:
                updated.append(
                    Detection(
                        CLASS_TO_IDX[new_label],
                        new_label,
                        det.confidence,
                        det.box,
                    )
                )
            else:
                updated.append(det)
        return updated

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        prepared = ensure_exif_orientation(image)
        started = time.perf_counter()
        local_res = self.local_detector.detect_pil(prepared)
        if not local_res.detections:
            return local_res
        reclassified = self.classify_boxes(prepared, local_res.detections)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return DetectionResult(
            tuple(reclassified),
            local_res.image_width,
            local_res.image_height,
            elapsed_ms,
        )


def parse_gemini_classification_probs(raw_text: str) -> dict[str, float]:
    """Parse Gemini classification JSON into a normalized 10-class probability dictionary."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Phản hồi phân loại từ Gemini không đúng định dạng JSON.") from exc

    preds = payload.get("top_predictions") if isinstance(payload, dict) else None
    if not isinstance(preds, list) or not preds:
        raise RuntimeError("Gemini không trả về danh sách dự đoán hợp lệ.")

    scores: dict[str, float] = {name: 0.0 for name in DETECTION_CLASS_NAMES}
    for item in preds:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip().lower()
        if label not in scores:
            continue
        try:
            prob = float(item.get("probability", 0.0))
        except (TypeError, ValueError):
            continue
        if prob > 0.0:
            scores[label] = max(scores[label], min(1.0, prob))

    total = sum(scores.values())
    if total <= 0.0:
        raise RuntimeError("Không có xác suất lớp rác hợp lệ trong phản hồi Gemini.")
    # Spread any remaining probability mass lightly across unseen classes so top-5 stays well-formed
    if total < 1.0:
        zeros = [k for k, v in scores.items() if v <= 0.0]
        if zeros:
            rem = (1.0 - total) / len(zeros)
            for k in zeros:
                scores[k] = rem
    norm = sum(scores.values())
    return {k: v / norm for k, v in scores.items()}


def classify_image_with_gemini(
    image: Image.Image,
    *,
    model: str | None = None,
    api_key: str | None = None,
    max_side: int = 448,
    jpeg_quality: int = 72,
    timeout_s: float = 25.0,
) -> dict[str, float]:
    """Classify a single waste image into 10 canonical class probabilities via Gemini VLM API."""
    key = (api_key if api_key is not None else load_gemini_api_key()).strip()
    if not key:
        raise RuntimeError(
            "Chưa cấu hình GEMINI_API_KEY (trong biến môi trường hoặc tệp .env.local)."
        )
    resolved_model = (
        (model or os.environ.get("GEMINI_DETECTOR_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    )
    prepared = ensure_exif_orientation(image)
    b64 = encode_image_jpeg_b64(prepared, max_side=max_side, quality=jpeg_quality)
    cache_key = ("classify", resolved_model, hashlib.sha256(b64.encode("ascii")).hexdigest())
    cached = _cache_get(cache_key)
    if cached is not None:
        return parse_gemini_classification_probs(cached)

    body: dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": GEMINI_CLASSIFY_PROMPT},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 256,
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_CLASSIFY_SCHEMA,
        },
    }
    tcfg = thinking_config_for_model(resolved_model)
    if tcfg is not None:
        body["generationConfig"]["thinkingConfig"] = tcfg

    url = f"{GEMINI_API_BASE}/{resolved_model}:generateContent"
    try:
        resp = _HTTP_SESSION.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
            json=body,
            timeout=timeout_s,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Lỗi kết nối Gemini API: {exc}") from exc
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini API trả về lỗi HTTP {resp.status_code}: {resp.text[:200]}")

    raw_text = _extract_response_text(resp.json())
    _cache_set(cache_key, raw_text)
    return parse_gemini_classification_probs(raw_text)
