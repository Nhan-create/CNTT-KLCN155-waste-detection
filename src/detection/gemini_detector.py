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
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import requests
from PIL import Image

from src.detection.coordinates import ensure_exif_orientation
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
DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = ("gemini-3.1-flash-lite",)

_HTTP_SESSION = requests.Session()
_CACHE_LOCK = threading.Lock()
_RESPONSE_CACHE: OrderedDict[tuple[str, str, str], str] = OrderedDict()
_MAX_CACHE_ENTRIES = 64

GEMINI_WASTE_PROMPT = (
    "You are a precision 10-class waste object detector. "
    "Detect all visible discarded waste items and street litter piles. "
    "Return JSON array of {label, box_2d:[ymin,xmin,ymax,xmax] in 0..1000, confidence: 0.5..0.99}.\n"
    "STRICT 10 CLASSES:\n"
    "- battery: discarded AA/AAA/9V/phone/car batteries.\n"
    "- biological: discarded food scraps, fruit peels, rotten produce, kitchen organic waste. "
    "NEVER living plants, grass, trees, or fresh plated food.\n"
    "- cardboard: cardboard shipping boxes (intact/flattened), brown cartons, egg/milk cartons.\n"
    "- clothes: discarded garments, rags, fabric scraps on ground/in trash. NEVER clothes worn by people.\n"
    "- glass: glass bottles (beer/wine/sauce/soda — green, brown, clear glass), glass jars, broken glass. "
    "NEVER clear PET plastic bottles (those are plastic), windows, or headlights.\n"
    "- metal: aluminum drink cans, tin food cans, aerosol cans, scrap metal, foil. "
    "NEVER vehicles, poles, manhole covers, or fixed public bins.\n"
    "- paper: crumpled paper, newspaper, flyers, paper cups, tissue, thin paper bags. "
    "NEVER signs, posters, or books on shelves.\n"
    "- plastic: PET plastic bottles, plastic cups, styrofoam food boxes, wrappers, plastic grocery bags "
    "(white/blue/red/clear), woven sacks, plastic tarps/containers.\n"
    "- shoes: discarded shoes, sneakers, sandals, flip-flops on ground/in trash. NEVER shoes worn by people.\n"
    "- trash: tied dark/opaque garbage bags, inseparable mixed garbage piles/heaps, disposable masks, "
    "cigarette butts, snack pouches, diapers.\n"
    "RULES:\n"
    "1. Tight bounding boxes around each distinct visible waste item (up to 30 clearest items/piles). "
    "Do NOT misclassify green/brown glass beer bottles as battery or metal.\n"
    "2. Exclude people, vehicles, fixed public bins (only label overflowing trash), buildings, clean ground, living grass/trees.\n"
    "3. If image has NO discarded waste, return []."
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


def thinking_config_for_model(model: str) -> dict[str, Any] | None:
    m = model.lower()
    if "2.5" in m:
        return {"thinkingBudget": 0}
    if "gemini-3-flash" in m or "gemini-3.1-flash-lite" in m:
        return {"thinkingLevel": "MINIMAL"}
    if "gemini-3.8-flash" in m or "gemini-3.7-flash" in m or "gemini-3.6-flash" in m:
        return {"thinkingLevel": "LOW"}
    return None


def encode_image_jpeg_b64(rgb: Image.Image, max_side: int = 640, quality: int = 72) -> str:
    im = rgb.copy()
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _cache_get(cache_key: tuple[str, str, str]) -> str | None:
    with _CACHE_LOCK:
        val = _RESPONSE_CACHE.get(cache_key)
        if val is not None:
            _RESPONSE_CACHE.move_to_end(cache_key)
        return val


def _cache_set(cache_key: tuple[str, str, str], value: str) -> None:
    with _CACHE_LOCK:
        _RESPONSE_CACHE[cache_key] = value
        _RESPONSE_CACHE.move_to_end(cache_key)
        while len(_RESPONSE_CACHE) > _MAX_CACHE_ENTRIES:
            _RESPONSE_CACHE.popitem(last=False)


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
        max_side: int = 896,
        jpeg_quality: int = 82,
        timeout_s: float = 25.0,
        max_retries: int = 2,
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
        self.max_retries = int(max_retries)
        self.last_used_model: str = self.model

    def _call_single_model(self, model_name: str, key: str, b64: str) -> tuple[str | None, str]:
        """Call one Gemini model candidate. Returns (raw_text, "") on success or (None, retryable_err)."""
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
                "maxOutputTokens": 2048,
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_RESPONSE_SCHEMA,
            },
        }
        tcfg = thinking_config_for_model(model_name)
        if tcfg is not None:
            body["generationConfig"]["thinkingConfig"] = tcfg

        last_err = ""
        for attempt in range(max(1, self.max_retries)):
            try:
                resp = _HTTP_SESSION.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": key},
                    json=body,
                    timeout=self.timeout_s,
                )
            except requests.RequestException as exc:
                last_err = f"Lỗi kết nối Gemini API ({model_name}): {exc}"
                if attempt + 1 < self.max_retries:
                    time.sleep(1.2 * (attempt + 1))
                continue

            if resp.status_code == 200:
                raw_text = _extract_response_text(resp.json())
                return (raw_text if raw_text else "[]"), ""

            if resp.status_code in (404, 429, 500, 502, 503, 504):
                last_err = f"Gemini API ({model_name}) tạm bận hoặc không khả dụng (HTTP {resp.status_code})."
                if resp.status_code == 404:
                    break
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
                continue

            raise RuntimeError(f"Gemini API trả về lỗi HTTP {resp.status_code}: {resp.text[:200]}")

        return None, last_err

    def _call_api(self, rgb: Image.Image) -> str:
        key = self.api_key or load_gemini_api_key()
        if not key:
            raise RuntimeError(
                "Chưa cấu hình GEMINI_API_KEY (trong biến môi trường hoặc tệp .env.local)."
            )
        b64 = encode_image_jpeg_b64(rgb, max_side=self.max_side, quality=self.jpeg_quality)
        cache_key = ("detect", self.model, hashlib.sha256(b64.encode("ascii")).hexdigest())
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

        last_err = ""
        for candidate in self.model_candidates:
            raw_text, err = self._call_single_model(candidate, key, b64)
            if raw_text is not None:
                self.last_used_model = candidate
                _cache_set(cache_key, raw_text)
                return raw_text
            last_err = err or last_err

        raise RuntimeError(last_err or "Không thể gọi Gemini API.")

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
        )

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        prepared = ensure_exif_orientation(image)
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_local = pool.submit(self.local_detector.detect_pil, prepared)
            f_gemini = pool.submit(self.gemini_detector.detect_pil, prepared)
            local_res = f_local.result()
            gemini_res = f_gemini.result()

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
