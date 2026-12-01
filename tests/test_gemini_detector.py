from __future__ import annotations

from PIL import Image

from src.app.detection_logic import build_detection_pipeline
from src.app.detection_settings import DetectionWebSettings, detector_problem
from src.detection.gemini_detector import (
    GeminiBoxClassifierDetector,
    GeminiHybridDetector,
    GeminiWasteDetector,
    parse_gemini_json_to_detections,
)
from src.detection.tiling import TiledDetector
from src.detection.types import BoundingBox, Detection, DetectionResult


class _StubDetector:
    def __init__(self, dets: tuple[Detection, ...]) -> None:
        self._dets = dets
        self.calls = 0

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        self.calls += 1
        return DetectionResult(self._dets, image.width, image.height, 10.0)


def test_parse_gemini_json_to_detections_converts_and_dedups():
    raw = """[
      {"label": "plastic", "box_2d": [100, 100, 300, 300], "confidence": 0.85},
      {"label": "plastic", "box_2d": [105, 105, 298, 298], "confidence": 0.65},
      {"label": "trash", "box_2d": [50, 50, 950, 950], "confidence": 0.90},
      {"label": "invalid_cls", "box_2d": [10, 10, 200, 200], "confidence": 0.95}
    ]"""
    dets = parse_gemini_json_to_detections(raw, 1000, 1000, confidence_threshold=0.25)
    assert len(dets) == 2
    assert {d.class_id for d in dets} == {"plastic", "trash"}


def test_gemini_hybrid_merges_local_and_gemini_detections():
    img = Image.new("RGB", (800, 600), (120, 120, 120))
    local_det = _StubDetector(
        (Detection(6, "paper", 0.70, BoundingBox(50, 50, 150, 150)),)
    )
    gemini_det = GeminiWasteDetector(api_key="fake-key", confidence_threshold=0.25)
    gemini_det._call_api = lambda _: (
        '[{"label": "paper", "box_2d": [83, 62, 250, 188], "confidence": 0.85},'
        ' {"label": "plastic", "box_2d": [500, 500, 750, 750], "confidence": 0.90}]'
    )
    hybrid = GeminiHybridDetector(local_det, gemini_det)
    res = hybrid.detect_pil(img)
    assert {d.class_id for d in res.detections} == {"paper", "plastic"}
    # Agreed paper box gets confidence boost over solo local 0.70
    paper = next(d for d in res.detections if d.class_id == "paper")
    assert paper.confidence > 0.70


def test_build_detection_pipeline_tiles_only_local_branch_of_gemini_hybrid():
    local_stub = _StubDetector(())
    gemini_det = GeminiWasteDetector(api_key="fake-key")
    hybrid = GeminiHybridDetector(local_stub, gemini_det)
    settings = DetectionWebSettings(backend="gemini_hybrid", enable_tiling=True, enable_two_stage=False)
    pipe = build_detection_pipeline(hybrid, settings)
    assert isinstance(pipe.detector, GeminiHybridDetector)
    assert isinstance(pipe.detector.local_detector, TiledDetector)


def test_detector_problem_reports_missing_gemini_key(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    import src.detection.gemini_detector as gd

    monkeypatch.setattr(gd, "REPO_ROOT", tmp_path)
    problem = detector_problem(DetectionWebSettings(backend="gemini"))
    assert problem is not None and "GEMINI_API_KEY" in problem


def test_parse_gemini_classification_probs_and_hybrid(monkeypatch):
    import numpy as np
    from src.app.classifier_service import classify_pil_gemini, classify_pil_hybrid
    from src.detection.gemini_detector import parse_gemini_classification_probs
    from src.detection.schema import DETECTION_CLASS_NAMES

    probs = parse_gemini_classification_probs(
        '{"top_predictions": [{"label": "plastic", "probability": 0.80}, {"label": "trash", "probability": 0.15}]}'
    )
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert probs["plastic"] > probs["trash"] > probs["paper"]

    import src.detection.gemini_detector as gd

    monkeypatch.setattr(gd, "classify_image_with_gemini", lambda *a, **kw: probs)
    img = Image.new("RGB", (64, 64), (100, 100, 100))
    solo = classify_pil_gemini(img)
    assert solo.class_id == "plastic"

    class _StubClassifier:
        background_index = None
        waste_class_names = list(DETECTION_CLASS_NAMES)

        def predict_raw_probabilities(self, _):
            vec = np.full(len(DETECTION_CLASS_NAMES), 0.02, dtype=np.float32)
            vec[DETECTION_CLASS_NAMES.index("plastic")] = 0.82
            return vec

    hybrid = classify_pil_hybrid(_StubClassifier(), img)
    assert hybrid.class_id == "plastic"
    assert hybrid.confidence > 0.75


def test_gemini_response_lru_cache_avoids_duplicate_http(monkeypatch):
    import src.detection.gemini_detector as gd

    gd._RESPONSE_CACHE.clear()
    calls = {"n": 0}

    class _FakeResp:
        status_code = 200

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": '[{"label": "plastic", "box_2d": [100, 100, 300, 300]}]'}
                            ]
                        }
                    }
                ]
            }

    def _fake_post(*args, **kwargs):
        calls["n"] += 1
        return _FakeResp()

    monkeypatch.setattr(gd._HTTP_SESSION, "post", _fake_post)
    det = GeminiWasteDetector(api_key="fake-key")
    img = Image.new("RGB", (400, 300), (90, 120, 150))
    r1 = det.detect_pil(img)
    r2 = det.detect_pil(img)
    assert calls["n"] == 1
    assert len(r1.detections) == 1 and len(r2.detections) == 1


def test_semantic_fusion_overrides_mislabels_and_suppresses_noisy_local_fps():
    from src.detection.gemini_detector import fuse_semantic_gemini_detections

    # Simulates SSDLite predicting battery/metal on green glass bottles + noisy grass FP
    local_res = DetectionResult(
        (
            Detection(0, "battery", 0.69, BoundingBox(102, 104, 296, 298)),
            Detection(5, "metal", 0.72, BoundingBox(345, 110, 505, 290)),
            Detection(0, "battery", 0.55, BoundingBox(600, 350, 740, 480)),  # unmatched noisy FP
        ),
        800,
        600,
        40.0,
    )
    gemini_res = DetectionResult(
        (
            Detection(4, "glass", 0.88, BoundingBox(100, 100, 300, 300)),
            Detection(4, "glass", 0.86, BoundingBox(350, 100, 500, 300)),
            Detection(4, "glass", 0.84, BoundingBox(120, 340, 280, 500)),
        ),
        800,
        600,
        2500.0,
    )
    fused_ssd = fuse_semantic_gemini_detections(
        local_res,
        gemini_res,
        local_coord_weight=0.15,
        unmatched_local_min_conf=0.78,
        unmatched_local_scale=0.78,
        output_threshold=0.22,
    )
    assert [d.class_id for d in fused_ssd.detections] == ["glass", "glass", "glass"]
    assert all(d.confidence >= 0.84 for d in fused_ssd.detections)

    # YOLOv8n profile keeps genuinely high-confidence unmatched extra item while dropping weak FP
    yolo_res = DetectionResult(
        (
            Detection(4, "glass", 0.76, BoundingBox(102, 102, 298, 298)),
            Detection(5, "metal", 0.74, BoundingBox(600, 350, 740, 480)),  # high-conf extra item
            Detection(0, "battery", 0.35, BoundingBox(10, 10, 80, 80)),   # weak FP
        ),
        800,
        600,
        20.0,
    )
    fused_yolo = fuse_semantic_gemini_detections(
        yolo_res,
        gemini_res,
        local_coord_weight=0.45,
        unmatched_local_min_conf=0.60,
        unmatched_local_scale=0.85,
        output_threshold=0.22,
    )
    assert sorted(d.class_id for d in fused_yolo.detections) == ["glass", "glass", "glass", "metal"]

    # Clean scene (Gemini returns []) applies stricter hard-negative guard against moderate local FPs
    empty_gemini = DetectionResult((), 800, 600, 1800.0)
    clean_fused = fuse_semantic_gemini_detections(
        DetectionResult((Detection(5, "metal", 0.68, BoundingBox(50, 50, 150, 150)),), 800, 600, 20.0),
        empty_gemini,
        local_coord_weight=0.45,
        unmatched_local_min_conf=0.60,
        unmatched_local_scale=0.85,
        output_threshold=0.22,
    )
    assert clean_fused.detections == ()

    # Foreground item inside a larger trash pile is NOT conflated as a class conflict
    pile_gemini = DetectionResult(
        (
            Detection(9, "trash", 0.85, BoundingBox(50, 50, 700, 550)),
            Detection(7, "plastic", 0.82, BoundingBox(100, 120, 220, 260)),
        ),
        800,
        600,
        2100.0,
    )
    pile_local = DetectionResult(
        (Detection(4, "glass", 0.79, BoundingBox(420, 200, 540, 320)),),
        800,
        600,
        25.0,
    )
    pile_fused = fuse_semantic_gemini_detections(
        pile_local,
        pile_gemini,
        local_coord_weight=0.45,
        unmatched_local_min_conf=0.60,
        unmatched_local_scale=0.85,
        output_threshold=0.22,
    )
    assert {d.class_id for d in pile_fused.detections} == {"trash", "plastic", "glass"}


def test_gemini_detector_falls_back_on_429_and_ignores_thought_parts(monkeypatch):
    import src.detection.gemini_detector as gd

    gd._RESPONSE_CACHE.clear()
    seen_urls: list[str] = []

    class _Resp:
        def __init__(self, status_code: int, payload: dict | None = None, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload or {}
            self.text = text

        def json(self):
            return self._payload

    def _fake_post(url, **kwargs):
        seen_urls.append(url)
        if "gemini-3-flash-preview" in url:
            return _Resp(429, text="quota busy")
        return _Resp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "thinking about glass bottles..."},
                                {
                                    "text": '[{"label": "glass", "box_2d": [100, 100, 400, 400], "confidence": 0.93}]'
                                },
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(gd._HTTP_SESSION, "post", _fake_post)
    monkeypatch.setattr(gd.time, "sleep", lambda _: None)
    det = GeminiWasteDetector(
        model="gemini-3-flash-preview",
        fallback_models=("gemini-3.1-flash-lite",),
        api_key="fake-key",
        max_retries=1,
    )
    res = det.detect_pil(Image.new("RGB", (500, 400), (60, 120, 60)))
    assert len(seen_urls) == 2
    assert "gemini-3-flash-preview" in seen_urls[0]
    assert "gemini-3.1-flash-lite" in seen_urls[1]
    assert len(res.detections) == 1
    assert res.detections[0].class_id == "glass"
    assert abs(res.detections[0].confidence - 0.93) < 1e-6


def test_factory_and_settings_support_gemini_ssdlite_and_gemini_yolov8n(tmp_path, monkeypatch):
    from src.app.detection_settings import (
        parse_detection_settings,
        paths_for_backend,
        tertiary_path_for_backend,
    )
    from src.detection.factory import create_detector
    from src.detection.ssdlite import SSDLiteWasteDetector
    from src.detection.yolo import WasteDetector

    ssd_ckpt = tmp_path / "ssdlite512.pt"
    yolo_ckpt = tmp_path / "yolov8n.pt"
    ssd_ckpt.touch()
    yolo_ckpt.touch()

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    s_ssd = parse_detection_settings(["--backend", "gemini_ssdlite", "--detector", str(ssd_ckpt)], {})
    assert detector_problem(s_ssd) is None
    assert paths_for_backend(s_ssd, "gemini_ssdlite") == (ssd_ckpt, None)
    assert tertiary_path_for_backend(s_ssd, "gemini_ssdlite") is None

    s_yolo = parse_detection_settings(["--backend", "gemini_yolov8n", "--detector", str(yolo_ckpt)], {})
    assert detector_problem(s_yolo) is None
    assert paths_for_backend(s_yolo, "gemini_yolov8n") == (yolo_ckpt, None)
    assert tertiary_path_for_backend(s_yolo, "gemini_yolov8n") is None

    d_ssd = create_detector("gemini_ssdlite", ssd_ckpt, device="cpu", confidence_threshold=0.22)
    assert isinstance(d_ssd, GeminiBoxClassifierDetector)
    assert isinstance(d_ssd.local_detector, SSDLiteWasteDetector)

    d_yolo = create_detector("gemini_yolov8n", yolo_ckpt, device="cpu", confidence_threshold=0.22)
    assert isinstance(d_yolo, GeminiBoxClassifierDetector)
    assert isinstance(d_yolo.local_detector, WasteDetector)
    assert d_yolo.local_detector.expected_backend == "yolov8n"

    # Pure local backends stay pure local
    assert isinstance(create_detector("ssdlite", ssd_ckpt, device="cpu"), SSDLiteWasteDetector)
    assert isinstance(create_detector("yolov8n", yolo_ckpt, device="cpu"), WasteDetector)

    # SAHI tiles ONLY the local branch so Gemini re-classifies the final merged local boxes once
    tiled_settings = DetectionWebSettings(
        backend="gemini_yolov8n",
        model_path=yolo_ckpt,
        enable_tiling=True,
        enable_two_stage=False,
    )
    pipe = build_detection_pipeline(d_yolo, tiled_settings)
    assert isinstance(pipe.detector, GeminiBoxClassifierDetector)
    assert isinstance(pipe.detector.local_detector, TiledDetector)

    # Missing API key does NOT block hybrid/box-classifier backends (they auto-fallback offline),
    # while pure standalone `gemini` backend still reports missing API key.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    import src.detection.gemini_detector as gd

    monkeypatch.setattr(gd, "REPO_ROOT", tmp_path)
    assert detector_problem(s_ssd) is None
    assert detector_problem(s_yolo) is None
    pure_gem = detector_problem(DetectionWebSettings(backend="gemini"))
    assert pure_gem is not None and "GEMINI_API_KEY" in pure_gem


def test_gemini_cooldown_skips_rate_limited_model_without_sleep(monkeypatch):
    import src.detection.gemini_detector as gd

    gd._RESPONSE_CACHE.clear()
    gd.clear_model_cooldowns()
    assert gd.thinking_config_for_model("gemini-3.5-flash-lite") == {"thinkingLevel": "MINIMAL"}

    seen_urls: list[str] = []
    sleep_calls: list[float] = []

    class _Resp:
        def __init__(self, status_code: int, payload: dict | None = None, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload or {}
            self.text = text

        def json(self):
            return self._payload

    def _fake_post(url, **kwargs):
        seen_urls.append(url)
        if "gemini-3.5-flash-lite" in url:
            return _Resp(429, text="quota exceeded")
        return _Resp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '[{"label": "glass", "box_2d": [100, 100, 400, 400], "confidence": 0.91}]'
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(gd._HTTP_SESSION, "post", _fake_post)
    monkeypatch.setattr(gd.time, "sleep", lambda s: sleep_calls.append(s))

    det = GeminiWasteDetector(
        model="gemini-3.5-flash-lite",
        fallback_models=("gemini-3.1-flash-lite",),
        api_key="fake-key",
    )
    # First image: 429 on primary fails over immediately to fallback with zero sleep
    r1 = det.detect_pil(Image.new("RGB", (320, 240), (10, 20, 30)))
    assert len(r1.detections) == 1
    assert sleep_calls == []
    assert len(seen_urls) == 2

    # Second distinct image during cooldown: skips primary completely (only 1 HTTP call!)
    r2 = det.detect_pil(Image.new("RGB", (320, 240), (40, 50, 60)))
    assert len(r2.detections) == 1
    assert len(seen_urls) == 3
    assert "gemini-3.1-flash-lite" in seen_urls[2]
    gd.clear_model_cooldowns()


def test_local_detectors_share_loaded_weights_across_threshold_changes(tmp_path):
    from src.detection.ssdlite import SSDLiteWasteDetector
    from src.detection.yolo import WasteDetector

    sentinel_ssd = object()
    ssd_ckpt = tmp_path / "ssd.pt"
    ssd_ckpt.touch()
    ssd = SSDLiteWasteDetector(ssd_ckpt, device="cpu", confidence_threshold=0.28)
    ssd._model = sentinel_ssd
    ssd._device = "cpu"
    ssd_view = ssd.with_thresholds(confidence_threshold=0.45, iou_threshold=0.50, max_detections=50)
    assert ssd_view._model is sentinel_ssd
    assert ssd_view.confidence_threshold == 0.45
    assert ssd.confidence_threshold == 0.28

    sentinel_yolo = object()
    yolo_ckpt = tmp_path / "yolo.pt"
    yolo_ckpt.touch()
    yolo = WasteDetector(yolo_ckpt, device="cpu", confidence_threshold=0.28, expected_backend="yolov8n")
    yolo._model = sentinel_yolo
    yolo.loaded_backend = "yolov8n"
    yolo.train_image_size = 640
    yolo_view = yolo.with_thresholds(confidence_threshold=0.42, iou_threshold=0.50, max_detections=50)
    assert yolo_view._model is sentinel_yolo
    assert yolo_view.confidence_threshold == 0.42
    assert yolo.confidence_threshold == 0.28


def test_prefill_gemini_cache_warms_batch_in_parallel(monkeypatch):
    import src.detection.gemini_detector as gd

    gd._RESPONSE_CACHE.clear()
    gd.clear_model_cooldowns()
    calls = {"n": 0}

    class _Resp:
        status_code = 200

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '[{"label": "plastic", "box_2d": [100, 100, 300, 300], "confidence": 0.9}]'
                                }
                            ]
                        }
                    }
                ]
            }

    def _fake_post(*args, **kwargs):
        calls["n"] += 1
        return _Resp()

    monkeypatch.setattr(gd._HTTP_SESSION, "post", _fake_post)
    det = GeminiWasteDetector(api_key="fake-key")
    imgs = [
        Image.new("RGB", (300, 200), (c, c, c))
        for c in (30, 80, 130)
    ]
    det.prefill_cache(imgs, max_workers=3)
    assert calls["n"] == 3
    # Subsequent detections hit LRU cache -> 0 additional HTTP calls
    for im in imgs:
        res = det.detect_pil(im)
        assert len(res.detections) == 1
    assert calls["n"] == 3


def test_gemini_box_classifier_preserves_local_boxes_and_caches_per_box(monkeypatch):
    import src.detection.gemini_detector as gd

    gd.clear_box_class_cache()
    gd.clear_model_cooldowns()

    img = Image.new("RGB", (600, 400), (110, 120, 90))
    b0 = BoundingBox(20, 30, 160, 180)
    b1 = BoundingBox(200, 50, 340, 200)
    b2 = BoundingBox(380, 100, 520, 260)
    b3 = BoundingBox(50, 220, 190, 360)

    # Empty local output must make ZERO Gemini API calls
    api_calls: list[int] = []

    def _fake_classify_batch(self, full_img, boxes):
        api_calls.append(len(boxes))
        if len(boxes) == 3:
            return {0: "glass", 1: "glass", 2: "plastic"}
        return {0: "metal"}

    monkeypatch.setattr(GeminiBoxClassifierDetector, "_classify_crop_batch", _fake_classify_batch)

    empty_det = GeminiBoxClassifierDetector(_StubDetector(()), api_key="fake-key")
    empty_res = empty_det.detect_pil(img)
    assert empty_res.detections == ()
    assert api_calls == []

    # First run with 3 local boxes (threshold=0.25): exact boxes & confidences preserved, classes fixed
    local3 = _StubDetector(
        (
            Detection(0, "battery", 0.63, b0),
            Detection(9, "trash", 0.49, b1),
            Detection(5, "metal", 0.29, b2),
        )
    )
    det3 = GeminiBoxClassifierDetector(local3, api_key="fake-key")
    r3 = det3.detect_pil(img)
    assert api_calls == [3]
    assert [d.box for d in r3.detections] == [b0, b1, b2]
    assert [d.confidence for d in r3.detections] == [0.63, 0.49, 0.29]
    assert [d.class_id for d in r3.detections] == ["glass", "glass", "plastic"]
    assert [d.class_index for d in r3.detections] == [4, 4, 7]

    # Raising slider -> local returns subset (2 boxes): 100% cache hit, 0 new API calls!
    local2 = _StubDetector(
        (
            Detection(0, "battery", 0.63, b0),
            Detection(9, "trash", 0.49, b1),
        )
    )
    r2 = GeminiBoxClassifierDetector(local2, api_key="fake-key").detect_pil(img)
    assert api_calls == [3]
    assert [d.class_id for d in r2.detections] == ["glass", "glass"]
    assert [d.confidence for d in r2.detections] == [0.63, 0.49]

    # Lowering slider -> local returns 4 boxes (3 cached + 1 new): only 1 new box sent to API!
    local4 = _StubDetector(
        (
            Detection(0, "battery", 0.63, b0),
            Detection(9, "trash", 0.49, b1),
            Detection(5, "metal", 0.29, b2),
            Detection(0, "battery", 0.16, b3),
        )
    )
    r4 = GeminiBoxClassifierDetector(local4, api_key="fake-key").detect_pil(img)
    assert api_calls == [3, 1]
    assert [d.class_id for d in r4.detections] == ["glass", "glass", "plastic", "metal"]
    assert [d.confidence for d in r4.detections] == [0.63, 0.49, 0.29, 0.16]


def test_box_classifier_and_hybrid_auto_fallback_offline_when_network_fails(tmp_path, monkeypatch):
    import requests
    import src.detection.gemini_detector as gd
    from src.detection.schema import DETECTION_CLASS_NAMES

    gd.clear_box_class_cache()
    gd.clear_model_cooldowns()
    gd._RESPONSE_CACHE.clear()
    monkeypatch.setattr(gd, "OFFLINE_CACHE_PATH", tmp_path / "offline_cache.json")

    img = Image.new("RGB", (400, 300), (80, 110, 80))
    box = BoundingBox(40, 40, 200, 200)
    local_det = _StubDetector((Detection(0, "battery", 0.62, box),))

    # 1. Simulate network outage (ConnectionError) on GeminiBoxClassifierDetector with offline local classifier
    def _offline_post(*args, **kwargs):
        raise requests.ConnectionError("No internet connection")

    monkeypatch.setattr(gd._HTTP_SESSION, "post", _offline_post)

    class _OfflineClf:
        class_names = list(DETECTION_CLASS_NAMES)

        def predict_proba(self, images):
            row = [0.02] * len(DETECTION_CLASS_NAMES)
            row[DETECTION_CLASS_NAMES.index("glass")] = 0.82
            return [row for _ in images]

    box_det = GeminiBoxClassifierDetector(
        local_det,
        api_key="fake-key",
        offline_classifier=_OfflineClf(),
    )
    res_off = box_det.detect_pil(img)
    assert len(res_off.detections) == 1
    assert res_off.detections[0].box == box
    assert res_off.detections[0].confidence == 0.62
    assert res_off.detections[0].class_id == "glass"
    assert box_det.last_execution_mode == "offline_local"

    # 2. GeminiHybridDetector (WBF) also falls back cleanly to local detections instead of crashing
    gem = GeminiWasteDetector(api_key="fake-key")
    hybrid = GeminiHybridDetector(local_det, gem)
    res_hyb = hybrid.detect_pil(img)
    assert len(res_hyb.detections) == 1
    assert res_hyb.detections[0].class_id == "battery"
    assert hybrid.last_execution_mode == "offline_local"

    # 3. Persistent disk cache: online result saved to disk is reused offline even after memory clear!
    gd.clear_model_cooldowns()

    class _OkResp:
        status_code = 200

        def json(self):
            return {
                "candidates": [
                    {"content": {"parts": [{"text": '[{"id": 0, "label": "plastic"}]'}]}}
                ]
            }

    monkeypatch.setattr(gd._HTTP_SESSION, "post", lambda *a, **kw: _OkResp())
    online_det = GeminiBoxClassifierDetector(local_det, api_key="fake-key")
    r_on = online_det.detect_pil(img)
    assert r_on.detections[0].class_id == "plastic"
    assert online_det.last_execution_mode == "online_gemini"

    # Clear RAM cache & simulate going completely offline -> must load from persistent disk cache!
    gd.clear_box_class_cache(clear_disk=False)
    monkeypatch.setattr(gd._HTTP_SESSION, "post", _offline_post)
    offline_cached_det = GeminiBoxClassifierDetector(local_det, api_key="fake-key")
    r_cached = offline_cached_det.detect_pil(img)
    assert r_cached.detections[0].class_id == "plastic"
    assert offline_cached_det.last_execution_mode == "offline_cache"


def test_read_timeout_fails_over_without_marking_network_offline(monkeypatch):
    import requests
    import src.detection.gemini_detector as gd

    gd.clear_box_class_cache()
    gd.clear_model_cooldowns()
    seen_urls: list[str] = []

    class _OkResp:
        status_code = 200

        def json(self):
            return {
                "candidates": [
                    {"content": {"parts": [{"text": '[{"id": 0, "label": "glass"}]'}]}}
                ]
            }

    def _fake_post(url, **kwargs):
        seen_urls.append(url)
        if "gemini-3.5-flash-lite" in url:
            raise requests.ReadTimeout("slow model read timeout")
        return _OkResp()

    monkeypatch.setattr(gd._HTTP_SESSION, "post", _fake_post)
    img = Image.new("RGB", (400, 300), (60, 110, 60))
    box = BoundingBox(30, 30, 180, 200)
    det = GeminiBoxClassifierDetector(
        _StubDetector((Detection(0, "battery", 0.65, box),)),
        model="gemini-3.5-flash-lite",
        fallback_models=("gemini-3.1-flash-lite-preview",),
        api_key="fake-key",
    )
    res = det.detect_pil(img)
    assert len(seen_urls) == 2
    assert "gemini-3.5-flash-lite" in seen_urls[0]
    assert "gemini-3.1-flash-lite-preview" in seen_urls[1]
    assert res.detections[0].class_id == "glass"
    assert det.last_execution_mode == "online_gemini"
    assert gd._is_network_marked_offline() is False


def test_som_overlay_and_conditional_offline_reclassification_for_11cls_and_hybrid(monkeypatch):
    import requests
    import src.detection.gemini_detector as gd
    from src.detection.checkpoint import CLASS_NAMES_WITH_BACKGROUND

    gd.clear_box_class_cache()
    gd.clear_model_cooldowns()

    img = Image.new("RGB", (1000, 800), (140, 140, 140))
    box = BoundingBox(100, 100, 350, 420)
    overlay = gd.draw_numbered_boxes_overlay(img, [box], max_side=768)
    assert max(overlay.size) == 768
    assert overlay.mode == "RGB"

    # 11-class classifier where background_not_waste takes 0.40, glass takes 0.42 (< 0.55 raw!),
    # plastic takes 0.10 -> conditional p(glass | waste) = 0.42 / 0.60 = 0.70 -> MUST reclassify to glass!
    class _ElevenClassClf:
        class_names = list(CLASS_NAMES_WITH_BACKGROUND)

        def predict_proba(self, images):
            row = [0.01] * 11
            row[CLASS_NAMES_WITH_BACKGROUND.index("background_not_waste")] = 0.40
            row[CLASS_NAMES_WITH_BACKGROUND.index("glass")] = 0.42
            row[CLASS_NAMES_WITH_BACKGROUND.index("plastic")] = 0.10
            return [row for _ in images]

    monkeypatch.setattr(
        gd._HTTP_SESSION,
        "post",
        lambda *a, **kw: (_ for _ in ()).throw(requests.ConnectionError("offline")),
    )
    local_det = _StubDetector((Detection(0, "battery", 0.68, box),))
    box_det = GeminiBoxClassifierDetector(
        local_det,
        api_key="fake-key",
        offline_classifier=_ElevenClassClf(),
    )
    res_box = box_det.detect_pil(img)
    assert box_det.last_execution_mode == "offline_local"
    assert res_box.detections[0].class_id == "glass"

    # GeminiHybridDetector (WBF) must also use offline_classifier when offline!
    gem = GeminiWasteDetector(api_key="fake-key")
    hyb = GeminiHybridDetector(
        local_det,
        gem,
        offline_classifier=_ElevenClassClf(),
    )
    res_hyb = hyb.detect_pil(img)
    assert hyb.last_execution_mode == "offline_local"
    assert res_hyb.detections[0].class_id == "glass"


def test_ensemble_batch_classifier_blends_10cls_and_11cls_conditionally():
    from src.detection.checkpoint import CLASS_NAMES_WITH_BACKGROUND
    from src.detection.schema import DETECTION_CLASS_NAMES
    from src.detection.two_stage import EnsembleBatchClassifier

    class _Clf11:
        class_names = list(CLASS_NAMES_WITH_BACKGROUND)

        def predict_proba(self, images):
            row = [0.01] * 11
            row[CLASS_NAMES_WITH_BACKGROUND.index("background_not_waste")] = 0.50
            row[CLASS_NAMES_WITH_BACKGROUND.index("glass")] = 0.35
            row[CLASS_NAMES_WITH_BACKGROUND.index("plastic")] = 0.06
            return [row for _ in images]

    class _Clf10:
        class_names = list(DETECTION_CLASS_NAMES)

        def predict_proba(self, images):
            row = [0.02] * 10
            row[DETECTION_CLASS_NAMES.index("glass")] = 0.72
            row[DETECTION_CLASS_NAMES.index("plastic")] = 0.12
            return [row for _ in images]

    ens = EnsembleBatchClassifier([(_Clf11(), 0.6), (_Clf10(), 0.4)])
    assert ens.class_names == tuple(DETECTION_CLASS_NAMES)
    out = ens.predict_proba([Image.new("RGB", (32, 32))])
    assert len(out) == 1 and len(out[0]) == 10
    assert abs(sum(out[0]) - 1.0) < 1e-6
    glass_idx = DETECTION_CLASS_NAMES.index("glass")
    assert out[0][glass_idx] == max(out[0])
    assert out[0][glass_idx] > 0.70
