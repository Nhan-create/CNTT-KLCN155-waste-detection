from __future__ import annotations

from PIL import Image

from src.app.detection_logic import build_detection_pipeline
from src.app.detection_settings import DetectionWebSettings, detector_problem
from src.detection.gemini_detector import (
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
    assert isinstance(d_ssd, GeminiHybridDetector)
    assert isinstance(d_ssd.local_detector, SSDLiteWasteDetector)
    assert d_ssd.fusion_strategy == "semantic"

    d_yolo = create_detector("gemini_yolov8n", yolo_ckpt, device="cpu", confidence_threshold=0.22)
    assert isinstance(d_yolo, GeminiHybridDetector)
    assert isinstance(d_yolo.local_detector, WasteDetector)
    assert d_yolo.local_detector.expected_backend == "yolov8n"
    assert d_yolo.fusion_strategy == "semantic"

    # Pure local backends stay pure local
    assert isinstance(create_detector("ssdlite", ssd_ckpt, device="cpu"), SSDLiteWasteDetector)
    assert isinstance(create_detector("yolov8n", yolo_ckpt, device="cpu"), WasteDetector)

    # SAHI tiles ONLY the local branch and preserves semantic fusion strategy
    tiled_settings = DetectionWebSettings(
        backend="gemini_yolov8n",
        model_path=yolo_ckpt,
        enable_tiling=True,
        enable_two_stage=False,
    )
    pipe = build_detection_pipeline(d_yolo, tiled_settings)
    assert isinstance(pipe.detector, GeminiHybridDetector)
    assert isinstance(pipe.detector.local_detector, TiledDetector)
    assert pipe.detector.fusion_strategy == "semantic"
    assert pipe.detector.local_coord_weight == d_yolo.local_coord_weight
    assert pipe.detector.unmatched_local_min_conf == d_yolo.unmatched_local_min_conf

    # Missing API key reports clear problem for both new backends
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    import src.detection.gemini_detector as gd

    monkeypatch.setattr(gd, "REPO_ROOT", tmp_path)
    assert detector_problem(s_ssd) is not None and "GEMINI_API_KEY" in detector_problem(s_ssd)
    assert detector_problem(s_yolo) is not None and "GEMINI_API_KEY" in detector_problem(s_yolo)
