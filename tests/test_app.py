"""Kiểm thử các dịch vụ ứng dụng: SQLite HistoryRepository, cấu hình phát hiện và xuất kết quả."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from src.app.classifier_service import summarize_bin_guidance
from src.app.clipboard_paste import CLIPBOARD_PASTE_HTML
from src.app.detection_logic import (
    analyze_image_file,
    archive_annotated_images,
    count_rows,
    detection_rows,
)
from src.app.detection_service import DetectionService
from src.app.detection_settings import (
    DEFAULT_CLASSIFIER_PATH,
    DEFAULT_V16_THRESHOLDS_PATH,
    HAS_V16_WBF_PAIR,
    detector_problem,
    parse_detection_settings,
    paths_for_backend,
    scaled_per_class_thresholds,
    tertiary_path_for_backend,
)
from src.app.history import HistoryRepository
from src.app.main_window import WasteClassifierWindow
from src.detection.predict import WastePredictor
from src.detection.types import BoundingBox, Detection, DetectionResult


def test_history_repository_stores_and_lists_predictions(tmp_path: Path) -> None:
    repo = HistoryRepository(tmp_path / "history.sqlite3")
    row_id = repo.add_image_prediction(
        image_path="sample.jpg",
        model_name="mobilenet_v3_large",
        class_id="plastic",
        confidence=0.92,
        topk_json='[{"class_id": "plastic", "probability": 0.92}]',
        low_confidence=False,
    )
    assert row_id >= 1
    entries = repo.list_recent(limit=10)
    assert len(entries) == 1
    assert entries[0].class_id == "plastic"


def test_detection_settings_and_bin_guidance(tmp_path: Path) -> None:
    ckpt = tmp_path / "ssdlite.pt"
    settings = parse_detection_settings(["--detector", str(ckpt)], {})
    assert detector_problem(settings) is not None
    ckpt.touch()
    assert detector_problem(settings) is None
    assert paths_for_backend(settings, "ssdlite")[0] == ckpt

    s_ckpt = tmp_path / "yolov8s.pt"
    s_ckpt.touch()
    s_settings = parse_detection_settings(
        ["--backend", "yolov8s", "--yolov8s-detector", str(s_ckpt)], {}
    )
    assert detector_problem(s_settings) is None
    assert paths_for_backend(s_settings, "yolov8s") == (s_ckpt, None)

    y11_ckpt = tmp_path / "yolo11s.pt"
    y11_ckpt.touch()
    y11_settings = parse_detection_settings(
        ["--backend", "yolo11s", "--yolo11s-detector", str(y11_ckpt)], {}
    )
    assert detector_problem(y11_settings) is None
    assert paths_for_backend(y11_settings, "yolo11s") == (y11_ckpt, None)

    wbf3_settings = parse_detection_settings(
        [
            "--backend", "wbf",
            "--detector", str(ckpt),
            "--secondary-detector", str(s_ckpt),
            "--tertiary-detector", str(y11_ckpt),
        ],
        {},
    )
    assert detector_problem(wbf3_settings) is None
    assert paths_for_backend(wbf3_settings, "wbf") == (ckpt, s_ckpt)
    assert tertiary_path_for_backend(wbf3_settings, "wbf") == y11_ckpt
    assert tertiary_path_for_backend(wbf3_settings, "yolo11s") is None

    guidance = summarize_bin_guidance(["plastic", "battery", "biological"])
    assert len(guidance) == 3

    # V16 yolo11s-p2 backend + automatic per-class threshold scaling
    p2_ckpt = tmp_path / "yolo11s_p2.pt"
    p2_ckpt.touch()
    p2_settings = parse_detection_settings(
        ["--backend", "yolo11s-p2", "--yolo11s-p2-detector", str(p2_ckpt)], {}
    )
    assert detector_problem(p2_settings) is None
    assert paths_for_backend(p2_settings, "yolo11s-p2") == (p2_ckpt, None)

    scaled = scaled_per_class_thresholds(
        (("plastic", 0.24), ("trash", 0.18)),
        slider_confidence=0.38,
        reference_confidence=0.28,
    )
    assert dict(scaled) == {"plastic": 0.34, "trash": 0.28}

    if DEFAULT_V16_THRESHOLDS_PATH.is_file():
        wbf_auto = parse_detection_settings(["--backend", "wbf"], {})
        assert len(wbf_auto.per_class_thresholds) == 10
        assert wbf_auto.thresholds_path == DEFAULT_V16_THRESHOLDS_PATH


def test_analyze_image_file_and_zip_archive() -> None:
    class FakeDetector:
        def detect_pil(self, image: Image.Image) -> DetectionResult:
            return DetectionResult(
                (Detection(7, "plastic", 0.88, BoundingBox(5, 5, 45, 45)),),
                image.width,
                image.height,
                8.0,
            )

    buf = io.BytesIO()
    Image.new("RGB", (60, 60), (200, 200, 200)).save(buf, format="PNG")
    service = DetectionService(FakeDetector())
    output = analyze_image_file("bottle.png", buf.getvalue(), service, style="highlight")
    assert len(output.result.detections) == 1
    assert count_rows(output.result) == [{"Loại rác": "Nhựa", "Số lượng": 1}]
    assert len(detection_rows(output.result)) == 1

    zipped = archive_annotated_images([output])
    with zipfile.ZipFile(io.BytesIO(zipped)) as archive:
        assert archive.namelist() == ["001_bottle_nhan_dien.png"]
        with Image.open(io.BytesIO(archive.read(archive.namelist()[0]))) as rendered:
            assert rendered.size == (60, 60)


def test_streamlit_uploads_and_download_buttons(monkeypatch) -> None:
    from src.detection.gemini_detector import GeminiBoxClassifierDetector, GeminiWasteDetector

    def _fake_gemini_call(self, rgb):
        return '[{"label": "glass", "box_2d": [100, 100, 800, 800], "confidence": 0.91}]'

    def _fake_box_classify(self, full_img, boxes, **kwargs):
        return {i: "glass" for i in range(len(boxes))}

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(GeminiWasteDetector, "_call_api", _fake_gemini_call)
    monkeypatch.setattr(GeminiBoxClassifierDetector, "_classify_crop_batch", _fake_box_classify)

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buffer, format="PNG")
    upload = ("sample.png", buffer.getvalue(), "image/png")
    entrypoint = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    monkeypatch.setattr(sys, "argv", [str(entrypoint), "--device", "cpu"])
    app = AppTest.from_file(entrypoint, default_timeout=25).run()
    expected_options = (
        [
            "WBF",
            "SSDLite320-MobileNetV3 (Mô hình chính)",
            "YOLOv8n (Mô hình đối chứng)",
        ]
        if HAS_V16_WBF_PAIR
        else [
            "WBF V15 (Hợp nhất tốt nhất)",
            "WBF",
            "SSDLite320-MobileNetV3 (Mô hình chính)",
            "YOLOv8n (Mô hình đối chứng)",
        ]
    )
    assert list(app.sidebar.selectbox[0].options) == expected_options
    assert list(app.selectbox(key="classify_backend").options) == ["MobileNetV3-Large"]
    assert len(app.sidebar.checkbox) == 0
    assert not any("Khung bao & ngưỡng tin cậy" in caption.value for caption in app.caption)
    app.session_state["detection-mode-note"] = (
        "Chế độ: Ngoại tuyến (Mô hình cục bộ — không có kết nối mạng hoặc thiếu GEMINI_API_KEY)."
    )
    app.run()
    assert not any("Chế độ: Ngoại tuyến" in item.value for item in app.markdown)
    app.file_uploader(key="classify_uploader").set_value(upload).run()
    assert app.subheader[0].value == "Kết quả phân loại: sample.png"

    app.file_uploader(key="detect_uploader").set_value([upload]).run()
    app.button[0].click().run()
    assert not app.exception
    assert {button.label for button in app.get("download_button")} == {
        "Tải gói nén (.ZIP)",
        "Tải ảnh kết quả (.PNG)",
        "Tải bảng phát hiện (.CSV)",
    }
    assert len(app.text_input) == 0

    # Switching to YOLOv8n (Mô hình đối chứng) also runs box-only Gemini re-classification cleanly
    app.sidebar.selectbox[0].select("YOLOv8n (Mô hình đối chứng)").run()
    app.button[0].click().run()
    assert not app.exception


def test_clipboard_paste_script_is_invisible_and_handles_paste() -> None:
    assert 'addEventListener("paste"' in CLIPBOARD_PASTE_HTML
    assert "Dán ảnh từ Clipboard" not in CLIPBOARD_PASTE_HTML
    assert "Hoặc dán link ảnh" not in CLIPBOARD_PASTE_HTML


def test_desktop_classifies_image_and_saves_history(qtbot, tmp_path: Path) -> None:
    sample = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), "white").save(sample)
    history = HistoryRepository(tmp_path / "history.sqlite3")
    predictor = WastePredictor(DEFAULT_CLASSIFIER_PATH, device="cpu")
    window = WasteClassifierWindow(predictor, history)
    qtbot.addWidget(window)
    window.start_image_prediction(sample)
    qtbot.waitUntil(lambda: window.status_label.text() == "Đã phân loại xong", timeout=15000)
    assert window.top_three.count() == 3
    assert history.list_recent(limit=1)[0].image_path == str(sample)
