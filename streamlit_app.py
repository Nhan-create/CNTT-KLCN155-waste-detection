"""Giao diện Web Streamlit: Phân loại và phát hiện 10 nhóm rác thải sinh hoạt."""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import replace
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.app.classifier_service import MobileNetClassifier
from src.app.clipboard_paste import CLIPBOARD_PASTE_HTML
from src.app.detection_logic import (
    analyze_image_file,
    archive_annotated_images,
    build_detection_pipeline,
    open_image,
)
from src.app.detection_service import DetectionService
from src.app.detection_settings import (
    DEFAULT_CLASSIFIER_PATH,
    DEFAULT_V16_THRESHOLDS_PATH,
    HAS_V16_WBF_PAIR,
    DetectionWebSettings,
    detector_input_threshold,
    detector_problem,
    load_threshold_configuration,
    parse_detection_settings,
    paths_for_backend,
    scaled_per_class_thresholds,
    tertiary_path_for_backend,
)
from src.app.streamlit_results import (
    render_classification_result,
    render_detection_result,
    render_status,
)
from src.app.style import ICON_FREE_CSS, transparent_favicon

st.set_page_config(
    page_title="Nhận diện rác trong ảnh",
    page_icon=transparent_favicon(),
    layout="wide",
)
st.markdown(ICON_FREE_CSS, unsafe_allow_html=True)

WEB_DETECTION_BACKENDS = (
    ("gemini_hybrid", "gemini_ssdlite", "gemini_yolov8n")
    if HAS_V16_WBF_PAIR
    else ("wbf", "gemini_hybrid", "gemini_ssdlite", "gemini_yolov8n")
)

MODEL_NAMES = {
    "wbf": "WBF V16 (Hợp nhất tốt nhất)" if HAS_V16_WBF_PAIR else "WBF V15 (Hợp nhất tốt nhất)",
    "gemini_hybrid": "WBF",
    "gemini_ssdlite": "SSDLite320-MobileNetV3 (Mô hình chính)",
    "gemini_yolov8n": "YOLOv8n (Mô hình đối chứng)",
    "gemini": "Gemini VLM (API ngoài)",
    "yolo11s": "YOLO11s V16 (Đơn tốt nhất)" if HAS_V16_WBF_PAIR else "YOLO11s V15 (Đơn tốt nhất)",
    "yolo11s-p2": "YOLO11s-P2 V16 (Vật nhỏ)",
    "ssdlite": "SSDLite320-MobileNetV3 (Thuần cục bộ)",
    "yolov8n": "YOLOv8n (Thuần cục bộ)",
    "yolov8s": "YOLOv8s V11 (Dung lượng lớn)",
}

CLASSIFIER_MODEL_NAMES = {
    "mobilenet": "MobileNetV3-Large",
}

IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]


def checkpoint_version(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_mtime_ns, info.st_size


@st.cache_resource(show_spinner=False)
def cached_classifier(
    checkpoint_path: Path | str = DEFAULT_CLASSIFIER_PATH,
    device: str = "auto",
    checkpoint_version: tuple[int, int] | None = None,
) -> MobileNetClassifier:
    return MobileNetClassifier(checkpoint_path, device=device, prefer_onnx=False)


@st.cache_resource(show_spinner=False, max_entries=3)
def cached_detector(
    settings: DetectionWebSettings,
    checkpoint_versions: tuple[tuple[int, int], ...],
) -> DetectionService:
    from src.detection.factory import create_detector

    base = create_detector(
        settings.backend,
        settings.model_path,
        secondary_model_path=settings.secondary_model_path,
        tertiary_model_path=settings.tertiary_model_path,
        device=settings.device,
        confidence_threshold=detector_input_threshold(settings),
        iou_threshold=settings.iou_threshold,
        image_size=settings.image_size,
        max_detections=settings.max_detections,
        fusion_weights=settings.fusion_weights,
        fusion_score_powers=settings.fusion_score_powers,
        fusion_iou_threshold=settings.fusion_iou_threshold,
        fusion_input_threshold=settings.fusion_input_threshold,
        fusion_mode=settings.fusion_mode,
        fusion_single_factor=settings.fusion_single_factor,
        fusion_agree_bonus=settings.fusion_agree_bonus,
        fusion_coord_weights=settings.fusion_coord_weights,
    )
    classifier = None
    if settings.enable_two_stage:
        classifier = cached_classifier(
            settings.classifier_path, settings.device,
            checkpoint_version(settings.classifier_path),
        )
    # Pre-warm weights inside cache_resource so first-image latency reflects inference, not cold load
    _warmup_detector(base)
    return DetectionService(build_detection_pipeline(base, settings, classifier))


def _warmup_detector(detector) -> None:
    if hasattr(detector, "_ensure_loaded"):
        detector._ensure_loaded()
    for sub in getattr(detector, "detectors", ()):
        _warmup_detector(sub)


def main() -> None:
    st.title("Nhận diện rác trong ảnh")
    try:
        settings = parse_detection_settings(sys.argv[1:], os.environ)
    except (ValueError, SystemExit) as error:
        render_status(f"Cấu hình ứng dụng không hợp lệ. {error}", "error")
        st.stop()

    explicit_backend = (
        "--backend" in sys.argv[1:] or bool(os.environ.get("WASTE_DETECTOR_BACKEND"))
    )
    initial_backend = (
        settings.backend if explicit_backend else "gemini_ssdlite"
    )
    explicit_two_stage = (
        "--enable-two-stage" in sys.argv[1:] or bool(os.environ.get("WASTE_ENABLE_TWO_STAGE"))
    )
    initial_two_stage = (
        settings.enable_two_stage
        if explicit_two_stage
        else (HAS_V16_WBF_PAIR and initial_backend == "wbf")
    )

    with st.sidebar:
        sidebar_backends = (
            WEB_DETECTION_BACKENDS
            if initial_backend in WEB_DETECTION_BACKENDS
            else (*WEB_DETECTION_BACKENDS, initial_backend)
        )
        backend = st.selectbox(
            "Mô hình phát hiện",
            sidebar_backends,
            index=sidebar_backends.index(initial_backend),
            format_func=MODEL_NAMES.__getitem__,
        )
        confidence = st.slider(
            "Ngưỡng tin cậy", 0.0, 1.0, settings.confidence_threshold, step=0.01
        )
        tiling = st.checkbox("Cắt ô ảnh (SAHI)", value=settings.enable_tiling)
        two_stage = st.checkbox(
            "Phân loại lại khung bao (Two-Stage)", value=initial_two_stage
        )

    model_path, secondary_path = paths_for_backend(settings, backend)
    tertiary_path = tertiary_path_for_backend(settings, backend)
    active_per_class = settings.per_class_thresholds
    active_disabled = settings.disabled_classes
    active_thr_path = settings.thresholds_path
    if backend in ("wbf", "gemini_hybrid") and not active_per_class and DEFAULT_V16_THRESHOLDS_PATH.is_file():
        active_per_class, active_disabled = load_threshold_configuration(DEFAULT_V16_THRESHOLDS_PATH)
        active_thr_path = DEFAULT_V16_THRESHOLDS_PATH
    elif backend not in ("wbf", "gemini_hybrid") and active_thr_path == DEFAULT_V16_THRESHOLDS_PATH:
        active_per_class, active_disabled, active_thr_path = (), (), None

    if active_per_class:
        active_per_class = scaled_per_class_thresholds(
            active_per_class,
            slider_confidence=confidence,
            reference_confidence=settings.confidence_threshold,
        )

    settings = replace(
        settings,
        backend=backend,
        model_path=model_path,
        secondary_model_path=secondary_path,
        tertiary_model_path=tertiary_path,
        confidence_threshold=confidence,
        per_class_thresholds=active_per_class,
        disabled_classes=active_disabled,
        thresholds_path=active_thr_path,
        enable_tiling=tiling,
        enable_two_stage=two_stage,
    )
    components.html(CLIPBOARD_PASTE_HTML, height=0)
    tab_classify, tab_detect = st.tabs(["Phân loại đơn vật thể", "Phát hiện đa vật thể"])
    with tab_classify:
        classify_image(settings)
    with tab_detect:
        detect_images(settings)


def classify_image(settings: DetectionWebSettings) -> None:
    st.selectbox(
        "Mô hình phân loại đơn vật thể",
        ("mobilenet",),
        index=0,
        format_func=CLASSIFIER_MODEL_NAMES.__getitem__,
        key="classify_backend",
    )
    uploaded = st.file_uploader(
        "Chọn ảnh một vật thể", type=IMAGE_TYPES, key="classify_uploader"
    )
    if uploaded is None:
        return

    try:
        image = open_image(uploaded.getvalue())
        path = settings.classifier_path
        classifier = cached_classifier(path, settings.device, checkpoint_version(path))
        output = classifier.classify_pil(image)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        render_status(f"Lỗi phân loại ảnh. {error}", "error")
        return
    render_classification_result(image, output, uploaded.name)


def detect_images(settings: DetectionWebSettings) -> None:
    problem = detector_problem(settings)
    if problem:
        render_status(problem, "error")
    uploaded_files = st.file_uploader(
        "Chọn một hoặc nhiều ảnh", type=IMAGE_TYPES,
        accept_multiple_files=True, key="detect_uploader",
    )
    payloads = [(uploaded.name, uploaded.getvalue()) for uploaded in uploaded_files or []]
    signature = (
        settings,
        tuple((name, hashlib.sha256(payload).digest()) for name, payload in payloads),
    )
    if st.session_state.get("detection-inputs") != signature:
        st.session_state["detection-inputs"] = signature
        st.session_state["detection-results"] = []
        st.session_state["detection-errors"] = []

    if st.button("Phát hiện vị trí rác", type="primary", disabled=bool(problem or not payloads)):
        run_detection(settings, payloads)

    for error in st.session_state["detection-errors"]:
        render_status(error, "error")
    outputs = st.session_state["detection-results"]
    if outputs:
        st.download_button(
            "Tải gói nén (.ZIP)",
            data=archive_annotated_images(outputs),
            file_name="ket_qua_nhan_dien.zip",
            mime="application/zip",
            on_click="ignore",
        )
    for index, output in enumerate(outputs):
        render_detection_result(output, index)


def run_detection(settings: DetectionWebSettings, payloads: list[tuple[str, bytes]]) -> None:
    st.session_state["detection-results"] = []
    st.session_state["detection-errors"] = []
    paths: list[Path] = []
    if settings.backend != "gemini":
        paths.append(settings.model_path)
    if settings.secondary_model_path is not None:
        paths.append(settings.secondary_model_path)
    if settings.tertiary_model_path is not None:
        paths.append(settings.tertiary_model_path)
    if settings.enable_two_stage:
        paths.append(settings.classifier_path)
    try:
        service = cached_detector(settings, tuple(checkpoint_version(path) for path in paths))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        st.session_state["detection-errors"] = [f"Không thể nạp mô hình. {error}"]
        return

    outputs, errors = [], []
    progress = st.progress(0.0, text="Đang xử lý ảnh")
    for index, (name, payload) in enumerate(payloads, start=1):
        try:
            outputs.append(analyze_image_file(name, payload, service, style="highlight"))
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            errors.append(f"Không thể xử lý ảnh {name}. {error}")
        progress.progress(index / len(payloads), text=f"Đã xử lý {index}/{len(payloads)} ảnh")
    progress.empty()
    st.session_state["detection-results"] = outputs
    st.session_state["detection-errors"] = errors


if __name__ == "__main__":
    main()
