"""Giao diện Web Streamlit: Phân loại và phát hiện 10 nhóm rác thải sinh hoạt."""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import replace
from pathlib import Path

import streamlit as st

from src.app.classifier_service import MobileNetClassifier
from src.app.detection_logic import (
    analyze_image_file,
    archive_annotated_images,
    build_detection_pipeline,
    open_image,
)
from src.app.detection_service import DetectionService
from src.app.detection_settings import (
    DEFAULT_CLASSIFIER_PATH,
    DetectionWebSettings,
    detector_input_threshold,
    detector_problem,
    parse_detection_settings,
    paths_for_backend,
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

WEB_DETECTION_BACKENDS = ("ssdlite", "yolo11s", "wbf")

MODEL_NAMES = {
    "ssdlite": "SSDLite320 V13 (Nhẹ / Nhanh)",
    "yolo11s": "YOLO11s V13 (Đơn tốt nhất)",
    "wbf": "WBF V13 (Hợp nhất tốt nhất)",
    "yolov8n": "YOLOv8n V11 (Nhanh / Thực địa)",
    "yolov8s": "YOLOv8s V11 (Dung lượng lớn)",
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

    with st.sidebar:
        sidebar_backends = (
            WEB_DETECTION_BACKENDS
            if settings.backend in WEB_DETECTION_BACKENDS
            else (*WEB_DETECTION_BACKENDS, settings.backend)
        )
        # In interactive user sessions (device=='auto' & no explicit CLI --backend),
        # default to the strongest full ensemble (WBF + Adaptive SAHI + Smart Two-Stage)
        interactive_auto = (
            settings.device == "auto"
            and "--backend" not in sys.argv[1:]
            and settings.yolo11s_model_path.is_file()
        )
        initial_backend = "wbf" if interactive_auto and "wbf" in sidebar_backends else settings.backend
        initial_conf = 0.28 if interactive_auto and "--confidence-threshold" not in sys.argv[1:] else settings.confidence_threshold
        backend = st.selectbox(
            "Mô hình phát hiện",
            sidebar_backends,
            index=sidebar_backends.index(initial_backend),
            format_func=MODEL_NAMES.__getitem__,
        )
        confidence = st.slider(
            "Ngưỡng tin cậy", 0.0, 1.0, initial_conf, step=0.01
        )
        tiling = st.checkbox(
            "Cắt ô ảnh (SAHI)", value=True if interactive_auto else settings.enable_tiling
        )
        two_stage = st.checkbox(
            "Phân loại lại khung bao (Two-Stage)",
            value=True if interactive_auto else settings.enable_two_stage,
        )

    model_path, secondary_path = paths_for_backend(settings, backend)
    tertiary_path = tertiary_path_for_backend(settings, backend)
    auto_thr_file = Path(__file__).resolve().parent / "configs" / "detection_thresholds_calibrated.json"
    active_per_class = settings.per_class_thresholds
    if (
        interactive_auto
        and not active_per_class
        and auto_thr_file.is_file()
        and abs(confidence - initial_conf) < 1e-6
    ):
        from src.app.detection_settings import load_threshold_configuration

        active_per_class, _ = load_threshold_configuration(auto_thr_file)
    settings = replace(
        settings,
        backend=backend,
        model_path=model_path,
        secondary_model_path=secondary_path,
        tertiary_model_path=tertiary_path,
        confidence_threshold=confidence,
        per_class_thresholds=active_per_class,
        enable_tiling=tiling,
        enable_two_stage=two_stage,
    )
    tab_classify, tab_detect = st.tabs(["Phân loại đơn vật thể", "Phát hiện đa vật thể"])
    with tab_classify:
        classify_image(settings)
    with tab_detect:
        detect_images(settings)


def classify_image(settings: DetectionWebSettings) -> None:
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
    paths = [settings.model_path]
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
