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
    DEFAULT_CLASSIFIER_V16_PATH,
    DEFAULT_CLASSIFIER_V17_PATH,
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
    "mobilenet": (
        "EfficientNetV2-S (V17)"
        if DEFAULT_CLASSIFIER_V17_PATH.is_file()
        else "MobileNetV3-Large"
    ),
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


LOCAL_BACKEND_FOR_HYBRID = {
    "gemini_ssdlite": "ssdlite",
    "gemini_yolov8n": "yolov8n",
    "gemini_hybrid": "wbf",
}


@st.cache_resource(show_spinner=False, max_entries=6)
def cached_local_detector(
    local_backend: str,
    model_path: Path,
    secondary_model_path: Path | None,
    tertiary_model_path: Path | None,
    device: str,
    image_size: int | None,
    fusion_weights: tuple[float, ...],
    fusion_score_powers: tuple[float, ...],
    fusion_iou_threshold: float,
    fusion_input_threshold: float,
    fusion_mode: str,
    fusion_single_factor: float,
    fusion_agree_bonus: float,
    fusion_coord_weights: tuple[float, ...],
    checkpoint_versions: tuple[tuple[int, int], ...],
):
    """Cache loaded PyTorch/YOLO weights independent of UI threshold/tiling toggles."""
    from PIL import Image
    from src.detection.factory import create_detector

    local = create_detector(
        local_backend,
        model_path,
        secondary_model_path=secondary_model_path,
        tertiary_model_path=tertiary_model_path,
        device=device,
        confidence_threshold=0.25,
        iou_threshold=0.55,
        image_size=image_size,
        max_detections=100,
        fusion_weights=fusion_weights,
        fusion_score_powers=fusion_score_powers,
        fusion_iou_threshold=fusion_iou_threshold,
        fusion_input_threshold=fusion_input_threshold,
        fusion_mode=fusion_mode,
        fusion_single_factor=fusion_single_factor,
        fusion_agree_bonus=fusion_agree_bonus,
        fusion_coord_weights=fusion_coord_weights,
    )
    _warmup_detector(local)
    # Run one tiny dummy forward pass inside cache_resource so CUDA JIT compiles once, not on user click.
    try:
        local.detect_pil(Image.new("RGB", (64, 64), (128, 128, 128)))
    except Exception:
        pass
    return local


class _LazyOfflineClassifier:
    """Lazily loads the cached local offline crop classifier (V17 EfficientNetV2-S + V16 MobileNetV3 ensemble)."""

    def __init__(self, checkpoint_path: Path, device: str) -> None:
        self._checkpoint_path = checkpoint_path
        self._device = device
        self._adapter = None

    def _ensure_adapter(self):
        if self._adapter is None:
            from src.detection.two_stage import EnsembleBatchClassifier, MobileNetBatchAdapter

            if (
                self._checkpoint_path == DEFAULT_CLASSIFIER_V17_PATH
                and DEFAULT_CLASSIFIER_V17_PATH.is_file()
                and DEFAULT_CLASSIFIER_V16_PATH.is_file()
            ):
                clf_v17 = cached_classifier(
                    DEFAULT_CLASSIFIER_V17_PATH,
                    self._device,
                    checkpoint_version(DEFAULT_CLASSIFIER_V17_PATH),
                )
                clf_v16 = cached_classifier(
                    DEFAULT_CLASSIFIER_V16_PATH,
                    self._device,
                    checkpoint_version(DEFAULT_CLASSIFIER_V16_PATH),
                )
                self._adapter = EnsembleBatchClassifier(
                    [
                        (MobileNetBatchAdapter(clf_v17), 0.60),
                        (MobileNetBatchAdapter(clf_v16), 0.40),
                    ]
                )
            else:
                clf = cached_classifier(
                    self._checkpoint_path,
                    self._device,
                    checkpoint_version(self._checkpoint_path),
                )
                self._adapter = MobileNetBatchAdapter(clf)
        return self._adapter

    @property
    def class_names(self):
        return self._ensure_adapter().class_names

    def predict_proba(self, images):
        return self._ensure_adapter().predict_proba(images)


def cached_detector(
    settings: DetectionWebSettings,
    checkpoint_versions: tuple[tuple[int, int], ...],
) -> DetectionService:
    """Assemble a DetectionService reusing cached weights (0 ms reload on slider/checkbox changes)."""
    from src.detection.factory import create_detector, wrap_with_gemini
    from src.detection.fusion import FusionDetector

    input_thr = detector_input_threshold(settings)
    if settings.backend == "gemini":
        base = create_detector(
            "gemini",
            settings.model_path,
            confidence_threshold=input_thr,
            max_detections=settings.max_detections,
        )
    else:
        local_backend = LOCAL_BACKEND_FOR_HYBRID.get(settings.backend, settings.backend)
        local_versions = (
            checkpoint_versions[:-1] if settings.enable_two_stage else checkpoint_versions
        )
        local = cached_local_detector(
            local_backend,
            settings.model_path,
            settings.secondary_model_path,
            settings.tertiary_model_path,
            settings.device,
            settings.image_size,
            settings.fusion_weights,
            settings.fusion_score_powers,
            settings.fusion_iou_threshold,
            settings.fusion_input_threshold,
            settings.fusion_mode,
            settings.fusion_single_factor,
            settings.fusion_agree_bonus,
            settings.fusion_coord_weights,
            local_versions,
        )
        if hasattr(local, "with_thresholds"):
            local = local.with_thresholds(
                confidence_threshold=input_thr,
                iou_threshold=settings.iou_threshold,
                max_detections=settings.max_detections,
            )
        elif isinstance(local, FusionDetector):
            opts = dict(local.fusion_options)
            opts["output_threshold"] = input_thr
            opts["max_detections"] = settings.max_detections
            local = FusionDetector(local.detectors, fusion_mode=local.fusion_mode, **opts)
        if settings.backend in LOCAL_BACKEND_FOR_HYBRID:
            offline_clf = (
                _LazyOfflineClassifier(settings.classifier_path, settings.device)
                if settings.classifier_path.is_file()
                else None
            )
            base = wrap_with_gemini(
                settings.backend,
                local,
                confidence_threshold=input_thr,
                max_detections=settings.max_detections,
                offline_classifier=offline_clf,
            )
        else:
            base = local

    classifier = None
    if settings.enable_two_stage:
        classifier = cached_classifier(
            settings.classifier_path,
            settings.device,
            checkpoint_version(settings.classifier_path),
        )
    return DetectionService(build_detection_pipeline(base, settings, classifier))


def _warmup_detector(detector) -> None:
    if hasattr(detector, "_ensure_loaded"):
        detector._ensure_loaded()
    for sub in getattr(detector, "detectors", ()):
        _warmup_detector(sub)


def _find_gemini_detector(detector):
    """Unwrap pipeline decorators to locate GeminiWasteDetector, GeminiHybridDetector, or GeminiBoxClassifierDetector."""
    from src.detection.gemini_detector import (
        GeminiBoxClassifierDetector,
        GeminiHybridDetector,
        GeminiWasteDetector,
    )

    current = detector
    for _ in range(6):
        if current is None:
            return None
        if isinstance(current, (GeminiWasteDetector, GeminiHybridDetector, GeminiBoxClassifierDetector)):
            return current
        current = getattr(current, "detector", None)
    return None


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
        enable_two_stage=initial_two_stage,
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
        st.session_state["detection-mode-note"] = ""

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
    gemini_det = _find_gemini_detector(service.detector)
    if gemini_det is not None and len(payloads) > 1:
        from src.detection.gemini_detector import GeminiBoxClassifierDetector, GeminiHybridDetector

        preopen = []
        for _, payload in payloads:
            try:
                preopen.append(open_image(payload))
            except Exception:
                pass
        if len(preopen) > 1:
            if isinstance(gemini_det, GeminiBoxClassifierDetector):
                import concurrent.futures

                local_jobs = []
                for im in preopen:
                    try:
                        local_res = gemini_det.local_detector.detect_pil(im)
                        if local_res.detections:
                            local_jobs.append((im, local_res.detections))
                    except Exception:
                        pass
                if len(local_jobs) > 1:
                    def _warm_box_cls(job):
                        try:
                            gemini_det.classify_boxes(job[0], job[1])
                        except Exception:
                            pass

                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=min(4, len(local_jobs))
                    ) as pool:
                        list(pool.map(_warm_box_cls, local_jobs))
            elif isinstance(gemini_det, GeminiHybridDetector):
                gemini_det.gemini_detector.prefill_cache(preopen, max_workers=min(4, len(preopen)))
            else:
                gemini_det.prefill_cache(preopen, max_workers=min(4, len(preopen)))
    modes_seen: set[str] = set()
    for index, (name, payload) in enumerate(payloads, start=1):
        try:
            outputs.append(analyze_image_file(name, payload, service, style="highlight"))
            if gemini_det is not None:
                mode = getattr(gemini_det, "last_execution_mode", "")
                if mode:
                    modes_seen.add(mode)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            errors.append(f"Không thể xử lý ảnh {name}. {error}")
        progress.progress(index / len(payloads), text=f"Đã xử lý {index}/{len(payloads)} ảnh")
    progress.empty()
    mode_note = ""
    if "offline_local" in modes_seen:
        mode_note = (
            "Chế độ: Ngoại tuyến (Mô hình cục bộ — không có kết nối mạng hoặc thiếu GEMINI_API_KEY)."
        )
    elif "offline_cache" in modes_seen and "online_gemini" not in modes_seen:
        mode_note = "Chế độ: Ngoại tuyến (Dùng kết quả Gemini đã lưu cache cục bộ)."
    elif "online_gemini" in modes_seen:
        mode_note = "Chế độ: Online (Gemini API)."
    st.session_state["detection-mode-note"] = mode_note
    st.session_state["detection-results"] = outputs
    st.session_state["detection-errors"] = errors


if __name__ == "__main__":
    main()
