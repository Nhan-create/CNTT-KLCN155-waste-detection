"""Bộ phát hiện rác thải YOLOv8n (Ultralytics) cho 10 nhóm rác chuẩn."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from src.detection.fusion import (
    suppress_cluster_boxes,
    suppress_coincident_cross_class,
    suppress_nested_same_class,
)
from src.detection.schema import DETECTION_CLASS_NAMES as CLASS_NAMES
from src.detection.types import BoundingBox, Detection, DetectionResult

SUPPORTED_YOLO_BACKENDS = ("yolov8n", "yolov8s", "yolo11n", "yolo11s", "yolo11s-p2", "yolo11m")


class DetectionError(RuntimeError):
    """Lỗi cấu hình hoặc suy luận của mô hình phát hiện vật thể."""


def _load_ultralytics_model(model_path: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise DetectionError(
            "Thiếu ultralytics. Hãy chạy: pip install -r requirements.txt"
        ) from error
    return YOLO(model_path, task="detect")


def _ordered_names(values: Mapping[int, str] | Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, Mapping):
        try:
            return tuple(str(values[index]) for index in range(len(values)))
        except KeyError as error:
            raise DetectionError(
                "Detector class indices must be contiguous from zero"
            ) from error
    return tuple(str(value) for value in values)


DEFAULT_IMAGE_SIZE = 640


def _checkpoint_train_imgsz(model: Any) -> int | None:
    """Đọc kích thước ảnh huấn luyện (imgsz) lưu trong checkpoint Ultralytics."""
    ckpt = getattr(model, "ckpt", None)
    train_args = ckpt.get("train_args") if isinstance(ckpt, Mapping) else None
    value = train_args.get("imgsz") if isinstance(train_args, Mapping) else None
    if isinstance(value, (list, tuple)) and value:
        value = max(value)
    try:
        size = int(value)
    except (TypeError, ValueError):
        return None
    return size if size > 0 else None


def _detect_yolo_variant(config: Mapping[str, Any]) -> str | None:
    filename = Path(str(config.get("yaml_file", ""))).stem.lower()
    scale = str(config.get("scale", "")).lower()
    if filename in SUPPORTED_YOLO_BACKENDS:
        return filename
    if filename == "yolo11-p2" and scale == "s":
        return "yolo11s-p2"
    if filename in ("yolov8", "yolo11") and scale in ("n", "s", "m"):
        return f"{filename}{scale}"
    if not filename:
        dims = (config.get("depth_multiple"), config.get("width_multiple"))
        if dims == (0.33, 0.25):
            return "yolov8n"
        if dims == (0.33, 0.50):
            return "yolov8s"
    return None


def validate_yolo_metadata(
    model: Any, *, expected_backend: str | None = None
) -> str:
    network = model.model
    config = network.yaml
    detected_variant = _detect_yolo_variant(config)
    if detected_variant is None:
        raise DetectionError(
            f"Checkpoint không dùng kiến trúc YOLO được hỗ trợ ({SUPPORTED_YOLO_BACKENDS})"
        )
    if expected_backend is not None and detected_variant != expected_backend:
        raise DetectionError(
            f"Checkpoint dùng kiến trúc {detected_variant}, không khớp backend {expected_backend}"
        )
    if _ordered_names(model.names) != CLASS_NAMES:
        raise DetectionError(f"Sai thứ tự 10 lớp của {detected_variant}")
    if config.get("nc", len(CLASS_NAMES)) != len(CLASS_NAMES):
        raise DetectionError(f"{detected_variant} phải có 10 lớp đầu ra")

    checkpoint = getattr(model, "ckpt", None)
    metadata = (
        getattr(network, "phase2_metadata", None)
        or (checkpoint.get("phase2_metadata") if isinstance(checkpoint, Mapping) else None)
        or {}
    )
    meta_backend = metadata.get("backend")
    if (
        meta_backend not in SUPPORTED_YOLO_BACKENDS
        or meta_backend != detected_variant
        or (expected_backend is not None and meta_backend != expected_backend)
        or metadata.get("trained") is not True
        or tuple(metadata.get("class_names", ())) != CLASS_NAMES
    ):
        raise DetectionError(
            f"Checkpoint {detected_variant} thiếu hoặc lệch thông tin huấn luyện 10 lớp"
        )
    return detected_variant


class WasteDetector:
    """Bộ phát hiện vật thể rác dùng mô hình Ultralytics YOLO (YOLOv8n/YOLOv8s/YOLO11)."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        device: str = "auto",
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.55,
        image_size: int | None = None,
        max_detections: int = 100,
        expected_backend: str | None = None,
        cross_class_iou_threshold: float | None = 0.75,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        if image_size is not None and image_size <= 0:
            raise ValueError("image_size must be positive")
        if max_detections <= 0:
            raise ValueError("max_detections must be positive")
        if expected_backend is not None and expected_backend not in SUPPORTED_YOLO_BACKENDS:
            raise ValueError(f"expected_backend must be one of {SUPPORTED_YOLO_BACKENDS}")
        self.model_path = Path(model_path)
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.max_detections = max_detections
        self.expected_backend = expected_backend
        self.cross_class_iou_threshold = cross_class_iou_threshold
        self._model_factory = model_factory or _load_ultralytics_model
        self._model: Any | None = None
        self.train_image_size: int | None = None
        self.loaded_backend: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def with_thresholds(
        self,
        *,
        confidence_threshold: float,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> WasteDetector:
        """Create a lightweight detector view sharing the loaded YOLO weights without reloading."""
        clone = WasteDetector(
            self.model_path,
            device=self.device,
            confidence_threshold=confidence_threshold,
            iou_threshold=self.iou_threshold if iou_threshold is None else iou_threshold,
            image_size=self.image_size,
            max_detections=self.max_detections if max_detections is None else max_detections,
            expected_backend=self.expected_backend,
            cross_class_iou_threshold=self.cross_class_iou_threshold,
            model_factory=self._model_factory,
        )
        clone._model = self._model
        clone.train_image_size = self.train_image_size
        clone.loaded_backend = self.loaded_backend
        return clone

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.model_path.is_file():
            raise DetectionError(f"Không tìm thấy detector: {self.model_path}")
        try:
            model = self._model_factory(str(self.model_path))
            self.loaded_backend = validate_yolo_metadata(
                model, expected_backend=self.expected_backend
            )
        except DetectionError:
            raise
        except Exception as error:
            raise DetectionError(f"Không đọc được checkpoint YOLO: {error}") from error
        self.train_image_size = _checkpoint_train_imgsz(model)
        if self.image_size is None:
            self.image_size = self.train_image_size or DEFAULT_IMAGE_SIZE
        self._model = model
        return model

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        """Chạy dự đoán YOLOv8n trên ảnh PIL (đã chuẩn hóa hướng xoay EXIF)."""
        model = self._ensure_loaded()
        prepared = ImageOps.exif_transpose(image).convert("RGB")
        width, height = prepared.size
        device = None if self.device == "auto" else self.device

        started = time.perf_counter()
        results = model.predict(
            source=np.asarray(prepared)[:, :, ::-1].copy(),
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            max_det=self.max_detections,
            nms=True,
            device=device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if len(results) != 1:
            raise DetectionError(
                f"Detector returned {len(results)} results for one image"
            )
        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return DetectionResult((), width, height, elapsed_ms)

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy()
        if not (len(xyxy) == len(confidences) == len(classes)):
            raise DetectionError("Detector returned inconsistent box tensors")

        detections: list[Detection] = []
        for coordinates, confidence, class_value in zip(
            xyxy, confidences, classes, strict=True
        ):
            class_index = int(class_value)
            if class_index < 0 or class_index >= len(CLASS_NAMES):
                raise DetectionError(
                    f"Detector returned invalid class index {class_index}"
                )
            if float(confidence) < self.confidence_threshold:
                continue
            box = BoundingBox(*(float(value) for value in coordinates)).clip(width, height)
            if box is None:
                continue
            detections.append(
                Detection(
                    class_index=class_index,
                    class_id=CLASS_NAMES[class_index],
                    confidence=float(confidence),
                    box=box,
                )
            )
        detections.sort(key=lambda row: (-row.confidence, row.class_index))
        if self.cross_class_iou_threshold is not None:
            detections = suppress_coincident_cross_class(
                detections,
                iou_threshold=self.cross_class_iou_threshold,
                max_detections=self.max_detections,
            )
        detections = suppress_cluster_boxes(detections)
        if self.confidence_threshold >= 0.15:
            detections = suppress_nested_same_class(detections)
        return DetectionResult(
            tuple(detections[: self.max_detections]), width, height, elapsed_ms
        )
