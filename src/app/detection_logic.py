"""Điều phối pipeline phát hiện đa vật thể, vẽ khung bao và tổng hợp thống kê cho giao diện Web."""

from __future__ import annotations

import io
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath

from PIL import Image, ImageOps, UnidentifiedImageError

from src.app.detection_service import DetectionService
from src.detection.types import BoundingBox, Detection, DetectionResult
from src.detection.visualization import detection_label, draw_detections


class DetectionMediaError(RuntimeError):
    pass


@dataclass(frozen=True)
class ImageDetectionOutput:
    original_name: str
    result: DetectionResult
    annotated_png: bytes
    processing_ms: float
    details: tuple = ()


def detection_rows(result: DetectionResult, details: tuple = ()) -> list[dict[str, object]]:
    rows = [
        {
            "Loại rác": detection_label(row.class_id),
            "Độ tin cậy": f"{row.confidence:.1%}",
            "Vị trí (x1, y1, x2, y2)": (
                f"({row.box.x1:.0f}, {row.box.y1:.0f}, "
                f"{row.box.x2:.0f}, {row.box.y2:.0f})"
            ),
        }
        for row in result.detections
    ]
    if details and len(details) == len(rows):
        for row, item in zip(rows, details, strict=True):
            row["Điểm phát hiện"] = f"{item.detector_score:.1%}"
            row["Xác suất phân loại"] = f"{item.classifier_prob:.1%}"
            row["Top-3 phân loại"] = ", ".join(
                f"{detection_label(class_id)} {prob:.0%}" for class_id, prob in item.top_k
            )
    return rows


def class_threshold_keep_indices(
    result: DetectionResult,
    default_threshold: float,
    per_class: dict[str, float],
    disabled_classes: tuple[str, ...] = (),
) -> list[int]:
    return [
        index
        for index, row in enumerate(result.detections)
        if row.class_id not in disabled_classes
        and row.confidence >= per_class.get(row.class_id, default_threshold)
    ]


def apply_class_thresholds(
    result: DetectionResult,
    default_threshold: float,
    per_class: dict[str, float],
    disabled_classes: tuple[str, ...] = (),
) -> DetectionResult:
    """Lọc các dự đoán có điểm số đạt ngưỡng của lớp tương ứng (hoặc ngưỡng mặc định)."""
    keep = class_threshold_keep_indices(
        result, default_threshold, per_class, disabled_classes
    )
    return DetectionResult(
        tuple(result.detections[i] for i in keep),
        result.image_width,
        result.image_height,
        result.inference_ms,
    )


class PerClassThresholdDetector:
    """Bộ lọc ngưỡng tin cậy theo từng lớp áp dụng ở bước cuối của pipeline."""

    def __init__(
        self,
        detector,
        default_threshold: float,
        per_class_thresholds: tuple[tuple[str, float], ...] = (),
        disabled_classes: tuple[str, ...] = (),
    ) -> None:
        self.detector = detector
        self.default_threshold = default_threshold
        self.per_class = dict(per_class_thresholds)
        self.disabled_classes = disabled_classes
        self.last_details: tuple = ()

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        self.last_details = ()
        result = self.detector.detect_pil(image)
        details = tuple(getattr(self.detector, "last_details", ()) or ())
        keep = class_threshold_keep_indices(
            result, self.default_threshold, self.per_class, self.disabled_classes
        )
        kept_dets = [result.detections[i] for i in keep]
        kept_details = (
            [details[i] for i in keep]
            if len(details) == len(result.detections)
            else []
        )
        self.last_details = tuple(kept_details)
        return DetectionResult(
            tuple(kept_dets),
            result.image_width,
            result.image_height,
            result.inference_ms,
        )


def build_detection_pipeline(base_detector, settings, classifier=None):
    """Lắp ráp chuỗi xử lý phát hiện: Base Detector -> Tiling -> Two-Stage -> Per-Class Threshold."""
    if not (
        settings.enable_tiling
        or settings.enable_two_stage
        or settings.per_class_thresholds
        or settings.disabled_classes
    ):
        return base_detector

    detector = base_detector
    if settings.enable_tiling:
        from src.detection.gemini_detector import (
            GeminiBoxClassifierDetector,
            GeminiHybridDetector,
            GeminiWasteDetector,
        )
        from src.detection.tiling import TiledDetector

        if isinstance(detector, (GeminiHybridDetector, GeminiBoxClassifierDetector)):
            tiled_local = TiledDetector(
                detector.local_detector,
                tile_size=settings.tile_size,
                overlap=settings.tile_overlap,
                iou_threshold=settings.iou_threshold,
                max_detections=settings.max_detections,
            )
            detector = detector.with_local_detector(tiled_local)
        elif not isinstance(detector, GeminiWasteDetector):
            detector = TiledDetector(
                detector,
                tile_size=settings.tile_size,
                overlap=settings.tile_overlap,
                iou_threshold=settings.iou_threshold,
                max_detections=settings.max_detections,
            )
    if settings.enable_two_stage:
        from src.detection.two_stage import MobileNetBatchAdapter, TwoStageDetector

        if classifier is None:
            from src.app.classifier_service import MobileNetClassifier

            classifier = MobileNetBatchAdapter(
                MobileNetClassifier(
                    settings.classifier_path,
                    device=settings.device,
                    prefer_onnx=False,
                )
            )
        elif not hasattr(classifier, "predict_proba"):
            classifier = MobileNetBatchAdapter(classifier)
        detector = TwoStageDetector(
            detector,
            classifier,
            pad_ratio=settings.two_stage_padding,
            iou_threshold=settings.iou_threshold,
            max_detections=settings.max_detections,
            scoring_mode=settings.two_stage_scoring_mode,
            blend_weight=settings.two_stage_blend_weight,
            background_reject_threshold=settings.two_stage_background_reject_threshold,
            strong_background_reject_threshold=settings.two_stage_strong_background_reject_threshold,
            background_override_threshold=settings.two_stage_background_override_threshold,
            reject_when_background_top1=settings.two_stage_reject_when_background_top1,
            background_damp_strength=settings.two_stage_background_damp_strength,
        )
    return PerClassThresholdDetector(
        detector,
        settings.confidence_threshold,
        settings.per_class_thresholds,
        settings.disabled_classes,
    )


def count_rows(result: DetectionResult) -> list[dict[str, object]]:
    counts = Counter(detection.class_id for detection in result.detections)
    return [
        {"Loại rác": detection_label(class_id), "Số lượng": count}
        for class_id, count in sorted(counts.items())
    ]


def annotated_filename(original_name: str) -> str:
    stem = PurePosixPath(original_name.replace("\\", "/")).stem
    return f"{stem or 'anh'}_nhan_dien.png"


def _scale_result_for_preview(
    result: DetectionResult, target_width: int, target_height: int
) -> DetectionResult:
    if (result.image_width, result.image_height) == (target_width, target_height):
        return result
    sx = target_width / max(1, result.image_width)
    sy = target_height / max(1, result.image_height)
    scaled = tuple(
        Detection(
            d.class_index,
            d.class_id,
            d.confidence,
            BoundingBox(d.box.x1 * sx, d.box.y1 * sy, d.box.x2 * sx, d.box.y2 * sy),
        )
        for d in result.detections
    )
    return DetectionResult(scaled, target_width, target_height, result.inference_ms)


def analyze_image_file(
    filename: str,
    payload: bytes,
    service: DetectionService,
    style: str = "box",
    max_preview_side: int | None = 1440,
) -> ImageDetectionOutput:
    started = time.perf_counter()
    image = open_image(payload)
    result, details = service.detect_with_details(image)
    if len(details) != len(result.detections):
        details = ()
    preview_img = image
    preview_result = result
    if max_preview_side is not None and max(image.size) > max_preview_side:
        preview_img = image.copy()
        preview_img.thumbnail((max_preview_side, max_preview_side), Image.Resampling.BILINEAR)
        preview_result = _scale_result_for_preview(result, *preview_img.size)
    annotated = draw_detections(preview_img, preview_result, style=style)
    buffer = io.BytesIO()
    annotated.save(buffer, format="PNG", compress_level=1)
    return ImageDetectionOutput(
        original_name=filename,
        result=result,
        annotated_png=buffer.getvalue(),
        processing_ms=(time.perf_counter() - started) * 1000,
        details=details,
    )


def archive_annotated_images(outputs: list[ImageDetectionOutput]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, output in enumerate(outputs, start=1):
            archive.writestr(
                f"{index:03d}_{annotated_filename(output.original_name)}",
                output.annotated_png,
            )
    return buffer.getvalue()


def open_image(payload: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(payload)) as opened:
            opened.load()
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError) as error:
        raise DetectionMediaError(
            "Không thể đọc ảnh. Hãy dùng JPEG, PNG, WebP hoặc BMP hợp lệ."
        ) from error
    return image
