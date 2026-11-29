from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from src.detection.coordinates import (
    ensure_exif_orientation,
    extract_context_square_crop,
    padded_crop_box,
)
from src.detection.fusion import (
    Detector,
    class_wise_nms,
    suppress_cluster_boxes,
    suppress_coincident_cross_class,
    suppress_nested_same_class,
)
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.types import Detection, DetectionResult


class BatchClassifier(Protocol):
    class_names: Sequence[str]

    def predict_proba(self, images: Sequence[Image.Image]) -> list[list[float]]: ...


def build_class_mapping(classifier_class_names: Sequence[str]) -> tuple[int, ...]:
    """Ánh xạ thứ tự lớp của bộ phân loại sang thứ tự 10 lớp phát hiện chuẩn."""
    names = [str(name).strip().lower() for name in classifier_class_names]
    if len(set(names)) != len(names):
        raise ValueError(f"classifier class_names contain duplicates: {names}")
    unknown = [name for name in names if name not in DETECTION_CLASS_NAMES]
    if unknown:
        raise ValueError(f"classifier class_names not in detection taxonomy: {unknown}")
    missing = [name for name in DETECTION_CLASS_NAMES if name not in names]
    if missing:
        raise ValueError(f"classifier is missing detection classes: {missing}")
    return tuple(DETECTION_CLASS_NAMES.index(name) for name in names)


class MobileNetBatchAdapter:
    """Bộ chuyển đổi giúp chạy suy luận theo lô (batch) trên MobileNetClassifier."""

    def __init__(self, classifier) -> None:
        self.classifier = classifier
        self.class_names = tuple(classifier.class_names)

    def predict_proba(self, images: Sequence[Image.Image]) -> list[list[float]]:
        import torch

        if not images:
            return []
        batch = torch.stack(
            [self.classifier.transform(image.convert("RGB")) for image in images]
        ).to(self.classifier.device)
        with torch.inference_mode():
            temp = self.classifier.temperature
            probs = torch.softmax(self.classifier.model(batch) / temp, dim=1).cpu()
        return probs.tolist()


@dataclass(frozen=True)
class RefinedDetection:
    detection: Detection
    detector_score: float
    classifier_prob: float
    detector_class_id: str
    top_k: tuple[tuple[str, float], ...]


class TwoStageDetector:
    """Phân loại lại từng khung dự đoán bằng MobileNetV3."""

    def __init__(
        self,
        detector: Detector,
        classifier: BatchClassifier,
        *,
        pad_ratio: float = 0.10,
        batch_size: int = 32,
        iou_threshold: float = 0.5,
        min_score: float = 0.0,
        top_k: int = 3,
        max_detections: int = 100,
        scoring_mode: str = "product",
        blend_weight: float = 0.55,
        detector_override_threshold: float = 0.70,
        classifier_override_floor: float = 0.50,
    ) -> None:
        if batch_size <= 0 or top_k <= 0 or max_detections <= 0:
            raise ValueError("batch_size, top_k and max_detections must be positive")
        if scoring_mode not in ("product", "blend"):
            raise ValueError("scoring_mode must be 'product' or 'blend'")
        if not all(
            0 <= value <= 1
            for value in (
                iou_threshold,
                min_score,
                blend_weight,
                detector_override_threshold,
                classifier_override_floor,
            )
        ):
            raise ValueError("Thresholds and blend_weight must lie in [0, 1]")
        if not math.isfinite(pad_ratio) or pad_ratio < 0:
            raise ValueError("pad_ratio must be finite and non-negative")
        self.detector = detector
        self.classifier = classifier
        self.mapping = build_class_mapping(classifier.class_names)
        self.pad_ratio = pad_ratio
        self.batch_size = batch_size
        self.iou_threshold = iou_threshold
        self.min_score = min_score
        self.top_k = top_k
        self.max_detections = max_detections
        self.scoring_mode = scoring_mode
        self.blend_weight = blend_weight
        self.detector_override_threshold = detector_override_threshold
        self.classifier_override_floor = classifier_override_floor
        self.last_details: tuple[RefinedDetection, ...] = ()

    def refine(self, image: Image.Image, proposals: Sequence[Detection]) -> list[RefinedDetection]:
        refined = {}
        for start in range(0, len(proposals), self.batch_size):
            batch = []
            crops = []
            for proposal in proposals[start : start + self.batch_size]:
                crop_img = extract_context_square_crop(image, proposal.box, self.pad_ratio)
                if crop_img is None:
                    crop_box = padded_crop_box(proposal.box, *image.size, self.pad_ratio)
                    if crop_box is not None:
                        crop_img = image.crop(crop_box)
                if crop_img is not None:
                    batch.append(proposal)
                    crops.append(crop_img)
            if not crops:
                continue

            probabilities = self.classifier.predict_proba(crops)
            det_to_cls_idx = {det_i: cls_i for cls_i, det_i in enumerate(self.mapping)}
            for proposal, row in zip(batch, probabilities, strict=True):
                if len(row) != len(self.mapping) or any(not 0 <= p <= 1 for p in row):
                    raise ValueError("Invalid classifier probabilities")
                ranks = sorted(range(len(row)), key=row.__getitem__, reverse=True)
                best = ranks[0]
                best_prob = float(row[best])
                mapped_best = self.mapping[best]
                det_prob_in_cls = float(row[det_to_cls_idx[proposal.class_index]])

                # Smart Guard:
                # 1. High-confidence detector with uncertain classifier -> keep detector untouched
                # 2. Classifier disagrees with detector -> only flip class when classifier is decisive
                #    (above override floor and clearly stronger than detector's own class probability)
                if (
                    proposal.confidence >= self.detector_override_threshold
                    and best_prob < self.classifier_override_floor
                ):
                    class_index = proposal.class_index
                    confidence = proposal.confidence
                elif mapped_best != proposal.class_index and (
                    best_prob < self.classifier_override_floor
                    or (best_prob - det_prob_in_cls) < 0.12
                    or (proposal.confidence >= 0.65 and best_prob < proposal.confidence - 0.12)
                ):
                    class_index = proposal.class_index
                    support_prob = max(det_prob_in_cls, proposal.confidence * 0.85)
                    if self.scoring_mode == "blend":
                        raw_blend = (
                            self.blend_weight * proposal.confidence
                            + (1 - self.blend_weight) * support_prob
                        )
                        confidence = min(raw_blend, proposal.confidence * 1.35)
                    else:
                        confidence = proposal.confidence * max(0.5, support_prob)
                else:
                    class_index = mapped_best
                    confidence = proposal.confidence * best_prob
                    if self.scoring_mode == "blend":
                        raw_blend = (
                            self.blend_weight * proposal.confidence
                            + (1 - self.blend_weight) * best_prob
                        )
                        confidence = min(raw_blend, proposal.confidence * 1.35)
                if confidence < self.min_score:
                    continue
                detection = Detection(
                    class_index, DETECTION_CLASS_NAMES[class_index], confidence, proposal.box
                )
                refined[id(detection)] = RefinedDetection(
                    detection=detection,
                    detector_score=proposal.confidence,
                    classifier_prob=best_prob,
                    detector_class_id=proposal.class_id,
                    top_k=tuple(
                        (DETECTION_CLASS_NAMES[self.mapping[index]], row[index])
                        for index in ranks[:self.top_k]
                    ),
                )

        survivors = class_wise_nms(
            [item.detection for item in refined.values()],
            iou_threshold=self.iou_threshold,
            max_detections=self.max_detections,
        )
        survivors = suppress_coincident_cross_class(
            survivors,
            iou_threshold=0.72,
            max_detections=self.max_detections,
        )
        survivors = suppress_cluster_boxes(survivors)
        survivors = suppress_nested_same_class(survivors)[: self.max_detections]
        return [refined[id(detection)] for detection in survivors]

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        self.last_details = ()
        prepared = ensure_exif_orientation(image)
        started = time.perf_counter()
        proposals = self.detector.detect_pil(prepared)
        if (proposals.image_width, proposals.image_height) != prepared.size:
            raise ValueError("Detector result size does not match the image")
        self.last_details = tuple(self.refine(prepared, proposals.detections))
        return DetectionResult(
            tuple(item.detection for item in self.last_details),
            *prepared.size,
            (time.perf_counter() - started) * 1000,
        )
