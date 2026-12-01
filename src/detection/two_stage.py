from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from src.detection.checkpoint import BACKGROUND_CLASS_NAME
from src.detection.coordinates import ensure_exif_orientation, padded_crop_box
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


def parse_classifier_taxonomy(
    classifier_class_names: Sequence[str],
) -> tuple[tuple[int, ...], int | None]:
    """Ánh xạ thứ tự lớp bộ phân loại (10 lớp hoặc 11 lớp kèm `background_not_waste`) sang 10 lớp chuẩn."""
    names = [str(name).strip().lower() for name in classifier_class_names]
    if len(set(names)) != len(names):
        raise ValueError(f"classifier class_names contain duplicates: {names}")
    bg_index = names.index(BACKGROUND_CLASS_NAME) if BACKGROUND_CLASS_NAME in names else None
    waste_names = [name for name in names if name != BACKGROUND_CLASS_NAME]
    unknown = [name for name in waste_names if name not in DETECTION_CLASS_NAMES]
    if unknown:
        raise ValueError(f"classifier class_names not in detection taxonomy: {unknown}")
    missing = [name for name in DETECTION_CLASS_NAMES if name not in waste_names]
    if missing:
        raise ValueError(f"classifier is missing detection classes: {missing}")
    mapping = tuple(
        -1 if name == BACKGROUND_CLASS_NAME else DETECTION_CLASS_NAMES.index(name)
        for name in names
    )
    return mapping, bg_index


def build_class_mapping(classifier_class_names: Sequence[str]) -> tuple[int, ...]:
    """Ánh xạ thứ tự lớp của bộ phân loại sang thứ tự 10 lớp phát hiện chuẩn (-1 cho background)."""
    mapping, _ = parse_classifier_taxonomy(classifier_class_names)
    return mapping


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


class EnsembleBatchClassifier:
    """Weighted ensemble over multiple local 10/11-class batch classifiers in canonical 10-class space."""

    def __init__(self, weighted_classifiers: Sequence[tuple[BatchClassifier, float]]) -> None:
        members: list[tuple[BatchClassifier, float, list[tuple[int, int]]]] = []
        total_w = 0.0
        for clf, weight in weighted_classifiers:
            w = float(weight)
            if w <= 0.0:
                continue
            names = [str(n).strip().lower() for n in getattr(clf, "class_names", ())]
            slots = [
                (col_idx, DETECTION_CLASS_NAMES.index(name))
                for col_idx, name in enumerate(names)
                if name in DETECTION_CLASS_NAMES
            ]
            if slots:
                members.append((clf, w, slots))
                total_w += w
        if not members or total_w <= 0.0:
            raise ValueError("EnsembleBatchClassifier requires at least one valid weighted classifier")
        self._members = tuple((clf, w / total_w, slots) for clf, w, slots in members)
        self.class_names = tuple(DETECTION_CLASS_NAMES)

    def predict_proba(self, images: Sequence[Image.Image]) -> list[list[float]]:
        if not images:
            return []
        n = len(images)
        num_c = len(DETECTION_CLASS_NAMES)
        accum = [[0.0] * num_c for _ in range(n)]
        for clf, norm_w, slots in self._members:
            rows = clf.predict_proba(images)
            for row_idx, row in enumerate(rows):
                vec = [0.0] * num_c
                wsum = 0.0
                for col_idx, canon_idx in slots:
                    if col_idx < len(row):
                        val = max(0.0, float(row[col_idx]))
                        vec[canon_idx] = val
                        wsum += val
                if wsum > 1e-6:
                    scale = norm_w / wsum
                    out_row = accum[row_idx]
                    for c_i in range(num_c):
                        out_row[c_i] += vec[c_i] * scale
        return accum


@dataclass(frozen=True)
class RefinedDetection:
    detection: Detection
    detector_score: float
    classifier_prob: float
    detector_class_id: str
    top_k: tuple[tuple[str, float], ...]
    background_prob: float = 0.0


class TwoStageDetector:
    """Phân loại lại / diệt báo giả (background_not_waste) từng khung dự đoán bằng MobileNetV3."""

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
        detector_override_threshold: float = 0.55,
        classifier_override_floor: float = 0.50,
        weak_proposal_damp_threshold: float = 0.22,
        background_reject_threshold: float = 0.42,
        strong_background_reject_threshold: float = 0.65,
        background_override_threshold: float = 0.72,
        reject_when_background_top1: bool = True,
        background_damp_strength: float = 0.45,
    ) -> None:
        if batch_size <= 0 or top_k <= 0 or max_detections <= 0:
            raise ValueError("batch_size, top_k and max_detections must be positive")
        if scoring_mode not in ("product", "blend", "filter"):
            raise ValueError("scoring_mode must be 'product', 'blend' or 'filter'")
        if not all(
            0 <= value <= 1
            for value in (
                iou_threshold,
                min_score,
                blend_weight,
                detector_override_threshold,
                classifier_override_floor,
                background_reject_threshold,
                strong_background_reject_threshold,
                background_override_threshold,
                background_damp_strength,
            )
        ):
            raise ValueError("Thresholds and blend_weight must lie in [0, 1]")
        if not math.isfinite(pad_ratio) or pad_ratio < 0:
            raise ValueError("pad_ratio must be finite and non-negative")
        self.detector = detector
        self.classifier = classifier
        self.mapping, self.background_index = parse_classifier_taxonomy(classifier.class_names)
        self._waste_indices = tuple(
            idx for idx, mapped in enumerate(self.mapping) if mapped >= 0
        )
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
        self.weak_proposal_damp_threshold = weak_proposal_damp_threshold
        self.background_reject_threshold = background_reject_threshold
        self.strong_background_reject_threshold = strong_background_reject_threshold
        self.background_override_threshold = background_override_threshold
        self.reject_when_background_top1 = reject_when_background_top1
        self.background_damp_strength = background_damp_strength
        self.last_details: tuple[RefinedDetection, ...] = ()
        self.last_rejected_background_count: int = 0

    def _should_reject_background(
        self, proposal_conf: float, bg_prob: float, best_waste_prob: float
    ) -> bool:
        if bg_prob >= self.strong_background_reject_threshold:
            return True
        if proposal_conf < self.background_override_threshold:
            if bg_prob >= self.background_reject_threshold:
                return True
            if self.reject_when_background_top1 and bg_prob >= best_waste_prob:
                return True
        return False

    def refine(self, image: Image.Image, proposals: Sequence[Detection]) -> list[RefinedDetection]:
        refined = {}
        self.last_rejected_background_count = 0
        for start in range(0, len(proposals), self.batch_size):
            batch = []
            crops = []
            for proposal in proposals[start : start + self.batch_size]:
                crop_box = padded_crop_box(proposal.box, *image.size, self.pad_ratio)
                if crop_box is not None:
                    batch.append(proposal)
                    crops.append(image.crop(crop_box))
            if not crops:
                continue

            probabilities = self.classifier.predict_proba(crops)
            for proposal, row in zip(batch, probabilities, strict=True):
                if len(row) != len(self.mapping) or any(not 0 <= p <= 1 for p in row):
                    raise ValueError("Invalid classifier probabilities")

                bg_prob = (
                    float(row[self.background_index])
                    if self.background_index is not None
                    else 0.0
                )
                ranks = sorted(self._waste_indices, key=row.__getitem__, reverse=True)
                best = ranks[0]
                best_prob = float(row[best])

                if self.background_index is not None and self._should_reject_background(
                    proposal.confidence, bg_prob, best_prob
                ):
                    self.last_rejected_background_count += 1
                    continue

                best_class_index = self.mapping[best]
                agrees = best_class_index == proposal.class_index
                if self.scoring_mode == "filter":
                    class_index = proposal.class_index
                    # Nhẹ nhàng giảm điểm nếu xác suất nền đáng kể nhưng giữ nguyên nhãn & recall của detector
                    damp = 1.0 - self.background_damp_strength * bg_prob if self.background_index is not None else 1.0
                    confidence = max(0.0, min(1.0, proposal.confidence * damp))
                elif (
                    proposal.confidence >= self.detector_override_threshold
                    and best_prob < self.classifier_override_floor
                ):
                    class_index = proposal.class_index
                    confidence = proposal.confidence
                else:
                    class_index = best_class_index
                    if self.scoring_mode == "blend":
                        blended = (
                            self.blend_weight * proposal.confidence
                            + (1 - self.blend_weight) * best_prob
                        )
                        if proposal.confidence < self.weak_proposal_damp_threshold:
                            geo = math.sqrt(max(0.0, proposal.confidence * best_prob))
                            if agrees:
                                confidence = min(blended, max(geo, 0.5 * (geo + blended)))
                            else:
                                confidence = min(blended, geo * 0.85)
                        else:
                            confidence = blended
                    else:
                        confidence = proposal.confidence * best_prob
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
                        for index in ranks[: self.top_k]
                    ),
                    background_prob=bg_prob,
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
