"""Thuật toán hợp nhất khung bao Weighted Boxes Fusion (WBF) và Non-Maximum Suppression (NMS)."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Protocol

from PIL import Image, ImageOps

from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.types import BoundingBox, Detection, DetectionResult


class Detector(Protocol):
    def detect_pil(self, image: Image.Image) -> DetectionResult: ...


def box_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def class_wise_nms(
    detections: Sequence[Detection],
    *,
    iou_threshold: float = 0.5,
    max_detections: int | None = None,
) -> list[Detection]:
    """Lọc NMS độc lập theo từng lớp (class_index), sắp xếp giảm dần theo độ tin cậy."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must lie in [0, 1]")
    ordered = sorted(detections, key=lambda d: (-d.confidence, d.class_index))
    kept: list[Detection] = []
    for candidate in ordered:
        if all(
            other.class_index != candidate.class_index
            or box_iou(other.box, candidate.box) <= iou_threshold
            for other in kept
        ):
            kept.append(candidate)
            if max_detections is not None and len(kept) >= max_detections:
                break
    return kept


def suppress_coincident_cross_class(
    detections: Sequence[Detection],
    *,
    iou_threshold: float = 0.72,
    max_detections: int | None = None,
) -> list[Detection]:
    """Loại bỏ các khung khác lớp chồng khít lên cùng một vật thể, giữ khung tin cậy nhất."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must lie in [0, 1]")
    ordered = sorted(detections, key=lambda d: (-d.confidence, d.class_index))
    kept: list[Detection] = []
    for candidate in ordered:
        if all(
            other.class_index == candidate.class_index
            or box_iou(other.box, candidate.box) < iou_threshold
            for other in kept
        ):
            kept.append(candidate)
            if max_detections is not None and len(kept) >= max_detections:
                break
    return kept


def box_containment(inner: BoundingBox, outer: BoundingBox) -> float:
    """Fraction of `inner` area that lies inside `outer`."""
    if inner.area <= 0:
        return 0.0
    ix1, iy1 = max(inner.x1, outer.x1), max(inner.y1, outer.y1)
    ix2, iy2 = min(inner.x2, outer.x2), min(inner.y2, outer.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / inner.area


def suppress_cluster_boxes(
    detections: Sequence[Detection],
    *,
    min_children: int = 2,
    containment_threshold: float = 0.75,
    child_iou_max: float = 0.40,
    max_child_area_ratio: float = 0.75,
    confidence_margin: float = 0.15,
) -> list[Detection]:
    """Loại bỏ khung bao cụm lớn nuốt trọn >=2 vật thể con tách biệt bên trong."""
    items = list(detections)
    if len(items) < min_children + 1:
        return items
    drop_indices: set[int] = set()
    for i, parent in enumerate(items):
        if parent.box.area <= 0:
            continue
        children = [
            other
            for j, other in enumerate(items)
            if j != i
            and other.box.area < max_child_area_ratio * parent.box.area
            and box_containment(other.box, parent.box) >= containment_threshold
        ]
        if len(children) < min_children:
            continue
        # Select mutually distinct children (not duplicates of each other)
        children.sort(key=lambda d: -d.confidence)
        distinct: list[Detection] = []
        for child in children:
            if all(box_iou(child.box, prev.box) < child_iou_max for prev in distinct):
                distinct.append(child)
        if len(distinct) >= min_children and parent.confidence <= distinct[0].confidence + confidence_margin:
            drop_indices.add(i)
    return [det for idx, det in enumerate(items) if idx not in drop_indices]


def suppress_nested_same_class(
    detections: Sequence[Detection],
    *,
    subpart_containment: float = 0.88,
    subpart_gap: float = 0.08,
    duplicate_containment: float = 0.60,
    duplicate_iou: float = 0.38,
    duplicate_gap: float = 0.15,
) -> list[Detection]:
    """Loại bỏ khung con cùng lớp (ví dụ nắp chai bên trong thân chai) và khung lặp lệch yếu hơn."""
    ordered = sorted(detections, key=lambda d: (-d.confidence, d.class_index))
    kept: list[Detection] = []
    for cand in ordered:
        duplicate = False
        for other in kept:
            if other.class_index != cand.class_index:
                continue
            cont = box_containment(cand.box, other.box)
            gap = other.confidence - cand.confidence
            if cont >= subpart_containment and gap >= subpart_gap:
                duplicate = True
                break
            if (
                cont >= duplicate_containment
                and box_iou(cand.box, other.box) >= duplicate_iou
                and gap >= duplicate_gap
            ):
                duplicate = True
                break
            if (
                cont >= 0.50
                and box_iou(cand.box, other.box) >= 0.35
                and gap >= 0.22
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def _snap_boxes_to_reference(
    fused_rows: list[Detection],
    reference_result: DetectionResult,
    *,
    width: int,
    height: int,
    iou_match: float = 0.50,
    alpha: float = 0.65,
) -> list[Detection]:
    """Kéo biên khung hợp nhất về phía mô hình độ phân giải cao để tránh khung 320px làm lệch cạnh."""
    snapped: list[Detection] = []
    for det in fused_rows:
        best_iou = 0.0
        best_box: BoundingBox | None = None
        for ref in reference_result.detections:
            if ref.class_index != det.class_index:
                continue
            ov = box_iou(det.box, ref.box)
            if ov > best_iou:
                best_iou = ov
                best_box = ref.box
        if best_box is not None and best_iou >= iou_match:
            blended = BoundingBox(
                alpha * best_box.x1 + (1.0 - alpha) * det.box.x1,
                alpha * best_box.y1 + (1.0 - alpha) * det.box.y1,
                alpha * best_box.x2 + (1.0 - alpha) * det.box.x2,
                alpha * best_box.y2 + (1.0 - alpha) * det.box.y2,
            ).clip(width, height)
            if blended is not None:
                snapped.append(
                    Detection(det.class_index, det.class_id, det.confidence, blended)
                )
                continue
        snapped.append(det)
    return snapped


def fuse_detections(
    results: Sequence[DetectionResult],
    *,
    weights: Sequence[float] = (1.0, 1.0),
    score_powers: Sequence[float] | None = None,
    iou_threshold: float = 0.55,
    confidence_threshold: float = 0.001,
    output_threshold: float = 0.0,
    max_detections: int = 100,
    cross_class_iou_threshold: float | None = 0.72,
    suppress_clusters: bool = True,
    coord_reference_index: int | None = None,
    coord_snap_alpha: float = 0.65,
) -> DetectionResult:
    """Hợp nhất các khung dự đoán từ nhiều mô hình bằng Weighted Boxes Fusion (WBF)."""
    if not results or len(results) != len(weights):
        raise ValueError("Provide one weight per detector result")
    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Fusion weights must be finite and positive")
    if score_powers is not None:
        if len(score_powers) != len(results):
            raise ValueError("Provide one score_power per detector result")
        if any(not math.isfinite(p) or p <= 0 for p in score_powers):
            raise ValueError("score_powers must be finite and positive")
    powers = tuple(1.0 for _ in results) if score_powers is None else tuple(float(p) for p in score_powers)
    for value in (iou_threshold, confidence_threshold, output_threshold):
        if not 0 <= value <= 1:
            raise ValueError("Fusion thresholds must lie in [0, 1]")
    if max_detections <= 0:
        raise ValueError("max_detections must be positive")

    width, height = results[0].image_width, results[0].image_height
    boxes_list, scores_list, labels_list = [], [], []
    for result, power in zip(results, powers, strict=True):
        if (result.image_width, result.image_height) != (width, height):
            raise ValueError("Cannot fuse boxes from different image dimensions")
        boxes, scores, labels = [], [], []
        for detection in result.detections:
            index = detection.class_index
            if index >= len(DETECTION_CLASS_NAMES) or detection.class_id != DETECTION_CLASS_NAMES[index]:
                raise ValueError(
                    f"Fusion requires the {len(DETECTION_CLASS_NAMES)}-class detection taxonomy"
                )
            box = detection.box
            if not (0 <= box.x1 < box.x2 <= width and 0 <= box.y1 < box.y2 <= height):
                raise ValueError("Fusion box is outside its original image")
            boxes.append([box.x1 / width, box.y1 / height, box.x2 / width, box.y2 / height])
            raw_score = min(1.0, max(0.0, float(detection.confidence)))
            scores.append(raw_score if power == 1.0 else (raw_score ** power))
            labels.append(index)
        boxes_list.append(boxes)
        scores_list.append(scores)
        labels_list.append(labels)

    from ensemble_boxes import weighted_boxes_fusion

    started = time.perf_counter()
    boxes, scores, labels = weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        weights=list(weights),
        iou_thr=iou_threshold,
        skip_box_thr=confidence_threshold,
        conf_type="avg",
        allows_overflow=False,
    )

    fused_rows: list[Detection] = []
    for box, score, label in zip(boxes, scores, labels, strict=True):
        if float(score) < output_threshold:
            continue
        raw_box = BoundingBox(
            float(box[0]) * width,
            float(box[1]) * height,
            float(box[2]) * width,
            float(box[3]) * height,
        )
        clipped = raw_box.clip(width, height)
        if clipped is None:
            continue
        label_idx = int(label)
        fused_rows.append(
            Detection(
                label_idx,
                DETECTION_CLASS_NAMES[label_idx],
                min(1.0, float(score)),
                clipped,
            )
        )

    fused_rows.sort(key=lambda d: -d.confidence)
    if (
        coord_reference_index is not None
        and 0 <= coord_reference_index < len(results)
        and 0.0 < coord_snap_alpha <= 1.0
    ):
        fused_rows = _snap_boxes_to_reference(
            fused_rows,
            results[coord_reference_index],
            width=width,
            height=height,
            alpha=coord_snap_alpha,
        )
    if cross_class_iou_threshold is not None:
        fused_rows = suppress_coincident_cross_class(
            fused_rows,
            iou_threshold=cross_class_iou_threshold,
            max_detections=max_detections,
        )
    if suppress_clusters:
        fused_rows = suppress_cluster_boxes(fused_rows)
    if output_threshold >= 0.15:
        fused_rows = suppress_nested_same_class(fused_rows)
    fused = tuple(fused_rows[:max_detections])
    elapsed = (time.perf_counter() - started) * 1000
    if all(result.inference_ms is not None for result in results):
        elapsed += sum(result.inference_ms for result in results if result.inference_ms is not None)
    return DetectionResult(fused, width, height, elapsed)


def fuse_consensus_detections(
    results: Sequence[DetectionResult],
    *,
    weights: Sequence[float] = (0.58, 0.88, 1.00),
    score_powers: Sequence[float] | None = None,
    coord_weights: Sequence[float] | None = None,
    single_factor: float = 0.75,
    agree_bonus: float = 0.22,
    iou_threshold: float = 0.55,
    confidence_threshold: float = 0.06,
    output_threshold: float = 0.0,
    max_detections: int = 100,
    cross_class_iou_threshold: float | None = 0.70,
    suppress_clusters: bool = True,
) -> DetectionResult:
    """Hợp nhất đa mô hình giữ recall (Damped Consensus WBF):
    - Không chia tụt điểm mô hình mạnh đi N lần khi chỉ 1 mô hình bắt được vật thể.
    - Giảm nhẹ nhiễu đơn lẻ bằng single_factor và cộng thưởng đồng thuận khi >=2 mô hình trùng khớp.
    - Ưu tiên tọa độ khung bao từ mô hình độ phân giải cao theo coord_weights.
    """
    if not results or len(results) != len(weights):
        raise ValueError("Provide one weight per detector result")
    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Fusion weights must be finite and positive")
    powers = (
        tuple(1.0 for _ in results)
        if score_powers is None
        else tuple(float(p) for p in score_powers)
    )
    if len(powers) != len(results) or any(not math.isfinite(p) or p <= 0 for p in powers):
        raise ValueError("score_powers must match detector count and be finite positive")
    c_weights = (
        tuple(float(w) for w in weights)
        if coord_weights is None
        else tuple(float(w) for w in coord_weights)
    )
    if len(c_weights) != len(results) or any(not math.isfinite(w) or w <= 0 for w in c_weights):
        raise ValueError("coord_weights must match detector count and be finite positive")
    for value in (iou_threshold, confidence_threshold, output_threshold):
        if not 0.0 <= value <= 1.0:
            raise ValueError("Fusion thresholds must lie in [0, 1]")
    if max_detections <= 0:
        raise ValueError("max_detections must be positive")

    width, height = results[0].image_width, results[0].image_height
    started = time.perf_counter()
    candidates: list[tuple[int, float, int, BoundingBox]] = []
    for model_idx, (result, scale, power) in enumerate(zip(results, weights, powers, strict=True)):
        if (result.image_width, result.image_height) != (width, height):
            raise ValueError("Cannot fuse boxes from different image dimensions")
        for det in result.detections:
            index = det.class_index
            if index >= len(DETECTION_CLASS_NAMES) or det.class_id != DETECTION_CLASS_NAMES[index]:
                raise ValueError(
                    f"Fusion requires the {len(DETECTION_CLASS_NAMES)}-class detection taxonomy"
                )
            if det.confidence < confidence_threshold:
                continue
            raw_score = min(1.0, max(0.0, float(det.confidence)))
            cal_score = min(1.0, float(scale) * (raw_score if power == 1.0 else (raw_score ** power)))
            if cal_score < 0.03:
                continue
            candidates.append((index, cal_score, model_idx, det.box))

    candidates.sort(key=lambda item: -item[1])
    clusters: list[dict] = []
    for cls_idx, cal_score, model_idx, box in candidates:
        best_cluster = None
        best_ov = 0.0
        for cluster in clusters:
            if cluster["cls"] != cls_idx:
                continue
            ov = box_iou(box, cluster["box"])
            if ov >= iou_threshold and ov > best_ov:
                best_ov = ov
                best_cluster = cluster
        if best_cluster is None:
            clusters.append(
                {"cls": cls_idx, "members": [(model_idx, cal_score, box)], "box": box}
            )
        else:
            best_cluster["members"].append((model_idx, cal_score, box))
            sw = sx1 = sy1 = sx2 = sy2 = 0.0
            for m_idx, m_score, m_box in best_cluster["members"]:
                wt = c_weights[m_idx] * max(0.05, m_score)
                sw += wt
                sx1 += wt * m_box.x1
                sy1 += wt * m_box.y1
                sx2 += wt * m_box.x2
                sy2 += wt * m_box.y2
            best_cluster["box"] = BoundingBox(sx1 / sw, sy1 / sw, sx2 / sw, sy2 / sw)

    fused_rows: list[Detection] = []
    for cluster in clusters:
        per_model: dict[int, float] = {}
        for m_idx, m_score, _ in cluster["members"]:
            if m_idx not in per_model or m_score > per_model[m_idx]:
                per_model[m_idx] = m_score
        ordered_scores = sorted(per_model.values(), reverse=True)
        if len(ordered_scores) == 1:
            fused_score = ordered_scores[0] * single_factor
        else:
            fused_score = min(0.99, ordered_scores[0] + agree_bonus * sum(ordered_scores[1:]))
        if fused_score < output_threshold:
            continue
        clipped = cluster["box"].clip(width, height)
        if clipped is None:
            continue
        cls_idx = cluster["cls"]
        fused_rows.append(
            Detection(cls_idx, DETECTION_CLASS_NAMES[cls_idx], min(1.0, fused_score), clipped)
        )

    fused_rows.sort(key=lambda d: -d.confidence)
    if cross_class_iou_threshold is not None:
        fused_rows = suppress_coincident_cross_class(
            fused_rows,
            iou_threshold=cross_class_iou_threshold,
            max_detections=max_detections,
        )
        # Also drop loose cross-class ghost boxes (e.g. coarse 320px box vs tight 640px consensus box)
        # when a much higher-confidence detection covers the same physical object.
        pruned_ghosts: list[Detection] = []
        for cand in fused_rows:
            is_ghost = False
            for strong in pruned_ghosts:
                if strong.class_index == cand.class_index:
                    continue
                gap = strong.confidence - cand.confidence
                if gap < 0.20:
                    continue
                ov = box_iou(strong.box, cand.box)
                max_cont = max(
                    box_containment(cand.box, strong.box),
                    box_containment(strong.box, cand.box),
                )
                if ov >= 0.54 or (ov >= 0.44 and max_cont >= 0.82):
                    is_ghost = True
                    break
            if not is_ghost:
                pruned_ghosts.append(cand)
        fused_rows = pruned_ghosts
    if suppress_clusters:
        fused_rows = suppress_cluster_boxes(fused_rows)
    if output_threshold >= 0.15:
        fused_rows = suppress_nested_same_class(fused_rows)
    fused = tuple(fused_rows[:max_detections])
    elapsed = (time.perf_counter() - started) * 1000.0
    if all(result.inference_ms is not None for result in results):
        elapsed += sum(result.inference_ms for result in results if result.inference_ms is not None)
    return DetectionResult(fused, width, height, elapsed)


class FusionDetector:
    """Bộ phát hiện kết hợp nhiều mô hình thành phần thông qua WBF hoặc Consensus WBF."""

    def __init__(
        self,
        detectors: Sequence[Detector],
        *,
        fusion_mode: str = "avg",
        **fusion_options,
    ) -> None:
        self.detectors = tuple(detectors)
        self.fusion_mode = fusion_mode
        self.fusion_options = fusion_options

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        prepared = ImageOps.exif_transpose(image).convert("RGB")
        outputs = [detector.detect_pil(prepared) for detector in self.detectors]
        if self.fusion_mode == "consensus":
            return fuse_consensus_detections(outputs, **self.fusion_options)
        return fuse_detections(outputs, **self.fusion_options)
