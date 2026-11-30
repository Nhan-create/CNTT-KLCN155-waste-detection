from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from PIL import Image

from src.detection.coordinates import ensure_exif_orientation, tile_to_image
from src.detection.fusion import (
    Detector,
    box_iou,
    class_wise_nms,
    fuse_detections,
    suppress_cluster_boxes,
    suppress_coincident_cross_class,
)
from src.detection.types import BoundingBox, Detection, DetectionResult


@dataclass(frozen=True)
class TileWindow:
    """Tọa độ ô cắt trong không gian ảnh gốc: [x0, x1) x [y0, y1)."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def _axis_starts(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    stride = max(1, int(round(tile * (1.0 - overlap))))
    starts = list(range(0, length - tile, stride))
    last = length - tile
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def compute_tiles(
    width: int, height: int, tile_size: int = 640, overlap: float = 0.2
) -> list[TileWindow]:
    """Tạo danh sách các ô cắt chồng lấp phủ kín ảnh có kích thước width x height."""
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must lie in [0, 1)")
    tiles = []
    for y0 in _axis_starts(height, tile_size, overlap):
        for x0 in _axis_starts(width, tile_size, overlap):
            tiles.append(
                TileWindow(x0, y0, min(width, x0 + tile_size), min(height, y0 + tile_size))
            )
    return tiles


def box_ios(a: BoundingBox, b: BoundingBox) -> float:
    """Intersection over Smaller area (IOS), dùng cho Non-Maximum Merging ở biên ô SAHI."""
    smaller = min(a.area, b.area)
    if smaller <= 0:
        return 0.0
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / smaller


def _touches_interior_seam(
    box: BoundingBox, tile: TileWindow, img_w: int, img_h: int, tol: float = 6.0
) -> bool:
    """Kiểm tra khung có chạm cạnh trong của ô cắt (nguy cơ bị cắt đôi vật thể ở rìa ô)."""
    return (
        (tile.x0 > 0 and box.x1 <= tile.x0 + tol)
        or (tile.x1 < img_w and box.x2 >= tile.x1 - tol)
        or (tile.y0 > 0 and box.y1 <= tile.y0 + tol)
        or (tile.y1 < img_h and box.y2 >= tile.y1 - tol)
    )


def non_maximum_merging(
    detections: Sequence[Detection],
    *,
    iou_threshold: float = 0.45,
    ios_threshold: float = 0.48,
    contain_ios_threshold: float = 0.72,
    border_flags: Sequence[bool] | None = None,
    max_detections: int | None = None,
) -> list[Detection]:
    """Non-Maximum Merging (NMM) gộp khung cùng lớp ở rìa ô SAHI thành khung nguyên vẹn.

    - Khung trùng IoU >= iou_threshold hoặc bị bao mạnh (IoS >= contain_ios_threshold) được gộp.
    - Hai nửa vật thể chạm biên trong của ô cắt (border_flags) có IoS >= ios_threshold & IoU >= 0.20
      được hợp nhất bằng union để tránh cắt đôi túi rác / thùng carton ở rìa ô.
    """
    if not 0.0 <= iou_threshold <= 1.0 or not 0.0 <= ios_threshold <= 1.0:
        raise ValueError("iou_threshold and ios_threshold must lie in [0, 1]")
    if border_flags is not None and len(border_flags) != len(detections):
        raise ValueError("border_flags must match detections length")

    indexed = [
        (det, False if border_flags is None else bool(border_flags[i]))
        for i, det in enumerate(detections)
    ]
    indexed.sort(key=lambda item: (-item[0].confidence, item[0].class_index))

    clusters: list[dict] = []
    for cand, is_border in indexed:
        best_cluster = None
        best_score = -1.0
        for cluster in clusters:
            if cluster["class_index"] != cand.class_index:
                continue
            cbox = cluster["box"]
            ov_iou = box_iou(cand.box, cbox)
            ov_ios = box_ios(cand.box, cbox)
            seam_pair = is_border or cluster["has_border"]
            matched = (
                ov_iou >= iou_threshold
                or (ov_ios >= contain_ios_threshold and ov_iou >= 0.22)
                or (seam_pair and ov_ios >= ios_threshold and ov_iou >= 0.20)
            )
            if matched and (ov_iou + ov_ios) > best_score:
                best_score = ov_iou + ov_ios
                best_cluster = cluster

        if best_cluster is None:
            clusters.append(
                {
                    "class_index": cand.class_index,
                    "class_id": cand.class_id,
                    "confidence": cand.confidence,
                    "box": cand.box,
                    "weight_sum": max(0.05, cand.confidence),
                    "has_border": is_border,
                }
            )
        else:
            cbox = best_cluster["box"]
            if is_border or best_cluster["has_border"]:
                merged_box = BoundingBox(
                    min(cbox.x1, cand.box.x1),
                    min(cbox.y1, cand.box.y1),
                    max(cbox.x2, cand.box.x2),
                    max(cbox.y2, cand.box.y2),
                )
            else:
                w_old = best_cluster["weight_sum"]
                w_new = max(0.05, cand.confidence)
                w_tot = w_old + w_new
                merged_box = BoundingBox(
                    (cbox.x1 * w_old + cand.box.x1 * w_new) / w_tot,
                    (cbox.y1 * w_old + cand.box.y1 * w_new) / w_tot,
                    (cbox.x2 * w_old + cand.box.x2 * w_new) / w_tot,
                    (cbox.y2 * w_old + cand.box.y2 * w_new) / w_tot,
                )
                best_cluster["weight_sum"] = w_tot
            best_cluster["box"] = merged_box
            best_cluster["confidence"] = max(best_cluster["confidence"], cand.confidence)
            best_cluster["has_border"] = best_cluster["has_border"] or is_border

    merged = [
        Detection(c["class_index"], c["class_id"], c["confidence"], c["box"])
        for c in clusters
    ]
    merged.sort(key=lambda d: (-d.confidence, d.class_index))
    return merged[:max_detections] if max_detections is not None else merged


class TiledDetector:
    """Adaptive Multi-Scale SAHI: chạy detector trên các ô chồng lấp rồi gộp bằng NMM/NMS/WBF."""

    def __init__(
        self,
        detector: Detector,
        *,
        tile_size: int = 640,
        overlap: float = 0.2,
        min_side_to_tile: int | None = None,
        adaptive: bool = True,
        min_adaptive_tile: int = 320,
        adaptive_tile_ratio: float = 0.60,
        include_full_image: bool = True,
        merge: Literal["nmm", "nms", "wbf"] = "nmm",
        iou_threshold: float = 0.5,
        ios_threshold: float = 0.48,
        max_detections: int = 100,
        max_tiles_per_axis: int = 3,
    ) -> None:
        if merge not in ("nmm", "nms", "wbf"):
            raise ValueError("merge must be 'nmm', 'nms' or 'wbf'")
        if min_side_to_tile is not None and min_side_to_tile <= 0:
            raise ValueError("min_side_to_tile must be positive")
        if max_detections <= 0 or max_tiles_per_axis <= 0:
            raise ValueError("max_detections and max_tiles_per_axis must be positive")
        if tile_size <= 0 or not 0 <= overlap < 1:
            raise ValueError("Invalid tile size or overlap")
        if not 0 <= iou_threshold <= 1 or not 0 <= ios_threshold <= 1:
            raise ValueError("iou_threshold and ios_threshold must lie in [0, 1]")
        self.detector = detector
        self.tile_size = tile_size
        self.overlap = overlap
        self.adaptive = adaptive
        self.min_adaptive_tile = min_adaptive_tile
        self.adaptive_tile_ratio = adaptive_tile_ratio
        self.min_side_to_tile = (
            min_side_to_tile
            if min_side_to_tile is not None
            else (min(tile_size, 500) if adaptive else tile_size)
        )
        self.include_full_image = include_full_image
        self.merge = merge
        self.iou_threshold = iou_threshold
        self.ios_threshold = ios_threshold
        self.max_detections = max_detections
        self.max_tiles_per_axis = max_tiles_per_axis
        self.last_tile_count = 0

    def effective_tile_size(self, width: int, height: int) -> int:
        """Tính kích thước ô cắt thích ứng mượt cho cả ảnh 500–1066px lẫn ảnh siêu cao phân giải."""
        longest = max(width, height)
        if self.adaptive and longest >= self.min_side_to_tile:
            # Ảnh 500–1066px (vd. 640x480 hoặc ảnh chụp 750x750): giữ tỷ lệ ~60% cạnh dài (<= tile_size)
            # để luôn có phóng đại quang học thực ~1.67x trên lưới 2x2 thay vì rơi về ô 640px sát ảnh gốc.
            scaled = int(round(longest * self.adaptive_tile_ratio))
            if scaled < self.tile_size:
                return max(min(self.min_adaptive_tile, longest - 1), scaled)
        if self.max_tiles_per_axis <= 1:
            return max(self.tile_size, longest)
        denom = 1.0 + (self.max_tiles_per_axis - 1) * (1.0 - self.overlap)
        adaptive = int(math.ceil(longest / max(1.0, denom)))
        return max(self.tile_size, adaptive)

    def should_tile(self, width: int, height: int) -> bool:
        longest = max(width, height)
        if self.adaptive:
            return longest >= self.min_side_to_tile and longest > 1
        return longest > max(self.tile_size, self.min_side_to_tile)

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        prepared = ensure_exif_orientation(image)
        width, height = prepared.size
        self.last_tile_count = 0
        if not self.should_tile(width, height):
            return self.detector.detect_pil(prepared)

        started = time.perf_counter()
        results: list[DetectionResult] = []
        flat_detections: list[Detection] = []
        flat_borders: list[bool] = []

        if self.include_full_image:
            full = self.detector.detect_pil(prepared)
            if (full.image_width, full.image_height) != prepared.size:
                raise ValueError("Detector result size does not match the image")
            results.append(full)
            for det in full.detections:
                flat_detections.append(det)
                flat_borders.append(False)

        tile_sz = self.effective_tile_size(width, height)
        tiles = compute_tiles(width, height, tile_sz, self.overlap)
        for tile in tiles:
            crop = prepared.crop((tile.x0, tile.y0, tile.x1, tile.y1))
            result = self.detector.detect_pil(crop)
            if (result.image_width, result.image_height) != crop.size:
                raise ValueError("Detector result size does not match the tile")
            detections = []
            for detection in result.detections:
                box = tile_to_image(detection.box, (tile.x0, tile.y0), prepared.size)
                if box is not None:
                    mapped = replace(detection, box=box)
                    detections.append(mapped)
                    flat_detections.append(mapped)
                    flat_borders.append(_touches_interior_seam(box, tile, width, height))
            results.append(DetectionResult(tuple(detections), width, height))
            self.last_tile_count += 1

        if self.merge == "wbf":
            merged = list(
                fuse_detections(
                    results,
                    weights=[1.0] * len(results),
                    iou_threshold=self.iou_threshold,
                    max_detections=self.max_detections,
                ).detections
            )
        elif self.merge == "nmm":
            merged = non_maximum_merging(
                flat_detections,
                iou_threshold=min(self.iou_threshold, 0.45),
                ios_threshold=self.ios_threshold,
                border_flags=flat_borders,
                max_detections=self.max_detections,
            )
            merged = suppress_coincident_cross_class(
                merged,
                iou_threshold=0.72,
                max_detections=self.max_detections,
            )
            merged = suppress_cluster_boxes(merged)[: self.max_detections]
        else:
            merged = class_wise_nms(
                flat_detections,
                iou_threshold=self.iou_threshold,
                max_detections=self.max_detections,
            )
            merged = suppress_coincident_cross_class(
                merged,
                iou_threshold=0.72,
                max_detections=self.max_detections,
            )
            merged = suppress_cluster_boxes(merged)[: self.max_detections]
        return DetectionResult(
            tuple(merged), width, height, (time.perf_counter() - started) * 1000
        )
