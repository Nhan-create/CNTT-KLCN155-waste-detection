from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Literal

from PIL import Image

from src.detection.coordinates import ensure_exif_orientation, tile_to_image
from src.detection.fusion import (
    Detector,
    box_containment,
    class_wise_nms,
    fuse_detections,
    suppress_cluster_boxes,
    suppress_coincident_cross_class,
    suppress_nested_same_class,
)
from src.detection.types import DetectionResult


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


class TiledDetector:
    """Chạy detector trên các ô chồng lấp rồi ghép kết quả theo tọa độ ảnh gốc."""

    def __init__(
        self,
        detector: Detector,
        *,
        tile_size: int = 640,
        overlap: float = 0.2,
        min_side_to_tile: int | None = None,
        include_full_image: bool = True,
        merge: Literal["nms", "wbf"] = "nms",
        iou_threshold: float = 0.5,
        max_detections: int = 100,
        adaptive: bool = False,
    ) -> None:
        if merge not in ("nms", "wbf"):
            raise ValueError("merge must be 'nms' or 'wbf'")
        if min_side_to_tile is not None and min_side_to_tile <= 0:
            raise ValueError("min_side_to_tile must be positive")
        if max_detections <= 0:
            raise ValueError("max_detections must be positive")
        if tile_size <= 0 or not 0 <= overlap < 1:
            raise ValueError("Invalid tile size or overlap")
        if not 0 <= iou_threshold <= 1:
            raise ValueError("iou_threshold must lie in [0, 1]")
        self.detector = detector
        self.tile_size = tile_size
        self.overlap = overlap
        self.min_side_to_tile = min_side_to_tile or (580 if adaptive else tile_size)
        self.include_full_image = include_full_image
        self.merge = merge
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.adaptive = adaptive
        self.last_tile_count = 0

    def _effective_tile_size(self, width: int, height: int) -> int:
        if not self.adaptive:
            return self.tile_size
        long_side = max(width, height)
        if long_side <= self.tile_size:
            return max(384, int(round(long_side * 0.68)))
        return min(self.tile_size, max(416, int(round(long_side * 0.62))))

    def should_tile(self, width: int, height: int) -> bool:
        if self.adaptive:
            return max(width, height) >= self.min_side_to_tile
        return max(width, height) > max(self.tile_size, self.min_side_to_tile)

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        prepared = ensure_exif_orientation(image)
        width, height = prepared.size
        self.last_tile_count = 0
        if not self.should_tile(width, height):
            return self.detector.detect_pil(prepared)

        started = time.perf_counter()
        results = []
        if self.include_full_image:
            full = self.detector.detect_pil(prepared)
            if (full.image_width, full.image_height) != prepared.size:
                raise ValueError("Detector result size does not match the image")
            results.append(full)

        eff_tile = self._effective_tile_size(width, height)
        eff_overlap = max(self.overlap, 0.25) if self.adaptive else self.overlap
        tiles = compute_tiles(width, height, eff_tile, eff_overlap)
        full_boxes = full.detections if self.include_full_image else ()
        for tile in tiles:
            crop = prepared.crop((tile.x0, tile.y0, tile.x1, tile.y1))
            result = self.detector.detect_pil(crop)
            if (result.image_width, result.image_height) != crop.size:
                raise ValueError("Detector result size does not match the tile")
            detections = []
            for detection in result.detections:
                box = tile_to_image(detection.box, (tile.x0, tile.y0), prepared.size)
                if box is not None:
                    # Drop close-up tile sub-parts (e.g. shiny foil label/cap inside a full-image bottle)
                    if full_boxes and any(
                        fb.box.area > 0
                        and box.area < 0.52 * fb.box.area
                        and box_containment(box, fb.box) >= 0.85
                        and fb.confidence >= detection.confidence - 0.08
                        for fb in full_boxes
                    ):
                        continue
                    # If a tile detection has zero overlap with any full-image proposal,
                    # apply mild 0.88 damping to suppress zoomed empty-background texture flickers
                    det_conf = detection.confidence
                    if full_boxes is not None and self.include_full_image:
                        from src.detection.fusion import box_iou

                        if not any(box_iou(box, fb.box) >= 0.20 for fb in full_boxes):
                            det_conf = det_conf * 0.88
                    detections.append(replace(detection, box=box, confidence=det_conf))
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
        else:
            merged = class_wise_nms(
                [detection for result in results for detection in result.detections],
                iou_threshold=self.iou_threshold,
                max_detections=self.max_detections,
            )
            if self.include_full_image:
                merged = suppress_coincident_cross_class(
                    merged, iou_threshold=0.70, max_detections=self.max_detections
                )
                merged = suppress_cluster_boxes(merged)
                merged = suppress_nested_same_class(merged)[: self.max_detections]
        return DetectionResult(
            tuple(merged), width, height, (time.perf_counter() - started) * 1000
        )
