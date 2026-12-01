"""Mô hình phát hiện rác thải SSDLite320-MobileNetV3-Large (10 lớp)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from src.detection.fusion import (
    suppress_cluster_boxes,
    suppress_coincident_cross_class,
    suppress_nested_same_class,
)
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.types import BoundingBox, Detection, DetectionResult
from src.detection.yolo import DetectionError

ARCHITECTURE = "ssdlite320_mobilenet_v3_large"


def build_ssdlite(
    *,
    pretrained: bool = False,
    backbone_weights: Path | str | None = None,
    num_classes: int | None = None,
    image_size: int = 320,
    anchor_min_ratio: float | None = None,
    anchor_scales: Sequence[float] | None = None,
    matcher_iou_threshold: float | None = None,
) -> Any:
    """Khởi tạo kiến trúc SSDLite-MobileNetV3-Large với kích thước ảnh và bộ anchor tùy chọn."""
    try:
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )
        from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
        from torchvision.models.detection.transform import GeneralizedRCNNTransform
    except ImportError as error:
        raise DetectionError("Cần cài torch và torchvision để dùng SSDLite") from error

    foreground = len(DETECTION_CLASS_NAMES) if num_classes is None else int(num_classes)
    if foreground < 1:
        raise ValueError("num_classes must be positive")
    resolved_size = int(image_size)
    if resolved_size < 224 or resolved_size % 32 != 0:
        raise ValueError("image_size của SSDLite phải >= 224 và chia hết cho 32")
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=foreground + 1,
    )
    if resolved_size != 320:
        model.transform = GeneralizedRCNNTransform(
            (resolved_size,),
            resolved_size,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            fixed_size=(resolved_size, resolved_size),
        )
    if anchor_scales is not None:
        scales = [float(s) for s in anchor_scales]
        if len(scales) != 7 or any(not (0.01 <= s <= 1.0) for s in scales) or scales != sorted(scales):
            raise ValueError("anchor_scales phải gồm 7 giá trị tăng dần trong [0.01, 1.0]")
        model.anchor_generator = DefaultBoxGenerator(
            [[2, 3] for _ in range(6)],
            scales=scales,
        )
    elif anchor_min_ratio is not None:
        if not 0.01 <= float(anchor_min_ratio) < 0.95:
            raise ValueError("anchor_min_ratio must lie in [0.01, 0.95)")
        model.anchor_generator = DefaultBoxGenerator(
            [[2, 3] for _ in range(6)],
            min_ratio=float(anchor_min_ratio),
            max_ratio=0.95,
        )
    if matcher_iou_threshold is not None:
        if not 0.05 <= float(matcher_iou_threshold) <= 0.95:
            raise ValueError("matcher_iou_threshold must lie in [0.05, 0.95]")
        model.proposal_matcher.high_threshold = float(matcher_iou_threshold)
        model.proposal_matcher.low_threshold = float(matcher_iou_threshold)
    if pretrained:
        state = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.get_state_dict(
            progress=True, check_hash=True
        )
        reusable = {
            key: value
            for key, value in state.items()
            if not key.startswith("head.classification_head.")
        }
        missing, unexpected = model.load_state_dict(reusable, strict=False)
        if unexpected or any(not key.startswith("head.classification_head.") for key in missing):
            raise DetectionError("COCO checkpoint không khớp kiến trúc SSDLite")

    if backbone_weights is not None:
        import torch

        bw_path = Path(backbone_weights)
        if not bw_path.is_file():
            raise DetectionError(f"Không tìm thấy checkpoint backbone classifier: {bw_path}")
        ckpt = torch.load(bw_path, map_location="cpu", weights_only=False)
        cls_sd = ckpt.get("model_state", ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt)))
        ssd_sd = model.state_dict()
        transfer_dict = {}
        for k, v in cls_sd.items():
            if not k.startswith("features."):
                continue
            parts = k.split(".")
            b = int(parts[1])
            rest = ".".join(parts[2:])
            if b <= 12:
                target_k = f"backbone.features.0.{b}.{rest}"
            elif b == 13:
                if len(parts) > 3 and parts[2] == "block" and parts[3] in ("1", "2", "3"):
                    sub_rest = ".".join(parts[3:])
                    target_k = f"backbone.features.1.0.{sub_rest}"
                else:
                    continue
            elif b == 14:
                target_k = f"backbone.features.1.1.{rest}"
            elif b == 15:
                target_k = f"backbone.features.1.2.{rest}"
            else:
                continue
            if target_k in ssd_sd and ssd_sd[target_k].shape == v.shape:
                transfer_dict[target_k] = v
        _, unexpected = model.load_state_dict(transfer_dict, strict=False)
        if unexpected:
            raise DetectionError(f"Unexpected keys while loading backbone weights: {unexpected}")
    return model


def resolve_device(value: str) -> Any:
    import torch

    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    if value.isdigit():
        value = f"cuda:{value}"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise DetectionError("CUDA không khả dụng; chọn --device cpu hoặc cài PyTorch CUDA")
    return device


def tensor_detections(
    output: dict[str, Any],
    width: int,
    height: int,
    *,
    confidence_threshold: float = 0.0,
    max_detections: int = 100,
    class_names: tuple[str, ...] | list[str] = DETECTION_CLASS_NAMES,
) -> DetectionResult:
    """Chuyển đổi nhãn 1..N của TorchVision SSDLite sang chỉ số lớp chuẩn 0..N-1."""
    boxes = output["boxes"].detach().cpu().numpy()
    scores = output["scores"].detach().cpu().numpy()
    labels = output["labels"].detach().cpu().numpy()
    if not len(boxes) == len(scores) == len(labels):
        raise DetectionError("SSDLite trả về các tensor không đồng nhất")
    rows = []
    for box_values, score, label in zip(boxes, scores, labels, strict=True):
        if not np.isfinite(score) or not np.all(np.isfinite(box_values)):
            raise DetectionError("SSDLite trả về tọa độ hoặc xác suất không hữu hạn")
        if not 1 <= int(label) <= len(class_names) or label != int(label):
            raise DetectionError(f"SSDLite trả về nhãn foreground không hợp lệ: {label}")
        if float(score) < confidence_threshold:
            continue
        box = BoundingBox(*(float(value) for value in box_values)).clip(width, height)
        if box is None:
            continue
        class_index = int(label) - 1
        rows.append(
            Detection(
                class_index,
                class_names[class_index],
                float(score),
                box,
            )
        )
    rows.sort(key=lambda row: (-row.confidence, row.class_index))
    return DetectionResult(tuple(rows[:max_detections]), width, height)


class SSDLiteWasteDetector:
    """Bộ phát hiện SSDLite-MobileNetV3-Large nạp lười (hỗ trợ 320px và 512px)."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        device: str = "auto",
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.55,
        image_size: int | None = None,
        max_detections: int = 100,
    ) -> None:
        if image_size is not None and (int(image_size) < 224 or int(image_size) % 32 != 0):
            raise ValueError("image_size của SSDLite phải >= 224 và chia hết cho 32")
        if not 0 <= confidence_threshold <= 1 or not 0 <= iou_threshold <= 1:
            raise ValueError("confidence_threshold và iou_threshold phải thuộc [0, 1]")
        if max_detections <= 0:
            raise ValueError("max_detections must be positive")
        self.model_path = Path(model_path)
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self._requested_image_size = int(image_size) if image_size is not None else None
        self.image_size = self._requested_image_size or 320
        self._model = None
        self._device = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def with_thresholds(
        self,
        *,
        confidence_threshold: float,
        iou_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> SSDLiteWasteDetector:
        """Create a lightweight detector view sharing the loaded weights without reloading from disk."""
        clone = SSDLiteWasteDetector(
            self.model_path,
            device=self.device,
            confidence_threshold=confidence_threshold,
            iou_threshold=self.iou_threshold if iou_threshold is None else iou_threshold,
            image_size=self._requested_image_size,
            max_detections=self.max_detections if max_detections is None else max_detections,
        )
        clone.image_size = self.image_size
        clone._model = self._model
        clone._device = self._device
        return clone

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        import torch

        if not self.model_path.is_file():
            raise DetectionError(f"Không tìm thấy detector: {self.model_path}")
        try:
            checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=True)
            metadata = checkpoint["metadata"]
            if (
                metadata.get("architecture") != ARCHITECTURE
                or metadata.get("backend") != "ssdlite"
                or tuple(metadata.get("class_names", ())) != DETECTION_CLASS_NAMES
                or metadata.get("background_index") != 0
                or metadata.get("trained") is not True
                or int(checkpoint.get("epoch", 0)) < 1
            ):
                raise DetectionError("Checkpoint SSDLite sai kiến trúc/nhãn hoặc chưa huấn luyện")
            ckpt_image_size = int(metadata.get("image_size", 320))
            effective_size = (
                self._requested_image_size
                if self._requested_image_size is not None
                else ckpt_image_size
            )
            raw_min_ratio = metadata.get("anchor_min_ratio")
            anchor_min_ratio = float(raw_min_ratio) if raw_min_ratio is not None else None
            raw_scales = metadata.get("anchor_scales")
            anchor_scales = [float(s) for s in raw_scales] if raw_scales is not None else None
            model = build_ssdlite(
                pretrained=False,
                image_size=effective_size,
                anchor_min_ratio=anchor_min_ratio,
                anchor_scales=anchor_scales,
            )
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            self.image_size = effective_size
        except DetectionError:
            raise
        except Exception as error:
            raise DetectionError(f"Không đọc được checkpoint SSDLite: {error}") from error
        self._device = resolve_device(self.device)
        model.score_thresh = self.confidence_threshold
        model.nms_thresh = (
            min(self.iou_threshold, 0.45)
            if self.confidence_threshold >= 0.15
            else self.iou_threshold
        )
        model.detections_per_img = self.max_detections
        self._model = model.to(self._device).eval()
        return self._model

    def detect_pil(self, image: Image.Image) -> DetectionResult:
        import torch
        from torchvision.transforms.functional import pil_to_tensor

        model = self._ensure_loaded()
        model.score_thresh = self.confidence_threshold
        model.nms_thresh = (
            min(self.iou_threshold, 0.45)
            if self.confidence_threshold >= 0.15
            else self.iou_threshold
        )
        model.detections_per_img = self.max_detections
        prepared = ImageOps.exif_transpose(image).convert("RGB")
        width, height = prepared.size
        tensor = pil_to_tensor(prepared).to(self._device, dtype=torch.float32) / 255.0
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model([tensor])[0]
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        elapsed = (time.perf_counter() - started) * 1000

        result = tensor_detections(
            output,
            width,
            height,
            confidence_threshold=self.confidence_threshold,
            max_detections=self.max_detections,
        )
        deduped = suppress_coincident_cross_class(
            result.detections,
            iou_threshold=0.65 if self.confidence_threshold >= 0.15 else 0.75,
            max_detections=self.max_detections,
        )
        deduped = suppress_cluster_boxes(deduped)
        if self.confidence_threshold >= 0.15:
            deduped = suppress_nested_same_class(deduped)
        deduped = deduped[: self.max_detections]
        return DetectionResult(tuple(deduped), width, height, elapsed)
