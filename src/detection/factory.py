"""Tạo mô hình phát hiện từ checkpoint."""

from pathlib import Path

from src.detection.fusion import FusionDetector


def _is_ssdlite_checkpoint(model_path: Path | str) -> bool:
    """Nhận diện checkpoint SSDLite so với YOLO mà vẫn giữ nạp lười cho đường dẫn giả lập."""
    path = Path(model_path)
    low = str(path).lower()
    if "ssdlite" in low:
        return True
    if "yolo" in low or "rtdetr" in low:
        return False
    if path.is_file():
        try:
            import torch

            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                meta = ckpt.get("metadata")
                if isinstance(meta, dict) and meta.get("backend") == "ssdlite":
                    return True
                if "model" in ckpt or "phase2_metadata" in ckpt:
                    return False
        except Exception:
            pass
    return True


def _build_wbf_component(model_path: Path | str, *, image_size: int | None, options: dict):
    from src.detection.ssdlite import SSDLiteWasteDetector
    from src.detection.yolo import WasteDetector

    if _is_ssdlite_checkpoint(model_path):
        return SSDLiteWasteDetector(model_path, image_size=image_size, **options)
    return WasteDetector(model_path, image_size=image_size, **options)


def wrap_with_gemini(
    backend: str,
    local_detector,
    *,
    confidence_threshold: float = 0.28,
    max_detections: int = 100,
    offline_classifier=None,
):
    """Wrap an already-loaded local detector with Gemini class-only re-classification or WBF hybrid."""
    from src.detection.gemini_detector import (
        GeminiBoxClassifierDetector,
        GeminiHybridDetector,
        GeminiWasteDetector,
    )

    if backend in ("gemini_ssdlite", "gemini_yolov8n"):
        return GeminiBoxClassifierDetector(
            local_detector,
            offline_classifier=offline_classifier,
        )
    if backend == "gemini_hybrid":
        gemini_det = GeminiWasteDetector(
            confidence_threshold=min(0.20, confidence_threshold),
            max_detections=max_detections,
        )
        return GeminiHybridDetector(
            local_detector,
            gemini_det,
            fusion_strategy="semantic",
            local_coord_weight=0.45,
            unmatched_local_min_conf=0.58,
            unmatched_local_scale=0.88,
            output_threshold=confidence_threshold,
            max_detections=max_detections,
            offline_classifier=offline_classifier,
        )
    raise ValueError(f"Unsupported Gemini hybrid backend: {backend}")


def create_detector(
    backend: str, model_path: Path | str, *, secondary_model_path: Path | str | None = None,
    tertiary_model_path: Path | str | None = None,
    device: str = "auto", confidence_threshold: float = 0.35,
    iou_threshold: float = 0.55, image_size: int | None = None, max_detections: int = 100,
    fusion_weights: tuple[float, ...] = (1.00, 0.95), fusion_iou_threshold: float = 0.55,
    fusion_input_threshold: float | None = None,
    fusion_score_powers: tuple[float, ...] | None = None,
    fusion_mode: str = "consensus",
    fusion_single_factor: float = 0.92,
    fusion_agree_bonus: float = 0.18,
    fusion_coord_weights: tuple[float, ...] | None = None,
):
    from src.detection.ssdlite import SSDLiteWasteDetector
    from src.detection.yolo import WasteDetector

    options = dict(device=device, confidence_threshold=confidence_threshold,
                   iou_threshold=iou_threshold, max_detections=max_detections)
    if backend == "ssdlite":
        return SSDLiteWasteDetector(model_path, image_size=image_size, **options)
    if backend in ("yolov8n", "yolov8s", "yolo11n", "yolo11s", "yolo11s-p2", "yolo11m"):
        return WasteDetector(
            model_path, image_size=image_size, expected_backend=backend, **options
        )
    if backend == "gemini":
        from src.detection.gemini_detector import GeminiWasteDetector

        return GeminiWasteDetector(
            confidence_threshold=confidence_threshold,
            max_detections=max_detections,
        )
    if backend == "gemini_ssdlite":
        local_ssd = SSDLiteWasteDetector(model_path, image_size=image_size, **options)
        return wrap_with_gemini(
            "gemini_ssdlite",
            local_ssd,
            confidence_threshold=confidence_threshold,
            max_detections=max_detections,
        )
    if backend == "gemini_yolov8n":
        local_yolo = WasteDetector(
            model_path, image_size=image_size, expected_backend="yolov8n", **options
        )
        return wrap_with_gemini(
            "gemini_yolov8n",
            local_yolo,
            confidence_threshold=confidence_threshold,
            max_detections=max_detections,
        )
    if backend == "gemini_hybrid":
        local_wbf = create_detector(
            "wbf",
            model_path,
            secondary_model_path=secondary_model_path,
            tertiary_model_path=tertiary_model_path,
            device=device,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            image_size=image_size,
            max_detections=max_detections,
            fusion_weights=fusion_weights,
            fusion_score_powers=fusion_score_powers,
            fusion_iou_threshold=fusion_iou_threshold,
            fusion_input_threshold=fusion_input_threshold,
            fusion_mode=fusion_mode,
            fusion_single_factor=fusion_single_factor,
            fusion_agree_bonus=fusion_agree_bonus,
            fusion_coord_weights=fusion_coord_weights,
        )
        return wrap_with_gemini(
            "gemini_hybrid",
            local_wbf,
            confidence_threshold=confidence_threshold,
            max_detections=max_detections,
        )
    if backend != "wbf":
        raise ValueError(f"Unknown detector backend: {backend}")
    if secondary_model_path is None:
        raise ValueError("WBF requires at least two detector checkpoints")
    input_threshold = confidence_threshold if fusion_input_threshold is None else min(confidence_threshold, fusion_input_threshold)
    options["confidence_threshold"] = input_threshold
    first_is_ssd = _is_ssdlite_checkpoint(model_path)
    detectors: list = [
        _build_wbf_component(model_path, image_size=image_size, options=options),
        _build_wbf_component(secondary_model_path, image_size=image_size, options=options),
    ]
    if tertiary_model_path is not None:
        detectors.append(_build_wbf_component(tertiary_model_path, image_size=image_size, options=options))
    count = len(detectors)
    if fusion_mode == "consensus":
        if count == 3:
            weights = fusion_weights if len(fusion_weights) == 3 else (0.58, 0.88, 1.00)
            powers = (
                fusion_score_powers
                if fusion_score_powers is not None and len(fusion_score_powers) == 3
                else ((1.5, 1.0, 1.0) if first_is_ssd else (1.0, 1.0, 1.0))
            )
            c_weights = (
                fusion_coord_weights
                if fusion_coord_weights is not None and len(fusion_coord_weights) == 3
                else ((0.12, 0.42, 0.46) if first_is_ssd else (0.40, 0.30, 0.30))
            )
        else:
            weights = (
                fusion_weights
                if len(fusion_weights) == 2
                else ((0.75, 1.00) if first_is_ssd else (1.00, 0.95))
            )
            powers = (
                fusion_score_powers
                if fusion_score_powers is not None and len(fusion_score_powers) == 2
                else ((1.2, 1.0) if first_is_ssd else (1.0, 1.0))
            )
            c_weights = (
                fusion_coord_weights
                if fusion_coord_weights is not None and len(fusion_coord_weights) == 2
                else ((0.25, 0.75) if first_is_ssd else (0.55, 0.45))
            )
        return FusionDetector(
            tuple(detectors),
            fusion_mode="consensus",
            weights=weights,
            score_powers=powers,
            coord_weights=c_weights,
            single_factor=fusion_single_factor,
            agree_bonus=fusion_agree_bonus,
            iou_threshold=fusion_iou_threshold,
            confidence_threshold=input_threshold,
            output_threshold=confidence_threshold,
            max_detections=max_detections,
        )
    if count == 3:
        weights = fusion_weights if len(fusion_weights) == 3 else ((0.30, 0.30, 0.40) if first_is_ssd else (0.40, 0.35, 0.25))
        powers = (
            fusion_score_powers
            if fusion_score_powers is not None and len(fusion_score_powers) == 3
            else ((1.5, 1.0, 1.0) if first_is_ssd else (1.0, 1.0, 1.0))
        )
        coord_ref, coord_alpha = (2, 0.60) if first_is_ssd else (0, 0.65)
    else:
        weights = fusion_weights if len(fusion_weights) == 2 else ((0.40, 0.60) if first_is_ssd else (0.55, 0.45))
        powers = (
            fusion_score_powers
            if fusion_score_powers is not None and len(fusion_score_powers) == 2
            else ((1.5, 1.0) if first_is_ssd else (1.0, 1.0))
        )
        coord_ref, coord_alpha = (1, 0.65) if first_is_ssd else (0, 0.60)
    return FusionDetector(
        tuple(detectors),
        fusion_mode="avg",
        weights=weights, score_powers=powers,
        iou_threshold=fusion_iou_threshold,
        confidence_threshold=input_threshold, output_threshold=confidence_threshold,
        max_detections=max_detections,
        coord_reference_index=coord_ref,
        coord_snap_alpha=coord_alpha,
    )
