"""Tạo mô hình phát hiện từ checkpoint."""

from pathlib import Path

from src.detection.fusion import FusionDetector


def create_detector(
    backend: str, model_path: Path | str, *, secondary_model_path: Path | str | None = None,
    tertiary_model_path: Path | str | None = None,
    device: str = "auto", confidence_threshold: float = 0.35,
    iou_threshold: float = 0.55, image_size: int | None = None, max_detections: int = 100,
    fusion_weights: tuple[float, ...] = (0.40, 0.60), fusion_iou_threshold: float = 0.55,
    fusion_input_threshold: float | None = None,
    fusion_score_powers: tuple[float, ...] | None = None,
    fusion_mode: str = "consensus",
    fusion_single_factor: float = 0.75,
    fusion_agree_bonus: float = 0.22,
    fusion_coord_weights: tuple[float, ...] | None = None,
):
    from src.detection.ssdlite import SSDLiteWasteDetector
    from src.detection.yolo import WasteDetector

    options = dict(device=device, confidence_threshold=confidence_threshold,
                   iou_threshold=iou_threshold, max_detections=max_detections)
    if backend == "ssdlite":
        return SSDLiteWasteDetector(model_path, image_size=320, **options)
    if backend in ("yolov8n", "yolov8s", "yolo11n", "yolo11s"):
        return WasteDetector(
            model_path, image_size=image_size, expected_backend=backend, **options
        )
    if backend != "wbf":
        raise ValueError(f"Unknown detector backend: {backend}")
    if secondary_model_path is None:
        raise ValueError("WBF requires both SSDLite and YOLO checkpoints")
    input_threshold = confidence_threshold if fusion_input_threshold is None else min(confidence_threshold, fusion_input_threshold)
    options["confidence_threshold"] = input_threshold
    detectors: list = [
        SSDLiteWasteDetector(model_path, image_size=320, **options),
        WasteDetector(secondary_model_path, image_size=image_size, **options),
    ]
    if tertiary_model_path is not None:
        detectors.append(WasteDetector(tertiary_model_path, image_size=image_size, **options))
    count = len(detectors)
    if fusion_mode == "consensus" and count in (2, 3):
        if count == 3:
            weights = fusion_weights if len(fusion_weights) == 3 else (0.58, 0.88, 1.00)
            powers = (
                fusion_score_powers
                if fusion_score_powers is not None and len(fusion_score_powers) == 3
                else (2.2, 1.0, 1.0)
            )
            c_weights = (
                fusion_coord_weights
                if fusion_coord_weights is not None and len(fusion_coord_weights) == 3
                else (0.10, 0.42, 0.48)
            )
            s_factor = fusion_single_factor
        else:
            weights = fusion_weights if len(fusion_weights) == 2 else (0.58, 1.00)
            powers = (
                fusion_score_powers
                if fusion_score_powers is not None and len(fusion_score_powers) == 2
                else (2.2, 1.0)
            )
            c_weights = (
                fusion_coord_weights
                if fusion_coord_weights is not None and len(fusion_coord_weights) == 2
                else (0.12, 0.88)
            )
            s_factor = max(fusion_single_factor, 0.80)
        return FusionDetector(
            tuple(detectors),
            fusion_mode="consensus",
            weights=weights,
            score_powers=powers,
            coord_weights=c_weights,
            single_factor=s_factor,
            agree_bonus=fusion_agree_bonus,
            iou_threshold=fusion_iou_threshold,
            confidence_threshold=input_threshold,
            output_threshold=confidence_threshold,
            max_detections=max_detections,
        )
    if count == 3:
        weights = fusion_weights if len(fusion_weights) == 3 else (0.30, 0.30, 0.40)
        powers = (
            fusion_score_powers
            if fusion_score_powers is not None and len(fusion_score_powers) == 3
            else (2.2, 1.0, 1.0)
        )
        coord_ref, coord_alpha = 2, 0.60
    else:
        weights = fusion_weights if len(fusion_weights) == 2 else (0.40, 0.60)
        powers = (
            fusion_score_powers
            if fusion_score_powers is not None and len(fusion_score_powers) == 2
            else (2.2, 1.0)
        )
        coord_ref, coord_alpha = 1, 0.65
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
