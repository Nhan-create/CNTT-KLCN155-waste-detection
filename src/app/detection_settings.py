from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from src.detection.schema import DETECTION_CLASS_NAMES

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"

DEFAULT_SSDLITE_V14_PATH = ARTIFACTS / "v14_mac/ssdlite320_v14/weights/best.pt"
DEFAULT_SSDLITE_V13_PATH = ARTIFACTS / "v11_upgrade/ssdlite320_v13/weights/best.pt"
DEFAULT_SSDLITE_V11_PATH = ARTIFACTS / "v11_upgrade/ssdlite320_v11/weights/best.pt"
DEFAULT_SSDLITE_V9_SA_PATH = (
    ARTIFACTS / "autonomous_v9/task5b/stage2/S2_ssdlite320_smallanchor_20ep/weights/best.pt"
)
DEFAULT_SSDLITE_V4_PATH = ARTIFACTS / "detection_v4_expanded/E4_ssdlite320_10cls/weights/best.pt"
DEFAULT_SSDLITE_V2_PATH = ARTIFACTS / "detection_v2/E2_ssdlite320_10cls/weights/best.pt"
DEFAULT_YOLO_V14_R2_PATH = ARTIFACTS / "v14_mac/yolov8n_v14_r2/weights/best.pt"
DEFAULT_YOLO_V14_PATH = ARTIFACTS / "v14_mac/yolov8n_v14/weights/best.pt"
DEFAULT_YOLO_V11_PATH = ARTIFACTS / "v11_upgrade/yolov8n_v11_sharp/weights/best.pt"
DEFAULT_YOLO_V10_PATH = ARTIFACTS / "v10_upgrade/yolov8n_v10/weights/best.pt"
DEFAULT_YOLO_V4_PATH = ARTIFACTS / "detection_v4_expanded/E4_yolov8n_10cls/weights/best.pt"
DEFAULT_YOLO_V2_PATH = ARTIFACTS / "detection_v2/E1_yolov8n_10cls/weights/best.pt"
DEFAULT_YOLOV8S_V11_PATH = ARTIFACTS / "v11_upgrade/yolov8s_v11_s2/weights/best.pt"
DEFAULT_YOLOV8S_V11_S1_PATH = ARTIFACTS / "v11_upgrade/yolov8s_v11/weights/best.pt"
DEFAULT_YOLOV8S_V10_PATH = ARTIFACTS / "v10_upgrade/yolov8s_v10/weights/best.pt"
DEFAULT_YOLOV8S_V91_PATH = ARTIFACTS / "autonomous_v9/task6b/yolov8s_v9_1_balanced/weights/best.pt"
DEFAULT_YOLO11S_V14_R2_PATH = ARTIFACTS / "v14_mac/yolo11s_v14_r2/weights/best.pt"
DEFAULT_YOLO11S_V14_PATH = ARTIFACTS / "v14_mac/yolo11s_v14/weights/best.pt"
DEFAULT_YOLO11S_V13_PATH = ARTIFACTS / "v11_upgrade/yolo11s_v13/weights/best.pt"
DEFAULT_YOLO11S_V12_PATH = ARTIFACTS / "v11_upgrade/yolo11s_v12/weights/best.pt"
DEFAULT_CLASSIFIER_V14_PATH = ARTIFACTS / "v14_mac/mobilenetv3_v14/best_model.pt"
DEFAULT_CLASSIFIER_V11_PATH = ARTIFACTS / "v11_upgrade/mobilenetv3_v11/best_model.pt"
DEFAULT_CLASSIFIER_V9_PATH = (
    ARTIFACTS / "autonomous_v9/task5a/E5A_5_mobilenetv3_v9_field_calibrated/best_model.pt"
)
DEFAULT_CLASSIFIER_PROD_PATH = ARTIFACTS / "official_run/best_model.pt"


def _first_existing(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]


DEFAULT_SSDLITE_PATH = _first_existing(
    DEFAULT_SSDLITE_V14_PATH,
    DEFAULT_SSDLITE_V13_PATH,
    DEFAULT_SSDLITE_V11_PATH,
    DEFAULT_SSDLITE_V9_SA_PATH,
    DEFAULT_SSDLITE_V4_PATH,
    DEFAULT_SSDLITE_V2_PATH,
)
DEFAULT_WBF_SSDLITE_PATH = _first_existing(
    DEFAULT_SSDLITE_V14_PATH,
    DEFAULT_SSDLITE_V11_PATH,
    DEFAULT_SSDLITE_V13_PATH,
    DEFAULT_SSDLITE_V9_SA_PATH,
    DEFAULT_SSDLITE_V4_PATH,
    DEFAULT_SSDLITE_V2_PATH,
)
DEFAULT_YOLO_PATH = _first_existing(
    DEFAULT_YOLO_V14_R2_PATH,
    DEFAULT_YOLO_V14_PATH,
    DEFAULT_YOLO_V11_PATH,
    DEFAULT_YOLO_V10_PATH,
    DEFAULT_YOLO_V4_PATH,
    DEFAULT_YOLO_V2_PATH,
)
DEFAULT_YOLOV8S_PATH = _first_existing(
    DEFAULT_YOLOV8S_V11_PATH,
    DEFAULT_YOLOV8S_V11_S1_PATH,
    DEFAULT_YOLOV8S_V10_PATH,
    DEFAULT_YOLOV8S_V91_PATH,
)
DEFAULT_YOLO11S_PATH = _first_existing(
    DEFAULT_YOLO11S_V14_R2_PATH,
    DEFAULT_YOLO11S_V14_PATH,
    DEFAULT_YOLO11S_V13_PATH,
    DEFAULT_YOLO11S_V12_PATH,
)
DEFAULT_WBF_SECONDARY_PATH = _first_existing(
    DEFAULT_YOLO_V14_R2_PATH,
    DEFAULT_YOLO_V14_PATH,
    DEFAULT_YOLO11S_V12_PATH,
    DEFAULT_YOLO_PATH,
)
DEFAULT_CLASSIFIER_PATH = _first_existing(
    DEFAULT_CLASSIFIER_V14_PATH,
    DEFAULT_CLASSIFIER_V11_PATH,
    DEFAULT_CLASSIFIER_V9_PATH,
    DEFAULT_CLASSIFIER_PROD_PATH,
)
DETECTION_BACKENDS = ("ssdlite", "yolov8n", "yolov8s", "yolo11s", "wbf")


@dataclass(frozen=True)
class DetectionWebSettings:
    model_path: Path = DEFAULT_SSDLITE_PATH
    backend: str = "ssdlite"
    secondary_model_path: Path | None = None
    tertiary_model_path: Path | None = None
    ssdlite_model_path: Path = DEFAULT_SSDLITE_PATH
    yolov8n_model_path: Path = DEFAULT_YOLO_PATH
    yolov8s_model_path: Path = DEFAULT_YOLOV8S_PATH
    yolo11s_model_path: Path = DEFAULT_YOLO11S_PATH
    device: str = "auto"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.55
    image_size: int | None = None
    max_detections: int = 100
    fusion_mode: str = "consensus"
    fusion_weights: tuple[float, ...] = (0.42, 0.92, 1.00)
    fusion_score_powers: tuple[float, ...] = (2.4, 1.0, 1.0)
    fusion_coord_weights: tuple[float, ...] = (0.06, 0.42, 0.52)
    fusion_single_factor: float = 0.82
    fusion_agree_bonus: float = 0.24
    fusion_iou_threshold: float = 0.55
    fusion_input_threshold: float = 0.14
    per_class_thresholds: tuple[tuple[str, float], ...] = ()
    disabled_classes: tuple[str, ...] = ()
    thresholds_path: Path | None = None
    enable_tiling: bool = False
    tile_size: int = 640
    tile_overlap: float = 0.2
    enable_two_stage: bool = False
    classifier_path: Path = DEFAULT_CLASSIFIER_PATH
    two_stage_padding: float = 0.14
    two_stage_proposal_threshold: float = 0.20
    two_stage_scoring_mode: str = "blend"
    two_stage_blend_weight: float = 0.58


def detector_input_threshold(settings: DetectionWebSettings) -> float:
    """Ngưỡng đầu vào thấp nhất mà mô hình phát hiện gốc cần giữ lại cho các bước lọc sau."""
    values = [
        settings.confidence_threshold,
        *(v for _, v in settings.per_class_thresholds),
    ]
    if settings.enable_two_stage:
        values.append(settings.two_stage_proposal_threshold)
    return min(values)


def load_threshold_configuration(
    path: Path
) -> tuple[tuple[tuple[str, float], ...], tuple[str, ...]]:
    """Đọc tệp cấu hình JSON chứa ngưỡng tin cậy riêng cho từng lớp rác."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid per-class thresholds file {path}: {error}") from error
    disabled = payload.get("disabled_classes", []) if isinstance(payload, dict) else []
    if not isinstance(disabled, list) or any(
        name not in DETECTION_CLASS_NAMES for name in disabled
    ):
        raise ValueError("Invalid disabled classes in threshold profile")
    if isinstance(payload, dict) and "per_class_thresholds" in payload:
        payload = payload["per_class_thresholds"]
    if not isinstance(payload, dict):
        raise ValueError("per-class thresholds must be a JSON object")
    pairs = []
    for name, value in payload.items():
        if name not in DETECTION_CLASS_NAMES:
            raise ValueError(f"Unknown class in per-class thresholds: {name}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Threshold for {name} must be a number")
        value = float(value)
        if not (math.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError(f"Threshold for {name} must be within [0, 1]")
        pairs.append((name, value))
    return tuple(sorted(pairs)), tuple(sorted(set(disabled)))


def validate_detection_settings(settings: DetectionWebSettings) -> None:
    if settings.backend not in DETECTION_BACKENDS:
        raise ValueError(f"backend must be one of {DETECTION_BACKENDS}")
    if any(name not in DETECTION_CLASS_NAMES for name in settings.disabled_classes):
        raise ValueError("disabled_classes must contain canonical detection class names")
    if not 0.0 <= settings.confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1")
    if not 0.0 <= settings.iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")
    if settings.image_size is not None and (
        settings.image_size <= 0 or settings.image_size % 32 != 0
    ):
        raise ValueError("image_size must be a positive multiple of 32")
    if settings.max_detections <= 0:
        raise ValueError("max_detections must be positive")
    if len(settings.fusion_weights) not in (2, 3) or any(
        not math.isfinite(value) or value <= 0 for value in settings.fusion_weights
    ):
        raise ValueError("fusion_weights must contain two or three finite positive values")
    if len(settings.fusion_score_powers) not in (2, 3) or any(
        not math.isfinite(value) or value <= 0 for value in settings.fusion_score_powers
    ):
        raise ValueError("fusion_score_powers must contain two or three finite positive values")
    if not 0.0 <= settings.fusion_iou_threshold <= 1.0:
        raise ValueError("fusion_iou_threshold must be between 0 and 1")
    if not 0.0 <= settings.fusion_input_threshold <= 1.0:
        raise ValueError("fusion_input_threshold must be between 0 and 1")
    for name, value in settings.per_class_thresholds:
        if not (math.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError(f"per-class threshold for {name} must be between 0 and 1")
    if settings.tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if not 0.0 <= settings.tile_overlap < 1.0:
        raise ValueError("tile_overlap must lie in [0, 1)")
    if not (
        math.isfinite(settings.two_stage_padding)
        and 0.0 <= settings.two_stage_padding <= 1.0
    ):
        raise ValueError("two_stage_padding must lie in [0, 1]")
    if not 0.0 <= settings.two_stage_proposal_threshold <= 1.0:
        raise ValueError("two_stage_proposal_threshold must be between 0 and 1")
    if settings.two_stage_scoring_mode not in ("product", "blend"):
        raise ValueError("two_stage_scoring_mode must be 'product' or 'blend'")
    if not 0 <= settings.two_stage_blend_weight <= 1:
        raise ValueError("two_stage_blend_weight must lie in [0, 1]")


def parse_detection_settings(
    argv: Sequence[str] = (),
    environ: Mapping[str, str] | None = None,
) -> DetectionWebSettings:
    env = {} if environ is None else environ
    defaults = DetectionWebSettings()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--backend", choices=DETECTION_BACKENDS,
                        default=env.get("WASTE_DETECTOR_BACKEND", defaults.backend))
    parser.add_argument("--detector", type=Path, default=env.get("WASTE_DETECTOR"))
    parser.add_argument("--secondary-detector", type=Path,
                        default=env.get("WASTE_SECONDARY_DETECTOR"))
    parser.add_argument("--tertiary-detector", type=Path,
                        default=env.get("WASTE_TERTIARY_DETECTOR"))
    parser.add_argument("--yolov8s-detector", type=Path,
                        default=env.get("WASTE_YOLOV8S_DETECTOR", defaults.yolov8s_model_path))
    parser.add_argument("--yolo11s-detector", type=Path,
                        default=env.get("WASTE_YOLO11S_DETECTOR", defaults.yolo11s_model_path))
    parser.add_argument("--classifier", type=Path,
                        default=env.get("WASTE_CLASSIFIER", defaults.classifier_path))
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument(
        "--confidence-threshold", type=float,
        default=env.get("WASTE_CONFIDENCE_THRESHOLD",
                        env.get("WASTE_DETECTOR_CONFIDENCE", defaults.confidence_threshold)),
    )
    parser.add_argument("--iou-threshold", type=float, default=defaults.iou_threshold)
    parser.add_argument("--image-size", type=int, default=env.get("WASTE_DETECTOR_IMAGE_SIZE"))
    parser.add_argument("--max-detections", type=int, default=defaults.max_detections)
    parser.add_argument("--thresholds", type=Path, default=env.get("WASTE_DETECTOR_THRESHOLDS"))
    parser.add_argument("--tile-size", type=int, default=defaults.tile_size)
    parser.add_argument("--tile-overlap", type=float, default=defaults.tile_overlap)
    for flag in ("tiling", "two-stage"):
        enabled = env.get(f"WASTE_ENABLE_{flag.upper().replace('-', '_')}", "")
        parser.add_argument(f"--enable-{flag}", action="store_true",
                            default=enabled.lower() in ("1", "true", "yes"))
    parser.add_argument(
        "--two-stage-proposal-threshold", type=float,
        default=env.get("WASTE_TWO_STAGE_PROPOSAL_THRESHOLD",
                        defaults.two_stage_proposal_threshold),
    )
    parser.add_argument(
        "--two-stage-scoring-mode", choices=("product", "blend"),
        default=env.get("WASTE_TWO_STAGE_SCORING_MODE", defaults.two_stage_scoring_mode),
    )
    values, unknown = parser.parse_known_args(argv)
    if unknown:
        raise ValueError(f"Unknown detector options: {' '.join(unknown)}")

    if values.backend == "yolov8n":
        default_path = DEFAULT_YOLO_PATH
    elif values.backend == "yolov8s":
        default_path = values.yolov8s_detector or DEFAULT_YOLOV8S_PATH
    elif values.backend == "yolo11s":
        default_path = values.yolo11s_detector or DEFAULT_YOLO11S_PATH
    elif values.backend == "wbf":
        default_path = DEFAULT_WBF_SSDLITE_PATH
    else:
        default_path = DEFAULT_SSDLITE_PATH
    per_class, disabled = (), ()
    if values.thresholds:
        per_class, disabled = load_threshold_configuration(values.thresholds)
    resolved_yolo11s = (
        values.detector if values.backend == "yolo11s" and values.detector
        else (values.yolo11s_detector or DEFAULT_YOLO11S_PATH)
    )
    resolved_secondary = (
        values.secondary_detector
        or (DEFAULT_WBF_SECONDARY_PATH if values.backend == "wbf" else None)
    )
    resolved_tertiary = (
        values.tertiary_detector
        or (
            resolved_yolo11s
            if values.backend == "wbf"
            and resolved_yolo11s.is_file()
            and resolved_yolo11s != resolved_secondary
            else None
        )
    )
    settings = DetectionWebSettings(
        model_path=values.detector or default_path,
        backend=values.backend,
        secondary_model_path=resolved_secondary,
        tertiary_model_path=resolved_tertiary,
        ssdlite_model_path=(
            values.detector if values.backend == "ssdlite" and values.detector
            else DEFAULT_SSDLITE_PATH
        ),
        yolov8n_model_path=(
            values.detector if values.backend == "yolov8n" and values.detector
            else DEFAULT_YOLO_PATH
        ),
        yolov8s_model_path=(
            values.detector if values.backend == "yolov8s" and values.detector
            else (values.yolov8s_detector or DEFAULT_YOLOV8S_PATH)
        ),
        yolo11s_model_path=resolved_yolo11s,
        device=values.device,
        confidence_threshold=values.confidence_threshold,
        iou_threshold=values.iou_threshold,
        image_size=values.image_size,
        max_detections=values.max_detections,
        per_class_thresholds=per_class,
        disabled_classes=disabled,
        thresholds_path=values.thresholds,
        enable_tiling=values.enable_tiling,
        tile_size=values.tile_size,
        tile_overlap=values.tile_overlap,
        enable_two_stage=values.enable_two_stage,
        classifier_path=values.classifier,
        two_stage_scoring_mode=values.two_stage_scoring_mode,
        two_stage_proposal_threshold=values.two_stage_proposal_threshold,
    )
    validate_detection_settings(settings)
    return settings


def detector_problem(settings: DetectionWebSettings) -> str | None:
    if not settings.model_path.is_file():
        return f"Không tìm thấy trọng số phát hiện tại {settings.model_path}"
    if settings.backend == "wbf" and (
        settings.secondary_model_path is None or not settings.secondary_model_path.is_file()
    ):
        return "WBF cần trọng số của cả SSDLite320 và YOLO."
    if (
        settings.backend == "wbf"
        and settings.tertiary_model_path is not None
        and not settings.tertiary_model_path.is_file()
    ):
        return f"Không tìm thấy trọng số mô hình thứ ba tại {settings.tertiary_model_path}"
    if settings.enable_two_stage and not settings.classifier_path.is_file():
        return f"Không tìm thấy trọng số MobileNetV3 tại {settings.classifier_path}"
    return None


def paths_for_backend(
    settings: DetectionWebSettings, backend: str
) -> tuple[Path, Path | None]:
    if backend not in DETECTION_BACKENDS:
        raise ValueError(f"backend must be one of {DETECTION_BACKENDS}")
    if backend == "yolov8n":
        return settings.yolov8n_model_path, None
    if backend == "yolov8s":
        return settings.yolov8s_model_path, None
    if backend == "yolo11s":
        return settings.yolo11s_model_path, None
    if backend == "ssdlite":
        return settings.ssdlite_model_path, None
    wbf_ssdlite = (
        settings.model_path
        if settings.backend == "wbf"
        else DEFAULT_WBF_SSDLITE_PATH
    )
    wbf_secondary = settings.secondary_model_path or DEFAULT_WBF_SECONDARY_PATH
    return wbf_ssdlite, wbf_secondary


def tertiary_path_for_backend(
    settings: DetectionWebSettings, backend: str
) -> Path | None:
    if backend != "wbf":
        return None
    if settings.tertiary_model_path is not None:
        return settings.tertiary_model_path
    secondary = settings.secondary_model_path or DEFAULT_WBF_SECONDARY_PATH
    if settings.yolo11s_model_path.is_file() and settings.yolo11s_model_path != secondary:
        return settings.yolo11s_model_path
    return None
