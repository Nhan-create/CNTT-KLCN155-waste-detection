"""Phân loại 10 nhóm rác bằng MobileNetV3-Large."""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.schema import CLASS_NAMES
from src.detection.checkpoint import BACKGROUND_CLASS_NAME

VI_LABELS = {
    "battery": "Pin / Ắc quy (Rác nguy hại)",
    "biological": "Rác hữu cơ / Thực phẩm",
    "cardboard": "Bìa carton (Tái chế)",
    "clothes": "Quần áo / Vải cũ",
    "glass": "Thủy tinh (Tái chế)",
    "metal": "Kim loại / Lon nhôm (Tái chế)",
    "paper": "Giấy / Báo cũ (Tái chế)",
    "plastic": "Nhựa / Chai túi nilon (Tái chế)",
    "shoes": "Giày dép cũ",
    "trash": "Rác vô cơ khác (Túi rác/hỗn hợp)",
}

BIN_RECOMMENDATIONS = {
    "biological": ("Thùng Xanh lá (Rác hữu cơ)", "Thức ăn thừa, vỏ rau củ quả, bã trà, lá cây."),
    "plastic": ("Thùng Vàng / Trắng (Rác tái chế)", "Chai nhựa, túi nilon sạch, hộp xốp sạch, ly nhựa."),
    "paper": ("Thùng Vàng / Trắng (Rác tái chế)", "Giấy vụn, thùng carton, sách báo cũ."),
    "cardboard": ("Thùng Vàng / Trắng (Rác tái chế)", "Bìa carton, hộp giấy carton sóng."),
    "metal": ("Thùng Vàng / Trắng (Rác tái chế)", "Lon nước ngọt, vỏ đồ hộp kim loại, dây đồng."),
    "glass": ("Thùng Vàng / Trắng (Rác tái chế)", "Chai lọ thủy tinh, ly chén thủy tinh vỡ."),
    "battery": ("Thùng Đỏ / Cam (Rác nguy hại)", "Pin tiểu, pin điện thoại, ắc quy, bóng đèn huỳnh quang."),
    "clothes": ("Thùng Xám / Tái sử dụng", "Quần áo cũ còn dùng được (quyên góp) hoặc vải vụn."),
    "shoes": ("Thùng Xám / Tái sử dụng", "Giày dép cũ hư hỏng."),
    "trash": ("Thùng Xám (Rác vô cơ khác)", "Rác thải sinh hoạt không thể tái chế, túi rác hỗn hợp."),
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def summarize_bin_guidance(class_ids: Iterable[str]) -> list[tuple[str, str]]:
    """Return deduplicated (message, tone) waste-sorting instructions for detected classes."""
    classes = set(class_ids)
    guidance: list[tuple[str, str]] = []
    if "biological" in classes:
        guidance.append(("**Thùng Xanh lá (Rác hữu cơ):** Thức ăn thừa, rau củ quả, lá cây.", "success"))
    if classes.intersection({"plastic", "paper", "cardboard", "metal", "glass"}):
        guidance.append(
            ("**Thùng Vàng / Trắng (Rác tái chế):** Nhựa, giấy, bìa carton, kim loại, thủy tinh.", "success")
        )
    if "battery" in classes:
        guidance.append(("**Thùng Đỏ / Cam (Rác nguy hại):** Pin, ắc quy, bóng đèn, rác độc hại.", "error"))
    if classes.intersection({"clothes", "shoes", "trash"}):
        guidance.append(
            (
                "**Thùng Xám / Thu gom riêng:** Quần áo cũ, giày dép (tái sử dụng/quyên góp), rác vô cơ khác.",
                "neutral",
            )
        )
    return guidance


@dataclass(frozen=True)
class ClassificationOutput:
    class_id: str
    class_name_vi: str
    confidence: float
    top_probabilities: list[tuple[str, str, float]]
    bin_name: str
    bin_guide: str
    processing_ms: float
    background_probability: float = 0.0


class MobileNetClassifier:
    """Single-object 10-class MobileNetV3-Large classifier (supports optional internal background class)."""

    def __init__(
        self,
        checkpoint_path: Path | str = "artifacts/official_run/best_model.pt",
        device: str = "auto",
        prefer_onnx: bool = True,
    ) -> None:
        p = Path(checkpoint_path)
        if not p.is_file():
            raise FileNotFoundError(f"Classifier checkpoint not found: {p}")

        self.checkpoint_path = p
        self.checkpoint_epoch: int | None = None
        self.class_names: list[str] = list(CLASS_NAMES)
        self.waste_class_names: list[str] = list(CLASS_NAMES)
        self.background_index: int | None = None
        self.temperature: float = 1.0
        self._onnx_session = None
        self._onnx_input_name = ""
        self.model = None
        self.device = None
        self.transform = None

        if p.suffix.lower() == ".onnx":
            if not prefer_onnx:
                raise ValueError("This classifier pipeline requires a PyTorch checkpoint")
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            if device in {"auto", "cuda"} and "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._onnx_session = ort.InferenceSession(str(p), providers=providers)
            self._onnx_input_name = self._onnx_session.get_inputs()[0].name
            return

        import torch
        from torchvision.transforms import v2

        from src.detection.checkpoint import build_model_from_checkpoint, load_checkpoint
        from src.detection.ssdlite import resolve_device

        resolved_device = resolve_device(device)
        checkpoint = load_checkpoint(p, torch.device("cpu"))
        metadata = checkpoint.metadata
        self.class_names = list(metadata.class_names)
        self.background_index = (
            self.class_names.index(BACKGROUND_CLASS_NAME)
            if BACKGROUND_CLASS_NAME in self.class_names
            else None
        )
        self.waste_class_names = (
            self.class_names[: self.background_index]
            if self.background_index is not None
            else list(self.class_names)
        )
        self.checkpoint_epoch = metadata.epoch
        raw_temp = metadata.training_config.get("temperature", 1.0)
        temp_val = float(raw_temp) if isinstance(raw_temp, (int, float)) and not isinstance(raw_temp, bool) else 1.0
        if not np.isfinite(temp_val) or temp_val <= 0.0:
            raise ValueError(f"Invalid classifier temperature: {raw_temp}")
        self.temperature = temp_val
        self.model = build_model_from_checkpoint(checkpoint, resolved_device)
        self.device = resolved_device
        self.transform = v2.Compose([
            v2.Resize((metadata.input_size, metadata.input_size)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(**metadata.normalization),
        ])

    @property
    def has_background_class(self) -> bool:
        return self.background_index is not None

    def _predict_probabilities(self, rgb: Image.Image) -> np.ndarray:
        if self._onnx_session is not None:
            resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
            norm = ((arr - _IMAGENET_MEAN) / _IMAGENET_STD)[np.newaxis, ...]
            logits = self._onnx_session.run(None, {self._onnx_input_name: norm})[0][0]
            shifted = logits - np.max(logits)
            exp_scores = np.exp(shifted)
            return exp_scores / np.sum(exp_scores)

        import torch

        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            out = self.model(tensor) / self.temperature
            return torch.softmax(out, dim=1)[0].cpu().numpy()

    def predict_raw_probabilities(self, image: Image.Image) -> np.ndarray:
        """Return calibrated probability vector over all internal classes (10 or 11)."""
        return self._predict_probabilities(image.convert("RGB"))

    def classify_pil(self, image: Image.Image) -> ClassificationOutput:
        started = time.perf_counter()
        probs = self._predict_probabilities(image.convert("RGB"))
        if self.background_index is not None:
            bg_prob = float(probs[self.background_index])
            waste_probs = probs[: self.background_index]
        else:
            bg_prob = 0.0
            waste_probs = probs
        top_indices = np.argsort(waste_probs)[::-1][: min(5, len(self.waste_class_names))]
        return build_classification_output(
            self.waste_class_names,
            waste_probs,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            bg_prob=bg_prob,
        )


def build_classification_output(
    waste_class_names: list[str],
    waste_probs: np.ndarray,
    *,
    elapsed_ms: float,
    bg_prob: float = 0.0,
) -> ClassificationOutput:
    top_indices = np.argsort(waste_probs)[::-1][: min(5, len(waste_class_names))]
    top_probs = [
        (
            waste_class_names[int(idx)],
            VI_LABELS.get(waste_class_names[int(idx)], waste_class_names[int(idx)]),
            float(waste_probs[int(idx)]),
        )
        for idx in top_indices
    ]
    best_id, best_vi, best_conf = top_probs[0]
    bin_name, bin_guide = BIN_RECOMMENDATIONS.get(
        best_id, ("Thùng thông thường", "Phân loại theo quy định tại nguồn.")
    )
    return ClassificationOutput(
        class_id=best_id,
        class_name_vi=best_vi,
        confidence=best_conf,
        top_probabilities=top_probs,
        bin_name=bin_name,
        bin_guide=bin_guide,
        processing_ms=elapsed_ms,
        background_probability=bg_prob,
    )


def classify_pil_gemini(
    image: Image.Image,
    *,
    model: str | None = None,
    api_key: str | None = None,
) -> ClassificationOutput:
    """Transparent standalone Gemini VLM classification over the 10 canonical waste classes."""
    from src.detection.gemini_detector import classify_image_with_gemini

    started = time.perf_counter()
    names = list(CLASS_NAMES)
    probs_map = classify_image_with_gemini(image, model=model, api_key=api_key)
    arr = np.array([probs_map.get(name, 0.0) for name in names], dtype=np.float32)
    return build_classification_output(
        names, arr, elapsed_ms=(time.perf_counter() - started) * 1000.0
    )


def classify_pil_hybrid(
    classifier: MobileNetClassifier,
    image: Image.Image,
    *,
    local_weight: float = 0.45,
    model: str | None = None,
    api_key: str | None = None,
) -> ClassificationOutput:
    """Transparent Hybrid single-object classifier: blends local MobileNetV3-Large + Gemini VLM."""
    import concurrent.futures

    from src.detection.gemini_detector import classify_image_with_gemini

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_local = pool.submit(classifier.predict_raw_probabilities, image)
        f_gemini = pool.submit(classify_image_with_gemini, image, model=model, api_key=api_key)
        raw_local = f_local.result()
        gemini_map = f_gemini.result()

    if classifier.background_index is not None:
        bg_prob = float(raw_local[classifier.background_index])
        local_waste = np.asarray(raw_local[: classifier.background_index], dtype=np.float32)
    else:
        bg_prob = 0.0
        local_waste = np.asarray(raw_local, dtype=np.float32)

    local_sum = float(np.sum(local_waste))
    if local_sum > 0.0:
        local_waste = local_waste / local_sum

    names = list(classifier.waste_class_names)
    gemini_vec = np.array([gemini_map.get(name, 0.0) for name in names], dtype=np.float32)
    blended = local_weight * local_waste + (1.0 - local_weight) * gemini_vec
    b_sum = float(np.sum(blended))
    if b_sum > 0.0:
        blended = blended / b_sum

    return build_classification_output(
        names,
        blended,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        bg_prob=bg_prob,
    )
