"""Kiểm thử kiến trúc mô hình MobileNetV3-Large, SSDLite320 và YOLOv8n adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.detection.checkpoint import (
    CheckpointMetadata,
    build_model_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from src.detection.mobilenetv3 import MODEL_ID, build_model
from src.detection.predict import WastePredictor
from src.detection.schema import DETECTION_CLASS_NAMES
from src.detection.ssdlite import build_ssdlite, tensor_detections
from src.detection.yolo import DetectionError, WasteDetector


def test_mobilenetv3_large_builds_and_roundtrips_checkpoint(tmp_path: Path) -> None:
    model = build_model(MODEL_ID, num_classes=10, pretrained=False)
    x = torch.zeros((2, 3, 224, 224))
    with torch.inference_mode():
        logits = model(x)
    assert logits.shape == (2, 10)

    ckpt_path = tmp_path / "mobilenet.pt"
    meta = CheckpointMetadata(
        format_version=1,
        model_name=MODEL_ID,
        num_classes=10,
        class_names=DETECTION_CLASS_NAMES,
        input_size=224,
        normalization={"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        epoch=10,
        metrics={"val_acc": 0.97},
        dataset_fingerprint="",
        training_config={"lr": 1e-3},
    )
    save_checkpoint(ckpt_path, meta, model.state_dict())
    loaded = load_checkpoint(ckpt_path, torch.device("cpu"))
    rebuilt = build_model_from_checkpoint(loaded, torch.device("cpu"))
    assert rebuilt is not None

    predictor = WastePredictor(ckpt_path, device="cpu", confidence_threshold=0.5)
    pred = predictor.predict_pil(Image.new("RGB", (64, 64), (100, 120, 140)), top_k=3)
    assert pred.top1.class_id in DETECTION_CLASS_NAMES
    assert len(pred.topk) == 3


def test_ssdlite_builder_and_tensor_conversion(tmp_path: Path) -> None:
    from src.detection.ssdlite import ARCHITECTURE, SSDLiteWasteDetector

    model = build_ssdlite(pretrained=False, num_classes=10)
    assert model is not None
    scales = [0.038, 0.095, 0.195, 0.36, 0.58, 0.80, 0.96]
    model_512 = build_ssdlite(
        pretrained=False,
        num_classes=10,
        image_size=512,
        anchor_scales=scales,
    )
    assert model_512.transform.fixed_size == (512, 512)
    assert list(model_512.anchor_generator.scales) == scales

    ckpt_path = tmp_path / "ssdlite512_test.pt"
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": model_512.state_dict(),
            "metadata": {
                "architecture": ARCHITECTURE,
                "backend": "ssdlite",
                "class_names": list(DETECTION_CLASS_NAMES),
                "background_index": 0,
                "trained": True,
                "image_size": 512,
                "anchor_scales": scales,
            },
        },
        ckpt_path,
    )
    det = SSDLiteWasteDetector(ckpt_path, device="cpu", confidence_threshold=0.5)
    out = det.detect_pil(Image.new("RGB", (64, 64), (120, 120, 120)))
    assert det.image_size == 512
    assert out.image_width == 64

    fake_output = {
        "boxes": torch.tensor([[10.0, 15.0, 80.0, 90.0]]),
        "scores": torch.tensor([0.85]),
        "labels": torch.tensor([8]),  # 1-based index 8 -> class_index 7 ('plastic')
    }
    res = tensor_detections(fake_output, 100, 100, confidence_threshold=0.5)
    assert len(res.detections) == 1
    assert res.detections[0].class_id == "plastic"


def test_yolo_adapter_validates_classes_and_clamps_boxes(tmp_path: Path) -> None:
    class FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    class FakeBoxes:
        xyxy = FakeTensor([[5, 10, 95, 75]])
        conf = FakeTensor([0.91])
        cls = FakeTensor([2])

    class FakeResult:
        boxes = FakeBoxes()

    class FakeYOLO:
        def __init__(self):
            self.names = {i: name for i, name in enumerate(DETECTION_CLASS_NAMES)}
            self.model = self
            self.yaml = {"scale": "n", "yaml_file": "yolov8n.yaml"}
            self.phase2_metadata = {
                "backend": "yolov8n",
                "trained": True,
                "class_names": list(DETECTION_CLASS_NAMES),
            }

        def predict(self, **kwargs):
            return [FakeResult()]

    weights = tmp_path / "yolo.pt"
    weights.touch()
    detector = WasteDetector(weights, device="cpu", model_factory=lambda _: FakeYOLO())
    res = detector.detect_pil(Image.new("RGB", (100, 80)))
    assert len(res.detections) == 1
    assert res.detections[0].class_id == "cardboard"

    bad_yolo = FakeYOLO()
    bad_yolo.names = {0: "person", 1: "car"}
    bad_detector = WasteDetector(weights, device="cpu", model_factory=lambda _: bad_yolo)
    with pytest.raises(DetectionError):
        bad_detector.detect_pil(Image.new("RGB", (100, 80)))

    # YOLOv8s validation: accepted when matching expected_backend, rejected when mismatched
    s_yolo = FakeYOLO()
    s_yolo.yaml = {"scale": "s", "yaml_file": "yolov8s.yaml"}
    s_yolo.phase2_metadata = {
        "backend": "yolov8s",
        "trained": True,
        "class_names": list(DETECTION_CLASS_NAMES),
    }
    s_detector = WasteDetector(
        weights, device="cpu", expected_backend="yolov8s", model_factory=lambda _: s_yolo
    )
    s_res = s_detector.detect_pil(Image.new("RGB", (100, 80)))
    assert len(s_res.detections) == 1
    assert s_detector.loaded_backend == "yolov8s"

    mismatched = WasteDetector(
        weights, device="cpu", expected_backend="yolov8s", model_factory=lambda _: FakeYOLO()
    )
    with pytest.raises(DetectionError):
        mismatched.detect_pil(Image.new("RGB", (100, 80)))


def test_yolo11s_p2_variant_and_factory(tmp_path: Path) -> None:
    from src.detection.factory import create_detector

    class FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    class FakeBoxes:
        xyxy = FakeTensor([[2, 4, 48, 36]])
        conf = FakeTensor([0.84])
        cls = FakeTensor([9])

    class FakeResult:
        boxes = FakeBoxes()

    class FakeP2:
        def __init__(self):
            self.names = {i: name for i, name in enumerate(DETECTION_CLASS_NAMES)}
            self.model = self
            self.yaml = {"scale": "s", "yaml_file": "yolo11s-p2.yaml", "nc": 10}
            self.phase2_metadata = {
                "backend": "yolo11s-p2",
                "trained": True,
                "class_names": list(DETECTION_CLASS_NAMES),
            }

        def predict(self, **kwargs):
            return [FakeResult()]

    weights = tmp_path / "yolo11s_p2.pt"
    weights.touch()
    det = create_detector("yolo11s-p2", weights, device="cpu", confidence_threshold=0.25)
    assert isinstance(det, WasteDetector)
    assert det.expected_backend == "yolo11s-p2"

    det._model_factory = lambda _: FakeP2()
    res = det.detect_pil(Image.new("RGB", (100, 80)))
    assert det.loaded_backend == "yolo11s-p2"
    assert len(res.detections) == 1
    assert res.detections[0].class_id == "trash"

    # Reject mismatch when expecting plain yolo11s
    bad = WasteDetector(weights, device="cpu", expected_backend="yolo11s", model_factory=lambda _: FakeP2())
    with pytest.raises(DetectionError):
        bad.detect_pil(Image.new("RGB", (100, 80)))


def test_mobilenetv3_11class_background_and_temperature(tmp_path: Path) -> None:
    from src.app.classifier_service import MobileNetClassifier
    from src.detection.checkpoint import (
        BACKGROUND_CLASS_NAME,
        CLASS_NAMES_WITH_BACKGROUND,
        CheckpointCompatibilityError,
    )

    model = build_model(MODEL_ID, num_classes=11, pretrained=False)
    ckpt_path = tmp_path / "mobilenet_11cls.pt"
    meta = CheckpointMetadata(
        format_version=1,
        model_name=MODEL_ID,
        num_classes=11,
        class_names=CLASS_NAMES_WITH_BACKGROUND,
        input_size=224,
        normalization={"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        epoch=5,
        metrics={"val_accuracy": 0.88},
        dataset_fingerprint="v16_test",
        training_config={"temperature": 1.45},
    )
    save_checkpoint(ckpt_path, meta, model.state_dict())

    # WastePredictor exposes background_probability + temperature, while ranking strictly 10 canonical waste classes
    predictor = WastePredictor(ckpt_path, device="cpu", confidence_threshold=0.5)
    pred = predictor.predict_pil(Image.new("RGB", (64, 64), (100, 120, 140)), top_k=5)
    assert predictor.has_background_class is True
    assert predictor.temperature == pytest.approx(1.45)
    assert pred.top1.class_id in DETECTION_CLASS_NAMES
    assert BACKGROUND_CLASS_NAME not in {item.class_id for item in pred.topk}
    assert 0.0 <= pred.background_probability <= 1.0
    with pytest.raises(ValueError):
        predictor.predict_pil(Image.new("RGB", (64, 64)), top_k=11)

    # MobileNetClassifier keeps Tab 1 strictly 10-class while exposing raw 11-class probabilities
    clf = MobileNetClassifier(ckpt_path, device="cpu", prefer_onnx=False)
    assert clf.has_background_class is True
    assert clf.temperature == pytest.approx(1.45)
    img = Image.new("RGB", (64, 64), (100, 120, 140))
    raw_probs = clf.predict_raw_probabilities(img)
    assert raw_probs.shape == (11,)
    assert float(raw_probs.sum()) == pytest.approx(1.0, abs=1e-5)
    out = clf.classify_pil(img)
    assert out.class_id in DETECTION_CLASS_NAMES
    assert BACKGROUND_CLASS_NAME not in {cid for cid, _, _ in out.top_probabilities}
    assert out.background_probability == pytest.approx(float(raw_probs[10]), abs=1e-6)

    # Reject arbitrary 11th class name
    bad_meta = CheckpointMetadata(
        format_version=1,
        model_name=MODEL_ID,
        num_classes=11,
        class_names=(*DETECTION_CLASS_NAMES, "unknown_extra_class"),
        input_size=224,
        normalization={"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        epoch=5,
        metrics={},
        dataset_fingerprint="",
        training_config={},
    )
    with pytest.raises(CheckpointCompatibilityError):
        save_checkpoint(tmp_path / "bad_11cls.pt", bad_meta, model.state_dict())


def test_efficientnet_v2_s_11class_roundtrips_checkpoint_and_classifier(tmp_path: Path) -> None:
    from src.app.classifier_service import MobileNetClassifier
    from src.detection.checkpoint import CLASS_NAMES_WITH_BACKGROUND

    model = build_model("efficientnet_v2_s", num_classes=11, pretrained=False)
    x = torch.zeros((2, 3, 256, 256))
    with torch.inference_mode():
        logits = model(x)
    assert logits.shape == (2, 11)

    ckpt_path = tmp_path / "effnetv2s_11cls.pt"
    meta = CheckpointMetadata(
        format_version=1,
        model_name="efficientnet_v2_s",
        num_classes=11,
        class_names=CLASS_NAMES_WITH_BACKGROUND,
        input_size=256,
        normalization={"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        epoch=12,
        metrics={"val_macro_f1": 0.85},
        dataset_fingerprint="v17_test",
        training_config={"temperature": 1.15},
    )
    save_checkpoint(ckpt_path, meta, model.state_dict())
    clf = MobileNetClassifier(ckpt_path, device="cpu", prefer_onnx=False)
    assert clf.has_background_class is True
    assert clf.temperature == pytest.approx(1.15)
    out = clf.classify_pil(Image.new("RGB", (96, 96), (90, 140, 90)))
    assert out.class_id in DETECTION_CLASS_NAMES
