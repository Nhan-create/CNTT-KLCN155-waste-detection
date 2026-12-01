"""Supported single-item and crop classifier architectures."""

from torch import nn
from torchvision.models import (
    ConvNeXt_Small_Weights,
    EfficientNet_V2_S_Weights,
    MobileNet_V3_Large_Weights,
    convnext_small,
    efficientnet_v2_s,
    mobilenet_v3_large,
)

MODEL_ID = "mobilenet_v3_large"
EFFICIENTNET_V2_S_ID = "efficientnet_v2_s"
CONVNEXT_SMALL_ID = "convnext_small"

SUPPORTED_MODEL_IDS: tuple[str, ...] = (
    MODEL_ID,
    EFFICIENTNET_V2_S_ID,
    CONVNEXT_SMALL_ID,
)

CLASSIFIER_HEAD_KEYS: dict[str, tuple[str, str]] = {
    MODEL_ID: ("classifier.3.weight", "classifier.3.bias"),
    EFFICIENTNET_V2_S_ID: ("classifier.1.weight", "classifier.1.bias"),
    CONVNEXT_SMALL_ID: ("classifier.2.weight", "classifier.2.bias"),
}


def build_model(
    model_name: str = MODEL_ID,
    num_classes: int = 10,
    pretrained: bool = True,
) -> nn.Module:
    """Build a supported torchvision classifier backbone and replace its final head with logits."""

    if model_name not in SUPPORTED_MODEL_IDS:
        raise ValueError(
            f"Unsupported model {model_name!r}; expected one of {SUPPORTED_MODEL_IDS}"
        )
    if num_classes < 2:
        raise ValueError(f"num_classes must be at least 2, received {num_classes}")

    if model_name == MODEL_ID:
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_large(weights=weights)
        final_layer = model.classifier[3]
        model.classifier[3] = nn.Linear(final_layer.in_features, num_classes)
        return model

    if model_name == EFFICIENTNET_V2_S_ID:
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = efficientnet_v2_s(weights=weights)
        final_layer = model.classifier[1]
        model.classifier[1] = nn.Linear(final_layer.in_features, num_classes)
        return model

    weights = ConvNeXt_Small_Weights.DEFAULT if pretrained else None
    model = convnext_small(weights=weights)
    final_layer = model.classifier[2]
    model.classifier[2] = nn.Linear(final_layer.in_features, num_classes)
    return model
