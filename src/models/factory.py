import torch
import torch.nn as nn
from .cnn import CNNModel
from .vit import ViTModel
from .swin import SwinModel
from .maxvit import MaxViTModel

AVAILABLE_MODELS = {
    "cnn": CNNModel,
    "vit": ViTModel,
    "swin": SwinModel,
    "maxvit": MaxViTModel
}

def build_model(
    model_family: str,
    num_classes: int = 3,
    pretrained: bool = True,
    model_name: str = None,
    model_kwargs: dict = None
) -> nn.Module:
    """
    Factory function instantiating one of the four vision model families:
    'cnn', 'vit', 'swin', or 'maxvit'.
    """
    family = model_family.lower()
    if family not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model family '{model_family}'. Choose from {list(AVAILABLE_MODELS.keys())}")

    model_cls = AVAILABLE_MODELS[family]
    kwargs = {"num_classes": num_classes, "pretrained": pretrained}
    if model_name:
        kwargs["model_name"] = model_name
    if model_kwargs:
        kwargs.update(model_kwargs)

    model = model_cls(**kwargs)
    return model

def list_available_models() -> list[str]:
    return list(AVAILABLE_MODELS.keys())
