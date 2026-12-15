import torch
import torch.nn as nn
from torchvision import models

class CNNModel(nn.Module):
    """
    Baseline Convolutional Neural Network (ResNet-18) for spatial crash severity classification.
    """
    def __init__(self, num_classes: int = 3, pretrained: bool = True, model_name: str = "resnet18"):
        super(CNNModel, self).__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        if model_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            try:
                self.backbone = models.resnet18(weights=weights)
            except Exception:
                self.backbone = models.resnet18(weights=None)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(in_features, num_classes)
        elif model_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            try:
                self.backbone = models.resnet50(weights=weights)
            except Exception:
                self.backbone = models.resnet50(weights=None)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(in_features, num_classes)
        else:
            raise ValueError(f"Unsupported CNN architecture: {model_name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
