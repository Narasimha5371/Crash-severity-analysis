import torch
import torch.nn as nn
import timm

class ViTModel(nn.Module):
    """
    Vision Transformer (ViT) applying global attention-based pattern recognition
    on the 2D spatial crash feature map.
    """
    def __init__(self, num_classes: int = 3, pretrained: bool = True, model_name: str = "vit_tiny_patch16_224"):
        super(ViTModel, self).__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        try:
            self.model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes
            )
        except Exception:
            # Fallback to untrained initialization if offline
            self.model = timm.create_model(
                model_name,
                pretrained=False,
                num_classes=num_classes
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if hasattr(out, "logits"):
            return out.logits
        return out
