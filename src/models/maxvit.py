import torch
import torch.nn as nn
import timm

class MaxViTModel(nn.Module):
    """
    MaxViT hybrid architecture combining convolutions (MBConv) and multi-axis self-attention
    (block-based local attention + grid-based sparse global attention).
    """
    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        model_name: str = "maxvit_tiny_tf_224",
        drop_rate: float = 0.1,
        drop_path_rate: float = 0.1
    ):
        super(MaxViTModel, self).__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        try:
            self.model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=drop_rate,
                drop_path_rate=drop_path_rate
            )
        except Exception:
            self.model = timm.create_model(
                model_name,
                pretrained=False,
                num_classes=num_classes,
                drop_rate=drop_rate,
                drop_path_rate=drop_path_rate
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if hasattr(out, "logits"):
            return out.logits
        return out
