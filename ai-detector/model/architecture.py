"""
model/architecture.py
─────────────────────────────────────────────────────────────────────
EfficientNet-V2-S backbone with a custom binary classification head.

Why EfficientNet-V2-S:
  - Pretrained on ImageNet-21k (stronger than V1)
  - Excellent accuracy-to-size ratio
  - Fast on Apple Silicon MPS
  - Outputs 1280-dim feature vector before head

Why this head design:
  - Dropout before first Linear prevents overfitting on small datasets
  - Two-layer head gives enough capacity without overfitting
  - Label smoothing in the loss (applied in train.py) helps generalisation
"""

import torch
import torch.nn as nn
from torchvision import models


class AIDetector(nn.Module):
    def __init__(self, num_classes: int = 2, dropout: float = 0.35):
        super().__init__()

        # Load EfficientNet-V2-S pretrained on ImageNet
        base = models.efficientnet_v2_s(
            weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        )

        # Backbone: everything except the final classifier
        self.backbone = base.features   # outputs (B, 1280, 7, 7) for 224px input
        self.pool     = nn.AdaptiveAvgPool2d(1)   # → (B, 1280, 1, 1)

        in_features = 1280

        # Classification head
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),                    # SiLU (Swish) matches EfficientNet internals
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)              # (B, 1280, H, W)
        x = self.pool(x)                  # (B, 1280, 1, 1)
        x = x.flatten(1)                  # (B, 1280)
        x = self.head(x)                  # (B, 2)
        return x

    def get_feature_maps(self, x: torch.Tensor):
        """Returns feature maps from last conv layer — used by GradCAM."""
        return self.backbone(x)


def build_model(freeze_backbone: bool = False) -> AIDetector:
    model = AIDetector()
    if freeze_backbone:
        for param in model.backbone.parameters():
            param.requires_grad = False
    return model


def count_params(model: nn.Module) -> dict:
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable,
            "frozen": total - trainable}


if __name__ == "__main__":
    m = build_model()
    p = count_params(m)
    print(f"Total params    : {p['total']:,}")
    print(f"Trainable params: {p['trainable']:,}")
    x = torch.randn(2, 3, 224, 224)
    out = m(x)
    print(f"Output shape    : {out.shape}")   # (2, 2)
    print("Architecture OK ✅")
