"""
model/architecture_v2.py
─────────────────────────────────────────────────────────────────────
SentryEye V2: Dual-branch architecture

Branch 1 (Spatial):  EfficientNet-V2-S on the RGB image
Branch 2 (Frequency): Small CNN on the FFT magnitude spectrum

Why frequency analysis:
  Neural networks that generate images use upsampling operations
  (transposed convolutions, nearest-neighbour, bilinear). These leave
  repeating grid artifacts in the frequency domain — invisible to
  the human eye but very obvious in the FFT magnitude spectrum.
  Real camera images have completely different frequency signatures
  (camera noise, lens blur, sensor patterns).

The two branches are fused at the decision layer. Together they are
much more robust than either branch alone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FrequencyBranch(nn.Module):
    """
    Analyses the 2D Fast Fourier Transform of the input image.
    Detects periodic artifacts left by neural network upsampling.
    """
    def __init__(self, out_dim: int = 256):
        super().__init__()

        # Small CNN to process the FFT magnitude map
        self.features = nn.Sequential(
            # Input: (B, 1, 224, 224) — single-channel FFT magnitude
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),                           # → 112

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),                           # → 56

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.MaxPool2d(2),                           # → 28

            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(4),                   # → 4×4
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.SiLU(),
            nn.Dropout(0.3),
        )

    def extract_fft(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert RGB image to FFT magnitude spectrum (log-scaled).
        x: (B, 3, H, W) — normalised RGB
        Returns: (B, 1, H, W) — log FFT magnitude (grayscale)
        """
        # Convert to grayscale: weighted sum of RGB channels
        gray = (0.299 * x[:, 0] +
                0.587 * x[:, 1] +
                0.114 * x[:, 2]).unsqueeze(1)           # (B, 1, H, W)

        # 2D FFT
        fft    = torch.fft.fft2(gray, norm="ortho")
        fft    = torch.fft.fftshift(fft)                # centre low freq
        mag    = torch.abs(fft)
        mag    = torch.log1p(mag)                       # log scale

        # Normalise to [0, 1]
        b = mag.shape[0]
        mn = mag.view(b, -1).min(dim=1)[0].view(b, 1, 1, 1)
        mx = mag.view(b, -1).max(dim=1)[0].view(b, 1, 1, 1)
        mag = (mag - mn) / (mx - mn + 1e-8)
        return mag

    def fft_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.extract_fft(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fft_map = self.extract_fft(x)
        feat    = self.features(fft_map)
        return self.head(feat)


class SentryEyeV2(nn.Module):
    """
    Dual-branch AI image detector.
    Spatial branch  + Frequency branch → fused classification.
    """
    def __init__(self, num_classes: int = 2, dropout: float = 0.35):
        super().__init__()

        # ── Branch 1: Spatial (EfficientNet-V2-S) ─────────────
        base = models.efficientnet_v2_s(
            weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        )
        self.spatial_backbone = base.features
        self.spatial_pool     = nn.AdaptiveAvgPool2d(1)
        spatial_dim           = 1280

        # ── Branch 2: Frequency ────────────────────────────────
        freq_dim              = 256
        self.freq_branch      = FrequencyBranch(out_dim=freq_dim)

        # ── Fusion head ────────────────────────────────────────
        fused_dim = spatial_dim + freq_dim   # 1280 + 256 = 1536
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Spatial features
        sp = self.spatial_backbone(x)          # (B, 1280, H, W)
        sp = self.spatial_pool(sp).flatten(1)  # (B, 1280)

        # Frequency features
        fr = self.freq_branch(x)               # (B, 256)

        # Fuse and classify
        fused = torch.cat([sp, fr], dim=1)     # (B, 1536)
        return self.head(fused)

    def get_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        """For GradCAM — returns last spatial feature map."""
        return self.spatial_backbone(x)


def build_model_v2(freeze_backbone: bool = False) -> SentryEyeV2:
    model = SentryEyeV2()
    if freeze_backbone:
        for param in model.spatial_backbone.parameters():
            param.requires_grad = False
    return model


def count_params(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad)
    return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    m = build_model_v2()
    p = count_params(m)
    print(f"Total params    : {p['total']:,}")
    print(f"Trainable params: {p['trainable']:,}")
    x = torch.randn(2, 3, 224, 224)
    out = m(x)
    print(f"Output shape    : {out.shape}")
    print("V2 architecture OK ✅")
