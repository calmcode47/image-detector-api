"""
model/architecture_v3.py
─────────────────────────────────────────────────────────────────────
SentryEye V3: Dual-branch spatio-frequency architecture wrapper.
Inherits from the SentryEyeV2 architecture for full compatibility.
"""

import sys
from pathlib import Path
import torch

# Establish absolute project root directory
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.architecture_v2 import SentryEyeV2, build_model_v2, count_params, FrequencyBranch

class SentryEyeV3(SentryEyeV2):
    """
    SentryEye V3 Model.
    Trained on the highly diverse multi-generator V3 dataset to achieve
    optimal generalization.
    """
    pass


def build_model_v3(freeze_backbone: bool = False) -> SentryEyeV3:
    model = SentryEyeV3()
    if freeze_backbone:
        for param in model.spatial_backbone.parameters():
            param.requires_grad = False
    return model


if __name__ == "__main__":
    m = build_model_v3()
    p = count_params(m)
    print(f"Total params    : {p['total']:,}")
    print(f"Trainable params: {p['trainable']:,}")
    print("V3 architecture OK ✅")
