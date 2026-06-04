"""Unit tests for model architecture."""
import torch
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_v3_forward_pass():
    from model.architecture_v3 import SentryEyeV3
    model = SentryEyeV3()
    x   = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 2), f"Expected (2,2), got {out.shape}"


def test_v3_param_count():
    from model.architecture_v3 import SentryEyeV3, count_params
    model = SentryEyeV3()
    p = count_params(model)
    # Should be roughly 21-22M total
    assert 20_000_000 < p["total"] < 25_000_000


def test_v3_gradcam_features():
    from model.architecture_v3 import SentryEyeV3
    model = SentryEyeV3()
    x    = torch.randn(1, 3, 224, 224)
    feat = model.get_spatial_features(x)
    # Last conv feature map should be (1, 1280, 7, 7)
    assert feat.shape[0] == 1
    assert feat.shape[1] == 1280


def test_weight_loading():
    from model.architecture_v3 import SentryEyeV3
    weights = Path("weights/detector_v3_best.pth")
    if not weights.exists():
        pytest.skip("Weights file not found — run training first")
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    assert ckpt.get("model_version") == "v3"
    assert ckpt.get("val_acc", 0) > 0.95   # should be > 95%
    model = SentryEyeV3()
    model.load_state_dict(ckpt["model_state"])


def test_frequency_branch_fft():
    from model.architecture_v3 import FrequencyBranch
    branch = FrequencyBranch()
    x      = torch.randn(2, 3, 224, 224)
    # fft_map should return single-channel normalized map
    fft    = branch.fft_map(x)
    assert fft.shape == (2, 1, 224, 224)
    assert fft.min() >= 0.0
    assert fft.max() <= 1.0 + 1e-5   # float tolerance
