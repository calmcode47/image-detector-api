"""Tests for data pipeline integrity."""
import json
import pytest
from pathlib import Path


def test_processed_data_exists():
    data_dir = Path("data/processed")
    if not data_dir.exists():
        pytest.skip("Processed data not built — run balance_and_prepare.py")
    for split in ("train", "val", "test"):
        for cls in ("real", "ai"):
            d = data_dir / split / cls
            assert d.exists(), f"Missing: {d}"
            imgs = list(d.glob("*.jpg"))
            assert len(imgs) > 0, f"No images in {d}"


def test_dataset_balance():
    data_dir = Path("data/processed")
    if not data_dir.exists():
        pytest.skip("Processed data not built")
    for split in ("train", "val", "test"):
        real_n = len(list((data_dir / split / "real").glob("*.jpg")))
        ai_n   = len(list((data_dir / split / "ai").glob("*.jpg")))
        assert real_n == ai_n, (
            f"{split}: real={real_n} != ai={ai_n}. Dataset is imbalanced."
        )


def test_calibration_file():
    cal = Path("weights/calibration.json")
    if not cal.exists():
        pytest.skip("calibration.json not found — run calibrate.py")
    with open(cal) as f:
        data = json.load(f)
    assert "threshold" in data
    assert 0.0 < data["threshold"] < 1.0


def test_weights_security():
    """Verify all weight files can be loaded with weights_only=True."""
    import torch
    weights_dir = Path("weights")
    if not weights_dir.exists():
        pytest.skip("No weights directory")
    for pth in weights_dir.glob("*.pth"):
        try:
            torch.load(pth, map_location="cpu", weights_only=True)
        except Exception as e:
            pytest.fail(f"{pth.name} failed with weights_only=True: {e}")
