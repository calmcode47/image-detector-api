"""Shared checkpoint loading for SentryEye v1–v4."""

from __future__ import annotations

import torch
import torch.nn as nn


def build_model_for_version(version: str) -> nn.Module:
    if version in ("v2", "v3", "v4"):
        from model.architecture_v3 import SentryEyeV3
        return SentryEyeV3()
    from model.architecture import AIDetector
    return AIDetector()


def load_checkpoint(weights_path: str, device: torch.device):
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    version = ckpt.get("model_version", "v1")
    model = build_model_for_version(version)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    class_to_idx = ckpt.get("class_to_idx", {"ai": 0, "real": 1})
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    return model, version, class_to_idx, idx_to_class
