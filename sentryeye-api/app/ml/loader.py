import torch
import json
import logging
import os
import time
from pathlib import Path
from app.config import settings

logger = logging.getLogger(__name__)

# Global state
_model = None
_device = None
_model_version = "unknown"
_calibration = {"threshold": 0.5, "temperature": 1.0}
_start_time = time.time()
_request_count = 0


def get_device() -> torch.device:
    """Select best available device for Apple Silicon / CUDA / CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_calibration() -> dict:
    """Load calibration threshold and temperature from JSON."""
    path = settings.CALIBRATION_PATH
    if path.exists():
        with open(path) as f:
            data = json.load(f)
        logger.info(f"Calibration loaded — threshold: {data.get('threshold', 0.5)}")
        return data
    logger.warning("calibration.json not found, using defaults.")
    return {"threshold": 0.5, "temperature": 1.0}


_idx_to_class: dict[int, str] = {0: "ai", 1: "real"}
_ai_class_idx: int = 0


def _set_class_mapping(class_to_idx_raw: dict) -> None:
    """Derive idx→class and the AI logit index from checkpoint metadata."""
    global _idx_to_class, _ai_class_idx
    if not class_to_idx_raw:
        _idx_to_class = {0: "ai", 1: "real"}
        _ai_class_idx = 0
        return

    _idx_to_class = {int(v): k for k, v in class_to_idx_raw.items()}
    ai_idx = class_to_idx_raw.get("ai")
    if ai_idx is None:
        logger.critical("Checkpoint class_to_idx missing 'ai' key: %s", class_to_idx_raw)
        _ai_class_idx = 0
        return

    _ai_class_idx = int(ai_idx)
    logger.info(
        "Class mapping loaded — ai_idx=%d, idx_to_class=%s",
        _ai_class_idx,
        _idx_to_class,
    )


def _load_model_weights(path: Path, device: torch.device):
    """
    Load your model architecture and weights.
    IMPORTANT: Replace the import and instantiation below
    with your actual V3 architecture class.
    """
    from app.ml.architecture_v3 import SentryEyeV3
    model = SentryEyeV3()
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    else:
        model.load_state_dict(checkpoint)

    class_to_idx_raw = checkpoint.get("class_to_idx") if isinstance(checkpoint, dict) else None
    _set_class_mapping(class_to_idx_raw or {})

    model.to(device)
    model.eval()
    return model


def load_model():
    """
    Load model with V3 → V2 → V1 fallback chain.
    Call this once at application startup.
    """
    global _model, _device, _model_version, _calibration

    import gc
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)

    _device = torch.device("cpu")
    _calibration = load_calibration()
    logger.info(f"Using device: {_device}")

    fallback_chain = [
        (settings.MODEL_V4_PATH, "v4"),
        (settings.MODEL_V3_PATH, "v3"),
        (settings.MODEL_V2_PATH, "v2"),
    ]

    for path, version in fallback_chain:
        if path.exists():
            try:
                _model = _load_model_weights(path, _device)
                _model_version = version
                logger.info(f"Model {version} loaded from {path}")
                gc.collect()
                _warmup()
                return
            except Exception as e:
                logger.warning(f"Failed to load {version}: {e}, trying fallback...")

    raise RuntimeError("No model weights found. Check your weights/ directory.")


def _warmup():
    """Optional warmup; skipped on low-memory hosts to reduce startup RAM."""
    global _model, _device
    if os.environ.get("SKIP_WARMUP", "false").lower() == "true":
        logger.info("Skipping model warmup (SKIP_WARMUP=true).")
        return
    logger.info("Warming up model kernels...")
    dummy = torch.zeros(1, 3, 224, 224).to(_device)
    with torch.no_grad():
        _ = _model(dummy)
    logger.info("Warmup complete.")


def get_model():
    return _model

def get_device_obj():
    return _device

def get_model_version():
    return _model_version

def get_calibration():
    return _calibration

def get_uptime():
    return time.time() - _start_time

def increment_request_count():
    global _request_count
    _request_count += 1

def get_request_count():
    return _request_count

def get_idx_to_class():
    return _idx_to_class


def get_ai_class_idx() -> int:
    return _ai_class_idx

