import io
import logging
import time

import torch
from PIL import Image

from app.config import settings
from app.ml.inference_utils import (
    BASE_TRANSFORM,
    DEFAULT_ENSEMBLE_WEIGHTS,
    classify_ensemble,
    decision_probabilities,
    ensemble_ai_probability,
    predict_probs,
)
from app.ml.loader import (
    get_ai_class_idx,
    get_calibration,
    get_device_obj,
    get_model,
    get_model_version,
)
from app.schemas.predict import PredictionResult

_log = logging.getLogger(__name__)


def get_base_transform():
    return BASE_TRANSFORM


def get_tta_transforms():
    from app.ml.inference_utils import TTA_TRANSFORMS
    return TTA_TRANSFORMS


def validate_and_open_image(image_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.verify()
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise ValueError("Invalid or corrupt image file.")


def run_inference(
    image_bytes: bytes,
    use_tta: bool = True,
    generate_gradcam: bool = True,
) -> PredictionResult:
    start = time.perf_counter()

    calibration = get_calibration()
    temperature = calibration.get("temperature", 1.0)
    threshold = calibration.get("threshold", settings.DEFAULT_THRESHOLD)
    if use_tta is True and "use_tta" in calibration:
        use_tta = calibration.get("use_tta", True)

    img = validate_and_open_image(image_bytes)
    ai_prob, real_prob, raw_logit = predict_probs(
        get_model(),
        img,
        get_device_obj(),
        get_ai_class_idx(),
        use_tta=use_tta,
        temperature=temperature,
    )

    _log.info(
        "[INFERENCE] ai_prob=%.4f real_prob=%.4f threshold=%.2f raw_logit=%.4f",
        ai_prob,
        real_prob,
        threshold,
        raw_logit,
    )

    raw_ai_prob = ai_prob
    raw_real_prob = real_prob

    ensemble_weights = calibration.get("ensemble_weights", DEFAULT_ENSEMBLE_WEIGHTS)
    ensemble_ai_prob, fft_score, hard_score = ensemble_ai_probability(
        ai_prob,
        img,
        model_weight=ensemble_weights.get("model", DEFAULT_ENSEMBLE_WEIGHTS["model"]),
        fft_weight=ensemble_weights.get("fft", DEFAULT_ENSEMBLE_WEIGHTS["fft"]),
        hard_weight=ensemble_weights.get("hard", DEFAULT_ENSEMBLE_WEIGHTS["hard"]),
    )

    is_ai = classify_ensemble(
        ensemble_ai_prob,
        threshold,
        model_ai_prob=ai_prob,
        fft_score=fft_score,
        hard_score=hard_score,
    )

    if is_ai:
        ai_prob = max(ai_prob, ensemble_ai_prob)
        real_prob = 1.0 - ai_prob
    else:
        ai_prob = min(ai_prob, ensemble_ai_prob)
        real_prob = 1.0 - ai_prob

    _log.info(
        "[INFERENCE] ensemble=%.4f model=%.4f fft=%.4f hard=%.4f threshold=%.2f → %s",
        ensemble_ai_prob,
        raw_ai_prob,
        fft_score,
        hard_score,
        threshold,
        "AI" if is_ai else "REAL",
    )

    label = "AI_GENERATED" if is_ai else "REAL_PHOTO"
    display_ai_prob, display_real_prob = decision_probabilities(ai_prob, threshold)
    confidence = display_ai_prob if is_ai else display_real_prob

    gradcam_b64 = None
    if generate_gradcam:
        try:
            from app.ml.gradcam import generate_gradcam_overlay

            ai_idx = get_ai_class_idx()
            gradcam_b64 = generate_gradcam_overlay(
                get_model(),
                get_device_obj(),
                img,
                get_base_transform(),
                target_class_idx=ai_idx if is_ai else (1 - ai_idx),
            )
        except Exception:
            pass

    elapsed_ms = (time.perf_counter() - start) * 1000

    return PredictionResult(
        label=label,
        confidence=round(confidence, 4),
        is_ai_generated=is_ai,
        ai_probability=round(display_ai_prob, 4),
        real_probability=round(display_real_prob, 4),
        raw_score=round(raw_logit, 6),
        threshold_used=threshold,
        raw_ai_probability=round(raw_ai_prob, 4),
        raw_real_probability=round(raw_real_prob, 4),
        ensemble_ai_probability=round(ensemble_ai_prob, 4),
        fft_artifact_score=round(fft_score, 4),
        hard_ai_similarity=round(hard_score, 4),
        gradcam_overlay=gradcam_b64,
        inference_ms=round(elapsed_ms, 2),
        model_version=get_model_version(),
    )
