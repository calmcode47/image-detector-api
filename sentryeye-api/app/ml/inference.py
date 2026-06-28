import io
import logging
import time

import torch
from PIL import Image

from app.config import settings
from app.ml.inference_utils import (
    BASE_TRANSFORM,
    classify,
    decision_probabilities,
    hard_ai_similarity,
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
    is_ai = classify(ai_prob, real_prob, threshold)
    hard_ai_score = hard_ai_similarity(img)
    hard_ai_override = False
    if not is_ai and hard_ai_score >= 0.77:
        hard_ai_override = True
        is_ai = True
        ai_prob = max(ai_prob, min(0.85, 0.50 + (0.35 * hard_ai_score)))
        real_prob = 1.0 - ai_prob
        _log.info(
            "[INFERENCE] hard AI guardrail activated score=%.4f adjusted_ai_prob=%.4f",
            hard_ai_score,
            ai_prob,
        )

    label = "AI_GENERATED" if is_ai else "REAL_PHOTO"
    decision_margin = abs(raw_ai_prob - threshold)
    is_uncertain = not hard_ai_override and decision_margin < 0.08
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
        is_uncertain=is_uncertain,
        decision_margin=round(decision_margin, 4),
        raw_ai_probability=round(raw_ai_prob, 4),
        raw_real_probability=round(raw_real_prob, 4),
        gradcam_overlay=gradcam_b64,
        inference_ms=round(elapsed_ms, 2),
        model_version=get_model_version(),
    )
