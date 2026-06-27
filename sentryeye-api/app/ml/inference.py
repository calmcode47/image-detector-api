import io
import logging
import time

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from app.ml.loader import (
    get_ai_class_idx,
    get_calibration,
    get_device_obj,
    get_model,
    get_model_version,
)
from app.schemas.predict import PredictionResult

_log = logging.getLogger(__name__)

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def get_base_transform():
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def get_tta_transforms():
    """
  5 deterministic TTA views aligned with ai-detector/api/server.py.
  Averages per-view softmax probabilities (not logits) for stable scores.
    """
    norm = T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD)
    return [
        T.Compose([T.Resize((224, 224)), T.ToTensor(), norm]),
        T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(p=1.0), T.ToTensor(), norm]),
        T.Compose([T.Resize((256, 256)), T.CenterCrop(224), T.ToTensor(), norm]),
        T.Compose([
            T.Resize((256, 256)),
            T.Lambda(lambda i: i.crop((0, 0, 224, 224))),
            T.ToTensor(),
            norm,
        ]),
        T.Compose([
            T.Resize((256, 256)),
            T.Lambda(lambda i: i.crop((32, 32, 256, 256))),
            T.ToTensor(),
            norm,
        ]),
    ]


def validate_and_open_image(image_bytes: bytes) -> Image.Image:
    """Validate file is a real image and return PIL Image in RGB."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.verify()
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise ValueError("Invalid or corrupt image file.")


def _predict_ai_probability(
    img: Image.Image,
    *,
    use_tta: bool,
    temperature: float,
) -> tuple[float, float]:
    """Return (ai_probability, raw_ai_logit) for a single image."""
    model = get_model()
    device = get_device_obj()
    ai_idx = get_ai_class_idx()

    transforms = get_tta_transforms() if use_tta else [get_base_transform()]
    ai_probs: list[float] = []
    raw_logits: list[float] = []

    with torch.no_grad():
        for tfm in transforms:
            tensor = tfm(img).unsqueeze(0).to(device)
            logits = model(tensor)[0]
            scaled = logits / temperature
            probs = F.softmax(scaled, dim=0)
            ai_probs.append(probs[ai_idx].item())
            raw_logits.append(logits[ai_idx].item())

    ai_prob = sum(ai_probs) / len(ai_probs)
    raw_logit = sum(raw_logits) / len(raw_logits)
    return ai_prob, raw_logit


def run_inference(
    image_bytes: bytes,
    use_tta: bool = True,
    generate_gradcam: bool = True,
) -> PredictionResult:
    """
    Full inference pipeline:
    1. Validate and open image
    2. Run TTA (or single-pass) inference with probability averaging
    3. Apply temperature scaling
    4. Apply calibrated threshold on AI probability
    5. Optionally generate Grad-CAM
    """
    start = time.perf_counter()

    calibration = get_calibration()
    threshold = calibration.get("threshold", 0.5)
    temperature = calibration.get("temperature", 1.0)

    img = validate_and_open_image(image_bytes)
    ai_prob, raw_logit = _predict_ai_probability(
        img,
        use_tta=use_tta,
        temperature=temperature,
    )
    real_prob = 1.0 - ai_prob

    _log.info(
        "[INFERENCE] ai_prob=%.4f real_prob=%.4f threshold=%.2f raw_logit=%.4f",
        ai_prob,
        real_prob,
        threshold,
        raw_logit,
    )

    is_ai = ai_prob >= threshold
    label = "AI_GENERATED" if is_ai else "REAL_PHOTO"
    confidence = ai_prob if is_ai else real_prob

    gradcam_b64 = None
    if generate_gradcam:
        try:
            from app.ml.gradcam import generate_gradcam_overlay

            gradcam_b64 = generate_gradcam_overlay(
                get_model(),
                get_device_obj(),
                img,
                get_base_transform(),
                target_class_idx=get_ai_class_idx() if is_ai else (1 - get_ai_class_idx()),
            )
        except Exception:
            pass

    elapsed_ms = (time.perf_counter() - start) * 1000

    return PredictionResult(
        label=label,
        confidence=round(confidence, 4),
        is_ai_generated=is_ai,
        ai_probability=round(ai_prob, 4),
        real_probability=round(real_prob, 4),
        raw_score=round(raw_logit, 6),
        threshold_used=threshold,
        gradcam_overlay=gradcam_b64,
        inference_ms=round(elapsed_ms, 2),
        model_version=get_model_version(),
    )
