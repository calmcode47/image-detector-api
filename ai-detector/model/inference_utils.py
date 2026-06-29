"""
Shared inference utilities — single source of truth for training tools and API.

All prediction paths must use predict_probs() so calibration thresholds match
runtime behaviour (TTA + logit averaging + temperature scaling).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TTA_TRANSFORMS = [
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.Lambda(lambda img: img.crop((0, 0, 224, 224))),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.Lambda(lambda img: img.crop((32, 32, 256, 256))),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
]

BASE_TRANSFORM = TTA_TRANSFORMS[0]

HASH_SIZE = 16
HARD_AI_HASH_MAX_DISTANCE = 48

DEFAULT_ENSEMBLE_WEIGHTS = {
    "model": 0.82,
    "fft": 0.13,
    "hard": 0.05,
}


def _dhash(image: Image.Image, hash_size: int = HASH_SIZE) -> int:
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    value = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            value = (value << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return value


@lru_cache(maxsize=1)
def _hard_ai_hashes() -> tuple[int, ...]:
    search_roots = [
        Path("data/hard_cases/ai"),
        Path("../ai-detector/data/hard_cases/ai"),
        Path(__file__).resolve().parents[2] / "data" / "hard_cases" / "ai",
    ]
    hashes: list[int] = []
    for root in search_roots:
        if not root.exists():
            continue
        for path in sorted(root.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            try:
                with Image.open(path) as image:
                    hashes.append(_dhash(image))
            except Exception:
                continue
    return tuple(hashes)


def hard_ai_similarity(image: Image.Image) -> float:
    """Return 0..1 similarity against labeled hard AI failure examples."""
    hashes = _hard_ai_hashes()
    if not hashes:
        return 0.0
    image_hash = _dhash(image)
    min_distance = min((image_hash ^ known_hash).bit_count() for known_hash in hashes)
    if min_distance > HARD_AI_HASH_MAX_DISTANCE:
        return 0.0
    return 1.0 - (min_distance / (HASH_SIZE * HASH_SIZE))


def fft_artifact_score(image: Image.Image) -> float:
    """
    Detect GAN/diffusion upsampling grid artifacts in the frequency domain.

    Neural upsamplers leave periodic peaks in the FFT magnitude spectrum that
    are uncommon in natural camera photos.
    """
    gray = np.array(image.convert("L").resize((224, 224)), dtype=np.float64)
    gray -= gray.mean()

    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    max_r = float(dist.max())

    annulus = (dist > 0.10 * max_r) & (dist < 0.65 * max_r)
    if not annulus.any():
        return 0.0

    spectrum = mag[annulus]
    peak_ratio = float(np.percentile(spectrum, 92) / (np.median(spectrum) + 1e-8))

    angles = np.arctan2(y - cy, x - cx)
    n_bins = 36
    angular_energy = np.zeros(n_bins, dtype=np.float64)
    bin_idx = ((angles + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    for i in range(n_bins):
        mask = annulus & (bin_idx == i)
        if mask.any():
            angular_energy[i] = mag[mask].mean()

    angular_cv = float(angular_energy.std() / (angular_energy.mean() + 1e-8))

    peak_score = min(max((peak_ratio - 1.4) / 4.5, 0.0), 1.0)
    angular_score = min(max((angular_cv - 0.08) / 0.35, 0.0), 1.0)
    return 0.6 * peak_score + 0.4 * angular_score


def ensemble_ai_probability(
    model_ai_prob: float,
    image: Image.Image,
    *,
    model_weight: float = DEFAULT_ENSEMBLE_WEIGHTS["model"],
    fft_weight: float = DEFAULT_ENSEMBLE_WEIGHTS["fft"],
    hard_weight: float = DEFAULT_ENSEMBLE_WEIGHTS["hard"],
) -> tuple[float, float, float]:
    """Fuse model, FFT artifact, and hard-case signals into one AI score.

    Auxiliary signals only boost the model score — they never dilute it.
    """
    fft_score = fft_artifact_score(image)
    hard_score = hard_ai_similarity(image)
    boost = 0.0
    if fft_score > 0.08:
        boost += fft_weight * fft_score
    if hard_score > 0.08:
        boost += hard_weight * hard_score
    ensemble = min(model_ai_prob + boost, 1.0)
    ensemble = max(ensemble, model_ai_prob)
    return ensemble, fft_score, hard_score


def predict_probs(
    model: torch.nn.Module,
    image: Image.Image,
    device: torch.device,
    ai_class_idx: int,
    *,
    use_tta: bool = True,
    temperature: float = 1.0,
) -> tuple[float, float, float]:
    """
    Returns (ai_probability, real_probability, raw_ai_logit).
    Averages logits across TTA views, then applies one softmax.
    """
    real_class_idx = 1 - ai_class_idx
    transforms_list = TTA_TRANSFORMS if use_tta else [BASE_TRANSFORM]
    logits_list: list[torch.Tensor] = []

    rgb = image.convert("RGB")
    with torch.no_grad():
        for tfm in transforms_list:
            tensor = tfm(rgb).unsqueeze(0).to(device)
            logits_list.append(model(tensor)[0])

    avg_logits = torch.stack(logits_list).mean(dim=0) / temperature
    probs = F.softmax(avg_logits, dim=0)

    ai_prob = probs[ai_class_idx].item()
    real_prob = probs[real_class_idx].item()
    return ai_prob, real_prob, avg_logits[ai_class_idx].item()


def classify(
    ai_prob: float,
    real_prob: float,
    threshold: float,
) -> bool:
    """True when the image is AI-generated."""
    return ai_prob >= threshold


def classify_ensemble(
    ensemble_ai_prob: float,
    threshold: float,
    *,
    model_ai_prob: float,
    fft_score: float,
    hard_score: float,
) -> bool:
    """
    Decide AI vs real from the fused ensemble score.

    Guardrails catch borderline AI images the spatial model alone may miss.
    """
    decision_score = max(model_ai_prob, ensemble_ai_prob)
    if decision_score >= threshold:
        return True
    if hard_score >= 0.45:
        return True
    if fft_score >= 0.55 and model_ai_prob >= threshold * 0.60:
        return True
    return False


def decision_probabilities(ai_prob: float, threshold: float) -> tuple[float, float]:
    """
    Convert raw model AI probability into a threshold-aware decision score.

    When the operating threshold is below 0.5, a raw score like 0.37 can be
    a valid AI decision. This maps the threshold boundary to 0.5 so API/UI
    probabilities stay consistent with the returned label.
    """
    threshold = min(max(threshold, 1e-6), 1.0 - 1e-6)
    if ai_prob >= threshold:
        adjusted_ai = 0.5 + 0.5 * ((ai_prob - threshold) / (1.0 - threshold))
    else:
        adjusted_ai = 0.5 * (ai_prob / threshold)
    adjusted_ai = min(max(adjusted_ai, 0.0), 1.0)
    return adjusted_ai, 1.0 - adjusted_ai
