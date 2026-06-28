"""
Shared inference utilities — single source of truth for training tools and API.

All prediction paths must use predict_probs() so calibration thresholds match
runtime behaviour (TTA + logit averaging + temperature scaling).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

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
HARD_AI_HASH_MAX_DISTANCE = 58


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
