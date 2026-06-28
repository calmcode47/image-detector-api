"""
data/ingest_hard_ai.py
─────────────────────────────────────────────────────────────────────
Ingest misclassified AI images (e.g. Gemini collages) into the training
pool and create augmented copies so the model sees this failure mode often.

Usage:
  mkdir -p data/hard_cases/ai
  cp /path/to/gemini_image.png data/hard_cases/ai/
  python data/ingest_hard_ai.py
  python data/ingest_hard_ai.py --image /path/to/failure.png --augments 24
"""

from __future__ import annotations

import argparse
import io
import random
import shutil
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

HARD_DIR = Path("data/hard_cases/ai")
RAW_AI = Path("data/raw/ai")

PREFIX = "gemini_hard"


def _save_jpg(img: Image.Image, dest: Path, quality: int = 92) -> None:
    img.convert("RGB").resize((256, 256), Image.LANCZOS).save(
        dest, format="JPEG", quality=quality
    )


def _augment(img: Image.Image, seed: int) -> Image.Image:
    rng = random.Random(seed)
    out = img.convert("RGB")

    if rng.random() < 0.5:
        out = ImageOps.mirror(out)

    w, h = out.size
    crop_scale = rng.uniform(0.82, 1.0)
    cw, ch = int(w * crop_scale), int(h * crop_scale)
    x0 = rng.randint(0, max(0, w - cw))
    y0 = rng.randint(0, max(0, h - ch))
    out = out.crop((x0, y0, x0 + cw, y0 + ch))

    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.9, 1.1))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.9, 1.12))
    out = ImageEnhance.Color(out).enhance(rng.uniform(0.95, 1.08))

    if rng.random() < 0.6:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(55, 90))
        buf.seek(0)
        out = Image.open(buf).copy()

    return out


def ingest(paths: list[Path], augments: int) -> int:
    RAW_AI.mkdir(parents=True, exist_ok=True)
    HARD_DIR.mkdir(parents=True, exist_ok=True)

    existing = len(list(RAW_AI.glob(f"{PREFIX}_*.jpg")))
    saved = 0

    for src in paths:
        if not src.exists():
            print(f"  ⚠️  Skipping missing file: {src}")
            continue

        dest_hard = HARD_DIR / src.name
        if not dest_hard.exists():
            shutil.copy2(src, dest_hard)

        base = Image.open(src)
        stem = f"{PREFIX}_{existing + saved:05d}"
        _save_jpg(base, RAW_AI / f"{stem}.jpg")
        saved += 1

        for i in range(augments):
            aug = _augment(base, seed=existing * 1000 + saved * 100 + i)
            _save_jpg(aug, RAW_AI / f"{stem}_aug{i:02d}.jpg", quality=rng_quality(i))
            saved += 1

    print(f"  ✅  Ingested {len(paths)} source image(s) → {saved} training files ({PREFIX}_*)")
    return saved


def rng_quality(i: int) -> int:
    return 70 + (i * 7) % 25


def collect_sources(extra: list[str]) -> list[Path]:
    paths: list[Path] = []
    for p in sorted(HARD_DIR.glob("*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            paths.append(p)
    for raw in extra:
        paths.append(Path(raw))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest hard AI failure cases")
    parser.add_argument("--image", action="append", default=[], help="Extra image path(s)")
    parser.add_argument("--augments", type=int, default=20,
                        help="Augmented copies per source image (default: 20)")
    args = parser.parse_args()

    sources = collect_sources(args.image)
    if not sources:
        print(f"  No images found. Drop files in {HARD_DIR}/ or pass --image PATH")
    else:
        ingest(sources, args.augments)
        print("\n  Next:")
        print("    python data/balance_and_prepare.py --per_class 4000")
        print("    python model/fine_tune_v4.py --epochs 8")
