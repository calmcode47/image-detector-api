"""
data/generate_diverse_v3.py
─────────────────────────────────────────────────────────────────────
Generates AI images from 4 distinct generators to build a diverse
training set. This is the most important fix for V3.

Generator characteristics:
  sdxl_turbo  — Modern photorealistic (matches the failing screenshot type)
                Ultra-fast: 4 steps per image. ~25 min for 500 images.
  dreamshaper — Artistic realism, different upsampling from SD 1.5
                22 steps per image. ~2.5 hours for 500 images.
  sd21        — Different architecture than SD 1.5, different artifacts
                25 steps per image. ~3 hours for 500 images.
  sd15_ddim   — Same SD 1.5 weights, different sampler = different artifacts
                50 steps (DDIM). ~3 hours for 500 images.

Usage:
  python data/generate_diverse_v3.py --source sdxl_turbo  --count 500
  python data/generate_diverse_v3.py --source dreamshaper --count 500
  python data/generate_diverse_v3.py --source sd21        --count 500
  python data/generate_diverse_v3.py --source sd15_ddim   --count 300
"""

import argparse
from pathlib import Path

import torch
from diffusers import (
    AutoPipelineForText2Image,
    StableDiffusionPipeline,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
)
from PIL import Image
from tqdm import tqdm

OUT = Path("data/raw/ai")
OUT.mkdir(parents=True, exist_ok=True)

# 40 diverse prompts — portraits, scenes, objects, nature
# Covering the full range of real-world AI image types
PROMPTS = [
    # Portraits — these are what modern AI excels at and what your model fails on
    "portrait of a young man in a city background, photorealistic, sharp focus",
    "portrait of a young woman with natural lighting, highly detailed skin texture",
    "candid photo of a person smiling outdoors, bokeh background, sharp",
    "a man in his 30s walking on a street, photorealistic, urban scene",
    "close-up portrait of a woman, soft lighting, photorealistic photography",
    "a teenage boy at a skateboard park, action shot, natural light",
    "a woman laughing in a café, warm light, shallow depth of field",
    "portrait of an elderly man with glasses, detailed face, studio lighting",
    "a businesswoman in a modern office, professional photography",
    "a young man at a music concert, crowd background, photorealistic",

    # Landscapes and nature
    "mountain lake at sunrise, photorealistic landscape photography",
    "dense forest in autumn light, nature photography, sharp",
    "ocean cliff at sunset, dramatic sky, high detail",
    "snowy mountain peak, blue sky, landscape photo",
    "tropical beach aerial view, clear water, natural colors",

    # Urban and architecture
    "busy city street at night, neon signs, street photography",
    "modern glass skyscraper reflecting sky, architectural photo",
    "narrow alley in old European city, cobblestones, warm light",
    "subway station interior, tiled walls, commuter crowd",
    "rooftop view of city skyline, golden hour, wide angle",

    # Animals
    "golden retriever dog running on beach, action shot, photorealistic",
    "tiger close-up in wild, sharp eyes, nature photography",
    "horse galloping in field, dynamic, countryside landscape",
    "cat sitting on windowsill, natural backlight, shallow focus",
    "eagle in flight against blue sky, wildlife photography",

    # Indoor and lifestyle
    "modern living room with large windows, interior design photo",
    "cosy coffee shop interior, warm lighting, empty morning",
    "gym with modern equipment, clean, architectural photo",
    "minimalist bedroom, white walls, natural morning light",
    "kitchen with fresh vegetables on counter, lifestyle photography",

    # Food and objects
    "bowl of ramen with steam, food photography, restaurant",
    "cup of coffee with latte art, close-up, bokeh",
    "fresh fruit on wooden table, natural light, vibrant",
    "vintage camera on surface, product photography",
    "stack of books with reading lamp, warm library light",

    # Weather and dramatic
    "storm clouds over flat plain, dramatic weather",
    "northern lights over frozen lake, astrophotography",
    "fog rolling over city at dawn, aerial perspective",
    "rainbow over green field after rain, vibrant",
    "sunset with orange clouds over ocean, landscape",
]


def load_sdxl_turbo(device: str):
    """
    SDXL-Turbo: The most important generator to add.
    Produces images IDENTICAL in style to what your model is currently failing on.
    Only needs 4 inference steps → very fast on M4.
    """
    print("  Loading SDXL-Turbo (first run ~3GB download, cached after)...")
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo",
        torch_dtype=torch.float32,
    ).to(device)
    pipe.enable_attention_slicing()
    return pipe


def load_dreamshaper(device: str):
    print("  Loading DreamShaper-8 (~4GB download, cached after)...")
    pipe = StableDiffusionPipeline.from_pretrained(
        "Lykon/dreamshaper-8",
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
        algorithm_type="dpmsolver++",
    )
    pipe.enable_attention_slicing()
    return pipe


def load_sd21(device: str):
    print("  Loading SD 2.1-base (~5GB download, cached after)...")
    pipe = StableDiffusionPipeline.from_pretrained(
        "sd2-community/stable-diffusion-2-1-base",
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
        algorithm_type="dpmsolver++",
    )
    pipe.enable_attention_slicing()
    return pipe


def load_sd15_ddim(device: str):
    print("  Loading SD 1.5 with DDIM scheduler...")
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    return pipe


def generate_batch(pipe, tag: str, count: int,
                   steps: int, guidance: float,
                   seed_offset: int, device: str,
                   turbo: bool = False):
    existing = len(list(OUT.glob(f"{tag}_*.jpg")))
    saved = 0

    print(f"\n  Generating {count} images | tag={tag} | steps={steps}")

    for i in tqdm(range(count), desc=f"  {tag}"):
        fname = OUT / f"{tag}_{existing + saved:05d}.jpg"
        if fname.exists():
            saved += 1
            continue

        seed   = seed_offset + i
        prompt = PROMPTS[i % len(PROMPTS)]
        gen    = torch.Generator(device="cpu").manual_seed(seed)

        try:
            if turbo:
                # SDXL-Turbo: guidance_scale MUST be 0.0
                result = pipe(
                    prompt=prompt,
                    num_inference_steps=steps,
                    guidance_scale=0.0,
                    width=512, height=512,
                    generator=gen,
                )
            else:
                result = pipe(
                    prompt=prompt,
                    negative_prompt="blurry, low quality, ugly, watermark",
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    width=512, height=512,
                    generator=gen,
                )

            img = result.images[0].resize((256, 256), Image.LANCZOS)
            img.save(fname, quality=95)
            saved += 1

        except Exception as e:
            print(f"\n  ⚠️  seed {seed}: {e}")
            continue

    total = len(list(OUT.glob(f"{tag}_*.jpg")))
    print(f"  ✅  {tag}: {saved} new  (total this tag: {total})")


def run(source: str, count: int):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    base_offset = len(list(OUT.glob("*.jpg"))) * 10

    print(f"\n🤖  Diverse AI Dataset Generator — V3")
    print(f"    Device : {device}")
    print(f"    Source : {source}")
    print(f"    Count  : {count}\n")

    if source == "sdxl_turbo":
        pipe = load_sdxl_turbo(device)
        generate_batch(pipe, "sdxl", count, steps=4,
                       guidance=0.0, seed_offset=base_offset,
                       device=device, turbo=True)

    elif source == "dreamshaper":
        pipe = load_dreamshaper(device)
        generate_batch(pipe, "ds8", count, steps=22,
                       guidance=7.5, seed_offset=base_offset + 10000,
                       device=device)

    elif source == "sd21":
        pipe = load_sd21(device)
        generate_batch(pipe, "sd21", count, steps=25,
                       guidance=7.5, seed_offset=base_offset + 20000,
                       device=device)

    elif source == "sd15_ddim":
        pipe = load_sd15_ddim(device)
        generate_batch(pipe, "sd15ddim", count, steps=50,
                       guidance=7.5, seed_offset=base_offset + 30000,
                       device=device)

    del pipe
    if device == "mps":
        torch.mps.empty_cache()

    print(f"\n📊  Total AI images: {len(list(OUT.glob('*.jpg')))}")
    print(f"    Breakdown:")
    for tag in ("sdxl", "ds8", "sd21", "sd15ddim", "ai"):
        n = len(list(OUT.glob(f"{tag}_*.jpg")))
        if n > 0:
            print(f"      {tag:<12}: {n}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="sdxl_turbo",
        choices=["sdxl_turbo", "dreamshaper", "sd21", "sd15_ddim"],
    )
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    run(args.source, args.count)
