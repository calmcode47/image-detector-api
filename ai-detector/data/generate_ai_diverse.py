"""
data/generate_ai_diverse.py
─────────────────────────────────────────────────────────────────────
Generates AI images from FOUR different sources to teach the model
generalizable AI artifacts, not one generator's fingerprint.

Source 1: SD 1.5 + DPM++ 2M Karras  (you likely have these already)
Source 2: DreamShaper-8 + DPM++ 2M   (community fine-tune, diff artifacts)
Source 3: SD 2.1 + DPM++ 2M          (different architecture)
Source 4: SD 1.5 + DDIM scheduler    (same weights, different sampler artifacts)

Usage:
  python data/generate_ai_diverse.py --source dreamshaper --count 500
  python data/generate_ai_diverse.py --source sd21        --count 500
  python data/generate_ai_diverse.py --source sd15_ddim   --count 500
  python data/generate_ai_diverse.py --all                --count 500
"""

import argparse
from pathlib import Path

import torch
from diffusers import (
    StableDiffusionPipeline,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
)
from PIL import Image
from tqdm import tqdm

OUT_DIR = Path("data/raw/ai")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Same diverse prompts as before — covering 20 categories
PROMPTS = [
    "a portrait of a young woman with long hair, natural lighting, photorealistic",
    "an elderly man with glasses reading a newspaper, candid photo, sharp focus",
    "a mountain lake at sunrise, mist over water, landscape photography",
    "a golden retriever running on a beach, action shot, motion freeze",
    "a busy city street at night, neon signs, long exposure photography",
    "a bowl of ramen with steam rising, food photography, restaurant lighting",
    "a scientist in a laboratory, documentary style, detailed environment",
    "a forest trail in autumn, fallen leaves, natural soft light",
    "a modern apartment interior, design photography, clean lines",
    "a surfer on a large wave, action sports photography",
    "an old European cathedral, architectural detail, overcast sky",
    "a child laughing on a playground, candid photography, golden hour",
    "a tiger close-up in the wild, wildlife photography, sharp eyes",
    "storm clouds over a flat plain, dramatic weather photography",
    "a cozy coffee shop interior, warm window light, empty morning",
    "a cyclist on a mountain trail, forest background, action shot",
    "a close-up of a rose with dew drops, macro photography",
    "a bridge at dusk with city lights reflecting on water",
    "a gym with modern equipment, nobody present, architectural photo",
    "northern lights over a frozen lake, astrophotography, night scene",
    "fresh vegetables on a cutting board, natural light, food photography",
    "a horse galloping through a meadow, dynamic pose, countryside",
    "a lighthouse on rocky coast, stormy dramatic sky, long exposure",
    "a school of colourful fish around coral reef, underwater photography",
    "an outdoor market with colourful stalls, street photography, vibrant",
    "a wolf in snow, wildlife photography, forest background",
    "a minimalist bedroom, white walls, natural materials, daylight",
    "a waterfall in a rainforest, slow shutter, lush green",
    "two friends talking outdoors, sunny day, casual candid photo",
    "a vintage car on a country road, late afternoon golden light",
]


def make_pipe(model_id: str, scheduler_type: str, device: str):
    print(f"\n  Loading model: {model_id}")
    print(f"  (First run downloads model weights — cached after)\n")

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)

    if scheduler_type == "dpm":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="dpmsolver++",
        )
    elif scheduler_type == "ddim":
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    pipe.enable_attention_slicing()
    return pipe


def generate_batch(pipe, source_tag: str, count: int,
                   steps: int, seed_offset: int, device: str):
    existing = len(list(OUT_DIR.glob(f"{source_tag}_*.jpg")))
    saved    = 0

    for i in tqdm(range(count), desc=f"  Generating {source_tag}"):
        if saved >= count:
            break
        seed  = seed_offset + i
        fname = f"{source_tag}_{existing + saved:05d}.jpg"
        out   = OUT_DIR / fname

        if out.exists():
            saved += 1
            continue

        try:
            prompt = PROMPTS[i % len(PROMPTS)]
            gen    = torch.Generator(device="cpu").manual_seed(seed)
            result = pipe(
                prompt=prompt,
                negative_prompt=(
                    "blurry, low quality, ugly, watermark, text, "
                    "overexposed, underexposed, distorted"
                ),
                num_inference_steps=steps,
                guidance_scale=7.5,
                width=256, height=256,
                generator=gen,
            )
            result.images[0].save(out, quality=95)
            saved += 1
        except Exception as e:
            print(f"\n  ⚠️  Error at seed {seed}: {e}")
            continue

    total = len(list(OUT_DIR.glob(f"{source_tag}_*.jpg")))
    print(f"\n  ✅  {source_tag}: {saved} new images (total: {total})")


def run(source: str, count: int):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n🤖  Diverse AI Dataset Generator")
    print(f"    Device : {device}")
    print(f"    Output : {OUT_DIR}\n")

    # Current count as seed offset to avoid duplicate seeds
    seed_offset = len(list(OUT_DIR.glob("*.jpg"))) * 10

    if source in ("dreamshaper", "all"):
        pipe = make_pipe("Lykon/dreamshaper-8", "dpm", device)
        generate_batch(pipe, "ds8", count, steps=22,
                       seed_offset=seed_offset, device=device)
        del pipe
        torch.mps.empty_cache() if device == "mps" else None

    if source in ("sd21", "all"):
        pipe = make_pipe("Manojb/stable-diffusion-2-1-base",
                         "dpm", device)
        generate_batch(pipe, "sd21", count, steps=25,
                       seed_offset=seed_offset + 10000, device=device)
        del pipe
        torch.mps.empty_cache() if device == "mps" else None

    if source in ("sd15_ddim", "all"):
        pipe = make_pipe("runwayml/stable-diffusion-v1-5",
                         "ddim", device)
        generate_batch(pipe, "sd15_ddim", count, steps=50,
                       seed_offset=seed_offset + 20000, device=device)
        del pipe

    total_ai = len(list(OUT_DIR.glob("*.jpg")))
    print(f"\n📊  Total AI images in data/raw/ai/: {total_ai}")
    print(f"    Next → python data/balance_and_prepare.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", default="dreamshaper",
        choices=["dreamshaper", "sd21", "sd15_ddim", "all"],
        help="Which generator to use (default: dreamshaper)"
    )
    parser.add_argument("--count", type=int, default=500,
                        help="Images per generator (default: 500)")
    args = parser.parse_args()
    run(args.source, args.count)
