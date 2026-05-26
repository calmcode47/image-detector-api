"""
data/generate_ai.py
─────────────────────────────────────────────────────────────────────
Generates AI images locally using Stable Diffusion 1.5.
No API key. No cloud. Runs on Apple M4 via MPS.

First run downloads SD 1.5 (~4GB, cached permanently).
Each image takes ~15–25 seconds on M4.

Usage:
  python data/generate_ai.py --count 2000
  python data/generate_ai.py --count 500 --start_seed 9999
"""

import argparse
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from pathlib import Path
from tqdm import tqdm

OUTPUT_DIR = Path("data/raw/ai")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 200 diverse prompts across 20 categories
# Diversity is critical — the model must generalize across subjects
PROMPTS = [
    # Portraits and people
    "a portrait of a young woman with long brown hair, natural lighting, photorealistic",
    "an elderly man with a white beard sitting in a park, candid photo",
    "a businessman in a suit walking through a city, street photography",
    "a child laughing on a playground, golden hour, sharp focus",
    "a scientist in a laboratory examining samples, documentary photo",
    "a woman reading a book in a coffee shop, soft window light",
    "a chef preparing food in a restaurant kitchen, action shot",
    "two friends talking outdoors on a sunny day, casual photography",
    "a musician playing guitar on a small stage, concert lighting",
    "a young athlete running on a track, motion blur, sports photography",

    # Landscapes and nature
    "a mountain lake at sunrise, mist over water, photorealistic",
    "a dense forest path in autumn, fallen leaves, natural light",
    "a desert landscape with sand dunes at sunset, dramatic sky",
    "ocean waves crashing on rocky cliffs, long exposure photography",
    "a green meadow with wildflowers, shallow depth of field",
    "a snowy mountain peak under clear blue sky, landscape photo",
    "a tropical beach with turquoise water, aerial view",
    "a canyon at golden hour, dramatic shadows and light",
    "a misty valley with pine trees, early morning fog",
    "a volcanic landscape with lava flows, dramatic lighting",

    # Animals
    "a golden retriever dog running in a field, motion freeze",
    "a close-up portrait of a tiger in the wild, sharp eyes",
    "a group of elephants walking across a savanna, wildlife photo",
    "a bald eagle in flight against a blue sky, telephoto lens",
    "a colorful parrot perched on a branch, macro photography",
    "a horse galloping through a meadow, dynamic pose",
    "a cat sitting on a windowsill, soft backlight, portrait",
    "a school of fish underwater, coral reef, scuba photography",
    "a wolf standing in snow, forest background, wildlife",
    "a butterfly on a flower, extreme macro, vibrant colors",

    # Urban and architecture
    "a busy city street at night with neon signs, long exposure",
    "an old European cathedral facade, detailed stonework, overcast sky",
    "a modern glass skyscraper reflecting clouds, architectural photo",
    "a narrow alley in an old city, cobblestones, warm light",
    "a suspension bridge at dusk, city lights, wide angle",
    "an empty subway station with tiled walls, urban photography",
    "a traditional Japanese temple surrounded by cherry blossoms",
    "a lighthouse on a rocky coast, stormy sky, dramatic",
    "an outdoor market with colorful stalls, street photography",
    "a rooftop garden with city skyline in background, daytime",

    # Food and objects
    "a breakfast spread on a wooden table, natural light, food photography",
    "a cup of coffee with latte art, close-up, shallow depth of field",
    "fresh vegetables arranged on a cutting board, natural lighting",
    "a stack of books on a desk with a reading lamp, cozy",
    "a vintage camera on a wooden surface, product photography",
    "a bowl of ramen with steam rising, restaurant lighting",
    "a slice of layered cake on a plate, macro food photo",
    "a glass of wine with bokeh background, elegant setting",
    "fresh fruit at a farmers market, vibrant colors, outdoor",
    "a wooden workshop with tools hanging on the wall, warm light",

    # Indoor and lifestyle
    "a living room with large windows and natural light, interior design",
    "a person meditating outdoors in a park, morning light",
    "a gym with modern equipment, nobody present, clean",
    "a library with tall bookshelves and reading chairs, warm",
    "a minimalist bedroom with white walls and natural materials",
    "a home office setup with a computer and plants, productive",
    "a yoga studio with wooden floors and large windows, morning",
    "a bath with candles and rose petals, relaxation photography",
    "a garden patio with outdoor furniture, summer afternoon",
    "a record store with vinyl albums, casual customer browsing",

    # Weather and sky
    "storm clouds over a flat plain, dramatic weather photography",
    "a rainbow over a field after rain, vibrant colors",
    "a starry night sky over mountains, astrophotography",
    "fog rolling over a city at dawn, aerial view",
    "a lightning strike over a landscape, long exposure",
    "northern lights over a frozen lake, night photography",
    "a sunset with orange and purple clouds over the ocean",
    "snow falling in a city park, quiet winter scene",
    "a heat haze over a desert road, telephoto compression",
    "cumulus clouds over a green landscape, wide angle",

    # Sports and action
    "a surfer riding a large wave, action sports photography",
    "a basketball player dunking, indoor arena, motion freeze",
    "a cyclist on a mountain trail, action shot, forest",
    "a rock climber on a cliff face, dynamic pose, outdoor",
    "a swimmer mid-stroke in a pool, underwater photography",
    "a soccer match in progress, stadium crowd, sport photo",
    "a dancer in motion on a stage, artistic lighting",
    "a kayaker in white water rapids, adventure sports",
    "a marathoner crossing a finish line, crowd cheering",
    "a tennis player serving, action freeze, outdoor court",
]


def generate(count: int, start_seed: int = 0):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n🤖  Generating {count} AI images")
    print(f"    Device : {device}")
    print(f"    Model  : Stable Diffusion 1.5")
    print("    (First run downloads ~4GB — cached forever after)\n")

    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)

    # DPM++ 2M Karras — best quality/speed ratio
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
        algorithm_type="dpmsolver++",
    )
    pipe.enable_attention_slicing()

    existing = len(list(OUTPUT_DIR.glob("ai_*.jpg")))
    saved = 0

    for i in tqdm(range(count), desc="Generating AI images"):
        seed   = start_seed + i
        prompt = PROMPTS[i % len(PROMPTS)]
        fname  = f"ai_{existing + saved:05d}.jpg"
        out    = OUTPUT_DIR / fname

        if out.exists():
            saved += 1
            continue

        try:
            gen    = torch.Generator(device="cpu").manual_seed(seed)
            result = pipe(
                prompt=prompt,
                negative_prompt="blurry, low quality, ugly, watermark, text",
                num_inference_steps=22,
                guidance_scale=7.5,
                width=256, height=256,
                generator=gen,
            )
            result.images[0].save(out, quality=95)
            saved += 1
        except Exception as e:
            print(f"\n  ⚠️  Seed {seed}: {e}")
            continue

    total = len(list(OUTPUT_DIR.glob("ai_*.jpg")))
    print(f"\n  ✅  Generated {saved} new AI images")
    print(f"      Total AI images: {total}")
    print(f"      Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count",      type=int, default=2000)
    parser.add_argument("--start_seed", type=int, default=0,
                        help="Starting seed (use different values for more batches)")
    args = parser.parse_args()
    generate(args.count, args.start_seed)
