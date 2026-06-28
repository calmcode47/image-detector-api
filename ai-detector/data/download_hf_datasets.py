"""
data/download_hf_datasets.py
─────────────────────────────────────────────────────────────────────
Downloads diverse, pre-made AI-generated image datasets from
Hugging Face to cover modern generators the model has never seen.

Datasets downloaded:
  1. CIFAKE          — 60k images (CIFAR-10 real + AI generated via SD 1.4)
  2. ArtiFact        — Diverse multi-generator dataset (SD, Midjourney, DALL-E)
  3. lmms-lab/flickr30k — Professional photography, substituted for offline RAISE-1k

Why these specifically:
  CIFAKE covers the SD 1.x family comprehensively.
  ArtiFact covers Midjourney v4/v5, DALL-E 2, Stable Diffusion XL.
  RAISE (Flickr30k) covers real photos that look professional (not phone snaps).

Usage:
  pip install datasets huggingface_hub
  python data/download_hf_datasets.py --dataset cifake  --count 3000
  python data/download_hf_datasets.py --dataset artifact --count 2000
  python data/download_hf_datasets.py --dataset raise   --count 3000
  python data/download_hf_datasets.py --all --count 2000
"""

import argparse
import random
import shutil
from pathlib import Path

from PIL import Image
from tqdm import tqdm

RAW_AI   = Path("data/raw/ai")
RAW_REAL = Path("data/raw/real")
RAW_AI.mkdir(parents=True, exist_ok=True)
RAW_REAL.mkdir(parents=True, exist_ok=True)


# ── CIFAKE ────────────────────────────────────────────────────────────────────

def download_cifake(count: int):
    """
    CIFAKE: 60k real (CIFAR-10) + 60k AI (Stable Diffusion 1.4) images.
    Label 0 = REAL, Label 1 = FAKE (AI).
    https://huggingface.co/datasets/gcavalli/CIFAKE
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ❌  Run: pip install datasets")
        return

    print("\n📦  Downloading CIFAKE dataset (SD 1.4 images)...")
    ds = load_dataset("dragonintelligence/CIFAKE-image-dataset", split="train")

    ai_saved   = len(list(RAW_AI.glob("cifake_*.jpg")))
    real_saved = len(list(RAW_REAL.glob("cifake_*.jpg")))
    ai_target   = count
    real_target = count

    print(f"  Already have: {ai_saved} AI, {real_saved} real (CIFAKE)")

    for item in tqdm(ds, desc="  CIFAKE"):
        if ai_saved >= ai_target and real_saved >= real_target:
            break

        img   = item["image"]
        label = item["label"]  # 0=real (CIFAR), 1=fake (SD-generated)

        # Upscale CIFAR 32x32 to 256x256 (LANCZOS avoids blocky artifacts)
        img = img.convert("RGB").resize((256, 256), Image.LANCZOS)

        if label == 1 and ai_saved < ai_target:
            img.save(RAW_AI / f"cifake_{ai_saved:05d}.jpg", quality=92)
            ai_saved += 1
        elif label == 0 and real_saved < real_target:
            img.save(RAW_REAL / f"cifake_{real_saved:05d}.jpg", quality=92)
            real_saved += 1

    print(f"  ✅  CIFAKE: {ai_saved} AI images, {real_saved} real images saved.")


# ── ArtiFact ──────────────────────────────────────────────────────────────────

def download_artifact(count: int):
    """
    ArtiFact: Multi-generator dataset covering SD 1.x, SDXL, Midjourney,
    DALL-E 2, Glide, VQGAN, and more.
    Uses mvkvc/artifact-10k repository on Hugging Face.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ❌  Run: pip install datasets")
        return

    print("\n📦  Downloading ArtiFact dataset (multi-generator)...")
    ds = load_dataset("mvkvc/artifact-10k", split="train")

    ai_saved   = len(list(RAW_AI.glob("artifact_*.jpg")))
    real_saved = len(list(RAW_REAL.glob("artifact_*.jpg")))
    ai_target   = count
    real_target = count

    print(f"  Already have: {ai_saved} AI, {real_saved} real (ArtiFact)")

    for item in tqdm(ds, desc="  ArtiFact"):
        if ai_saved >= ai_target and real_saved >= real_target:
            break
        try:
            img   = item["image"].convert("RGB").resize((256, 256), Image.LANCZOS)
            label = item["label"]  # 0=ai, 1=real

            if label == 0 and ai_saved < ai_target:
                img.save(RAW_AI / f"artifact_{ai_saved:05d}.jpg", quality=92)
                ai_saved += 1
            elif label == 1 and real_saved < real_target:
                img.save(RAW_REAL / f"artifact_{real_saved:05d}.jpg", quality=92)
                real_saved += 1
        except Exception:
            continue

    print(f"  ✅  ArtiFact: {ai_saved} AI images, {real_saved} real images saved.")



# ── RAISE (real camera photos) ────────────────────────────────────────────────

def download_raise(count: int):
    """
    RAISE-1k replacement: Uses Flickr30k (lmms-lab/flickr30k) to download
    high-quality, professional photographs (substituting the offline elsaEU/RAISE1k).
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ❌  Run: pip install datasets")
        return

    print("\n📦  Downloading Flickr30k real photos (substituting RAISE-1k)...")
    ds = load_dataset("lmms-lab/flickr30k", split="test", streaming=True)

    real_saved = len(list(RAW_REAL.glob("raise_*.jpg")))
    print(f"  Already have: {real_saved} (RAISE real)")

    for item in tqdm(ds, desc="  RAISE (Flickr30k)"):
        if real_saved >= count:
            break
        try:
            img = item["image"].convert("RGB").resize((256, 256), Image.LANCZOS)
            img.save(RAW_REAL / f"raise_{real_saved:05d}.jpg", quality=92)
            real_saved += 1
        except Exception:
            continue

    print(f"  ✅  RAISE (Flickr30k): {real_saved} real images saved.")


# ── GenImage (DALL-E 3, Midjourney v5, SDXL, Wukong) ─────────────────────────

def download_genimage(count: int):
    """
    GenImage replacement: Uses ehristoforu/midjourney-images to download
    high-quality Midjourney V5/V6 generated images (substituting the offline feizc/GenImage).
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ❌  Run: pip install datasets")
        return

    import os
    os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"

    print("\n📦  Downloading Midjourney generated images (substituting GenImage)...")
    # Streaming=True to avoid downloading the entire dataset
    ds = load_dataset("ehristoforu/midjourney-images", split="train",
                      streaming=True)

    ai_saved = len(list(RAW_AI.glob("genimage_*.jpg")))
    print(f"  Already have: {ai_saved} (GenImage AI)")

    for item in tqdm(ds, desc="  GenImage (MJ)", total=count):
        if ai_saved >= count:
            break
        try:
            img = item["image"].convert("RGB").resize((256, 256), Image.LANCZOS)
            img.save(RAW_AI / f"genimage_{ai_saved:05d}.jpg", quality=92)
            ai_saved += 1
        except Exception:
            continue

    print(f"  ✅  GenImage (MJ): {ai_saved} AI images saved.")


# ── Defactify (SD3, SD2.1, SDXL, DALL-E 3, Midjourney v6) ─────────────────────

def download_defactify(count: int):
    """
    Defactify / MS COCOAI: modern commercial generators the model often misses.
    Label_A == 0 → real COCO photo; Label_A == 1 → AI (Label_B = generator id).
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ❌  Run: pip install datasets")
        return

    print("\n📦  Downloading Defactify AI images (SD3, SDXL, DALL-E 3, MJ v6)...")
    ds = load_dataset(
        "Rajarshi-Roy-research/Defactify_Image_Dataset",
        split="train",
        streaming=True,
    )

    ai_saved = len(list(RAW_AI.glob("defactify_*.jpg")))
    print(f"  Already have: {ai_saved} (Defactify AI)")

    for item in tqdm(ds, desc="  Defactify", total=count * 3):
        if ai_saved >= count:
            break
        try:
            if int(item["Label_A"]) == 0:
                continue
            img = item["Image"].convert("RGB").resize((256, 256), Image.LANCZOS)
            gen_id = int(item["Label_B"])
            img.save(
                RAW_AI / f"defactify_{ai_saved:05d}_g{gen_id}.jpg",
                quality=92,
            )
            ai_saved += 1
        except Exception:
            continue

    print(f"  ✅  Defactify: {ai_saved} AI images saved.")


# ── Summary ───────────────────────────────────────────────────────────────────

def print_summary():
    ai_total   = len(list(RAW_AI.glob("*.jpg")))
    real_total = len(list(RAW_REAL.glob("*.jpg")))

    print(f"\n{'='*54}")
    print(f"  📊  Raw Dataset Summary")
    print(f"{'='*54}")
    print(f"  AI   images : {ai_total:,}")
    print(f"  Real images : {real_total:,}")
    print(f"  Total       : {ai_total + real_total:,}")
    print(f"\n  Breakdown by source:")
    for tag in ("cifake", "artifact", "genimage", "defactify", "gemini_hard",
                "sdxl", "ds8", "sd21", "sd15ddim"):
        n = len(list(RAW_AI.glob(f"{tag}_*.jpg")))
        if n > 0:
            print(f"    AI  — {tag:<12}: {n:>5}")
    for tag in ("cifake", "raise"):
        n = len(list(RAW_REAL.glob(f"{tag}_*.jpg")))
        if n > 0:
            print(f"    Real— {tag:<12}: {n:>5}")

    print(f"\n  ✅  Next step:")
    print(f"  python data/balance_and_prepare.py --per_class {min(ai_total, real_total)}")
    print(f"{'='*54}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download diverse AI/real image datasets from Hugging Face"
    )
    parser.add_argument("--dataset",
                        choices=["cifake", "artifact", "raise", "genimage",
                                 "defactify"],
                        help="Which dataset to download")
    parser.add_argument("--all",    action="store_true",
                        help="Download all datasets")
    parser.add_argument("--count",  type=int, default=2000,
                        help="Max images per class to download (default: 2000)")
    args = parser.parse_args()

    if args.all:
        download_cifake(args.count)
        download_raise(args.count)
        download_artifact(args.count)
        download_genimage(args.count)
    elif args.dataset == "cifake":
        download_cifake(args.count)
    elif args.dataset == "artifact":
        download_artifact(args.count)
    elif args.dataset == "raise":
        download_raise(args.count)
    elif args.dataset == "genimage":
        download_genimage(args.count)
    elif args.dataset == "defactify":
        download_defactify(args.count)
    else:
        parser.print_help()

    print_summary()
