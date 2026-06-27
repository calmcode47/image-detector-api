"""
data/download_real.py
─────────────────────────────────────────────────────────────────────
Downloads real photographs from two confirmed-free direct sources.

Sources:
  COCO 2017 validation — 5000 diverse real photos
  Oxford IIIT Pets     — 7349 real pet photos

Usage:
  python data/download_real.py --source coco  --count 2000
  python data/download_real.py --source pets  --count 2000
  python data/download_real.py --source both  --count 2000
"""

import argparse
import json
import os
import tarfile
import urllib.request
import urllib.parse
import zipfile
from pathlib import Path

from PIL import Image
from tqdm import tqdm

OUTPUT_DIR = Path("data/raw/real")
TMP_DIR    = Path("data/tmp")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = 256   # resize all to 256×256 for consistency


def dl(url: str, dest: Path, desc: str = ""):
    """Download with progress bar."""
    def hook(count, block, total):
        if not hasattr(hook, "bar"):
            hook.bar = tqdm(total=total, unit="B",
                            unit_scale=True, desc=desc)
        hook.bar.update(block)
    urllib.request.urlretrieve(url, dest, hook)
    if hasattr(hook, "bar"):
        hook.bar.close()


def save_image(src_path: Path, dest_name: str) -> bool:
    """Resize and save a single image."""
    try:
        img = Image.open(src_path).convert("RGB")
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
        img.save(OUTPUT_DIR / dest_name, quality=95)
        return True
    except Exception:
        return False


def download_coco(count: int):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    print(f"\n📷  COCO 2017 Validation — {count} real photos")
    print("    Source: images.cocodataset.org (direct, no login)\n")

    # Download annotation file to get image URLs
    ann_zip = TMP_DIR / "coco_ann.zip"
    if not ann_zip.exists():
        dl("http://images.cocodataset.org/annotations/"
           "annotations_trainval2017.zip",
           ann_zip, "COCO annotations")
        with zipfile.ZipFile(ann_zip) as z:
            z.extractall(TMP_DIR)

    with open(TMP_DIR / "annotations" / "captions_val2017.json") as f:
        data = json.load(f)

    urls = [img["coco_url"] for img in data["images"]]
    existing = len(list(OUTPUT_DIR.glob("coco_*.jpg")))
    
    needed_count = count - existing
    if needed_count <= 0:
        print(f"  Already have {existing} COCO real images saved.")
        return

    print(f"  Need to download {needed_count} images (already have {existing})")

    # Select candidates (slightly more than needed in case of failures)
    candidate_urls = urls[:int(needed_count * 1.2)]

    def download_single(idx, url):
        fname = f"coco_{existing + idx:05d}.jpg"
        if (OUTPUT_DIR / fname).exists():
            return True
        try:
            tmp = TMP_DIR / f"coco_tmp_{idx}.jpg"
            urllib.request.urlretrieve(url, tmp)
            success = save_image(tmp, fname)
            if tmp.exists():
                tmp.unlink()
            return success
        except Exception:
            return False

    saved = 0
    with ThreadPoolExecutor(max_workers=25) as executor:
        futures = {}
        for idx, url in enumerate(candidate_urls):
            if idx >= needed_count:
                break
            futures[executor.submit(download_single, idx, url)] = idx

        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading COCO (Parallel)"):
            if future.result():
                saved += 1

    print(f"  ✅  Saved {saved} new (total {existing + saved}) COCO real images → {OUTPUT_DIR}")


# ── Source 2: Oxford IIIT Pets ────────────────────────────────────────────
def download_pets(count: int):
    print(f"\n🐾  Oxford IIIT Pets — {count} real pet photos")
    print("    Source: robots.ox.ac.uk (direct, no login)\n")

    tar_path = TMP_DIR / "pets.tar.gz"
    if not tar_path.exists():
        dl("https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
           tar_path, "Oxford Pets images (~780MB)")

    extract_dir = TMP_DIR / "pets_images"
    if not extract_dir.exists():
        print("  Extracting...")
        with tarfile.open(tar_path) as t:
            t.extractall(TMP_DIR)
        # The extracted folder is called 'images'
        (TMP_DIR / "images").rename(extract_dir)

    all_imgs = sorted(extract_dir.glob("*.jpg"))
    existing = len(list(OUTPUT_DIR.glob("pets_*.jpg")))
    saved = 0

    for path in tqdm(all_imgs[:count], desc="Pets images"):
        fname = f"pets_{existing + saved:05d}.jpg"
        if (OUTPUT_DIR / fname).exists():
            saved += 1
            continue
        if save_image(path, fname):
            saved += 1

    print(f"  ✅  Saved {saved} Pets real images → {OUTPUT_DIR}")


def download_flickr(count: int, image_size: int = 256):
    """
    Downloads Flickr30k images — professional photography.
    These include studio portraits, product shots, events.
    Exactly the type of 'too clean' real images that trigger false positives.
    """
    from datasets import load_dataset

    print(f"\n📸  Flickr30k — Professional photography ({count} images)")
    print("    Source: HuggingFace lmms-lab/flickr30k (open, no login)\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ds      = load_dataset("lmms-lab/flickr30k", split="test", streaming=True)
    existing = len(list(OUTPUT_DIR.glob("flickr_*.jpg")))
    saved   = 0

    for sample in tqdm(ds, total=count, desc="Flickr30k"):
        if saved >= count:
            break
        try:
            img  = sample.get("image")
            if not isinstance(img, Image.Image):
                continue
            img  = img.convert("RGB").resize(
                (image_size, image_size), Image.LANCZOS)
            fname = f"flickr_{existing + saved:05d}.jpg"
            img.save(OUTPUT_DIR / fname, quality=95)
            saved += 1
        except Exception:
            continue

    print(f"  ✅  Saved {saved} Flickr real images → {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="both",
                        choices=["coco", "pets", "flickr", "both"])
    parser.add_argument("--count", type=int, default=2000,
                        help="Images per source (default: 2000)")
    args = parser.parse_args()

    if args.source in ("coco", "both"):
        download_coco(args.count)
    if args.source in ("pets", "both"):
        download_pets(args.count)
    if args.source == "flickr":
        download_flickr(args.count)

    total = len(list(OUTPUT_DIR.glob("*.jpg")))
    print(f"\n📊  Total real images: {total}")
    print(f"    Saved to: {OUTPUT_DIR}")
