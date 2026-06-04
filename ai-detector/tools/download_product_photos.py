"""
tools/download_product_photos.py
─────────────────────────────────────────────────────────────────────
Downloads clean product photography on white/grey backgrounds from
the Flickr Creative Commons public feed.

Usage:
  python tools/download_product_photos.py --count 500
"""

import argparse
import json
import os
import sys
import urllib.request
import urllib.parse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# Resolve project root dynamically
current_dir = Path(__file__).resolve().parent.parent
if (current_dir / "ai-detector").exists():
    project_root = current_dir / "ai-detector"
else:
    project_root = current_dir

sys.path.insert(0, str(project_root))

OUTPUT_DIR = project_root / "data/raw/real"
TMP_DIR    = project_root / "data/tmp"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = 256

FLICKR_PRODUCT_QUERIES = [
    "productphotography", "whitebackground", "studiophotography", "stilllife",
    "isolatedonwhite", "catalog", "stilllifephotography", "productphoto",
    "product,white", "product,grey", "product,gray", "stilllife,white",
    "productphotography,white", "product,isolated", "product,studio",
    "product,catalog", "ecommerce,white", "commercialphotography",
    "packshot", "studio,white", "object,white", "isolated,white",
    "product,white,background", "product,studio,white", "isolated,on,white"
]


def save_image(src_path: Path, dest_name: str) -> bool:
    """Resize and save a single image."""
    try:
        img = Image.open(src_path).convert("RGB")
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
        img.save(OUTPUT_DIR / dest_name, quality=95)
        return True
    except Exception:
        return False


def download_flickr_products(count: int):
    print(f"\n📸  Downloading {count} Product Photos (White/Grey backgrounds)")
    print("    Source: Flickr Creative Commons Feed (no login/HuggingFace token needed)\n")

    existing = len(list(OUTPUT_DIR.glob("product_*.jpg")))
    saved = 0
    urls_seen = set()

    pbar = tqdm(total=count, desc="Product images downloaded")

    for query in FLICKR_PRODUCT_QUERIES:
        if saved >= count:
            break

        url = f"https://www.flickr.com/services/feeds/photos_public.gne?format=json&nojsoncallback=1&tags={urllib.parse.quote(query)}"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as response:
                resp_text = response.read().decode('utf-8', errors='ignore')
                data = json.loads(resp_text)

            items = data.get("items", [])
            for item in items:
                if saved >= count:
                    break

                media_url = item.get("media", {}).get("m", "")
                if not media_url or media_url in urls_seen:
                    continue
                urls_seen.add(media_url)

                # Convert _m (small 240px) to _b (large 1024px) for high quality
                highres_url = media_url.replace("_m.jpg", "_b.jpg")
                fname = f"product_{existing + saved:05d}.jpg"

                if (OUTPUT_DIR / fname).exists():
                    saved += 1
                    pbar.update(1)
                    continue

                success = False
                # Try highres version first
                try:
                    tmp = TMP_DIR / "product_tmp.jpg"
                    req_img = urllib.request.Request(highres_url, headers={'User-Agent': 'Mozilla/5.0'})
                    with urllib.request.urlopen(req_img, timeout=10) as img_resp:
                        with open(tmp, "wb") as f:
                            f.write(img_resp.read())
                    if save_image(tmp, fname):
                        success = True
                except Exception:
                    pass

                # Fallback to standard _m image if highres fails
                if not success:
                    try:
                        tmp = TMP_DIR / "product_tmp.jpg"
                        req_img = urllib.request.Request(media_url, headers={'User-Agent': 'Mozilla/5.0'})
                        with urllib.request.urlopen(req_img, timeout=10) as img_resp:
                            with open(tmp, "wb") as f:
                                f.write(img_resp.read())
                        if save_image(tmp, fname):
                            success = True
                    except Exception:
                        pass

                if success:
                    saved += 1
                    pbar.update(1)
        except Exception:
            continue

    pbar.close()
    print(f"\n✅  Saved {saved} product photography images → {OUTPUT_DIR}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200, help="Number of product images to download")
    args = parser.parse_args()
    download_flickr_products(args.count)
