"""
data/balance_and_prepare.py
─────────────────────────────────────────────────────────────────────
Rebuilds the train/val/test splits with strict 50/50 balance.

Why balance matters:
  A model trained on 85% real images learns that "real" is almost
  always the right answer. Forcing 50/50 removes that shortcut
  and forces genuine feature learning.

Usage:
  python data/balance_and_prepare.py
  python data/balance_and_prepare.py --per_class 2000
"""

import argparse
import random
import shutil
from pathlib import Path
from tqdm import tqdm

RAW_REAL  = Path("data/raw/real")
RAW_AI    = Path("data/raw/ai")
PROCESSED = Path("data/processed")
SEED = 42

SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def rebuild(per_class: int):
    random.seed(SEED)

    real_imgs = sorted(RAW_REAL.glob("*.jpg"))
    ai_imgs   = sorted(RAW_AI.glob("*.jpg"))

    print(f"\n📂  Available images:")
    print(f"    Real : {len(real_imgs)}")
    print(f"    AI   : {len(ai_imgs)}")

    # Cap both classes at per_class to enforce balance
    n = min(per_class, len(real_imgs), len(ai_imgs))
    print(f"\n  Using {n} images per class ({n * 2} total)")
    print(f"  Splits: {int(SPLITS['train']*100)}% train / "
          f"{int(SPLITS['val']*100)}% val / "
          f"{int(SPLITS['test']*100)}% test\n")

    random.shuffle(real_imgs)
    random.shuffle(ai_imgs)
    real_imgs = real_imgs[:n]
    ai_imgs   = ai_imgs[:n]

    # Wipe old processed data
    if PROCESSED.exists():
        shutil.rmtree(PROCESSED)

    for cls_name, imgs in [("real", real_imgs), ("ai", ai_imgs)]:
        n_tr  = int(n * SPLITS["train"])
        n_val = int(n * SPLITS["val"])

        sets = {
            "train": imgs[:n_tr],
            "val":   imgs[n_tr : n_tr + n_val],
            "test":  imgs[n_tr + n_val:],
        }

        for split, split_imgs in sets.items():
            dest = PROCESSED / split / cls_name
            dest.mkdir(parents=True, exist_ok=True)
            for img in tqdm(split_imgs,
                            desc=f"  {cls_name:>4} → {split:>5}",
                            leave=False):
                shutil.copy(img, dest / img.name)

    print(f"\n📊  Balanced dataset ready:")
    for split in ("train", "val", "test"):
        r = len(list((PROCESSED / split / "real").glob("*.jpg")))
        a = len(list((PROCESSED / split / "ai").glob("*.jpg")))
        print(f"    {split:>5} → real: {r:>5}  ai: {a:>5}  "
              f"ratio: {a/(r+a)*100:.0f}% AI")

    print(f"\n  ✅  Balanced dataset → {PROCESSED}")
    print(f"  Next → python model/train_v2.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--per_class", type=int, default=2000,
        help="Images per class (default: 2000, must have this many in raw/)"
    )
    args = parser.parse_args()
    rebuild(args.per_class)
