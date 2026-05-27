"""
data/prepare.py
─────────────────────────────────────────────────────────────────────
Organises raw images into train/val/test splits.

Output structure:
  data/processed/
    train/
      real/   (70% of real images)
      ai/     (70% of ai images)
    val/
      real/   (15%)
      ai/     (15%)
    test/
      real/   (15%)
      ai/     (15%)

Usage:
  python data/prepare.py
"""

import random
import shutil
from pathlib import Path
from tqdm import tqdm

RAW_REAL  = Path("data/raw/real")
RAW_AI    = Path("data/raw/ai")
PROCESSED = Path("data/processed")

SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED   = 42


def split_and_copy(source_dir: Path, class_name: str):
    files = sorted(source_dir.glob("*.jpg"))
    if not files:
        print(f"  ⚠️  No images found in {source_dir}")
        return

    random.shuffle(files)
    n     = len(files)
    n_tr  = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])

    sets = {
        "train": files[:n_tr],
        "val":   files[n_tr : n_tr + n_val],
        "test":  files[n_tr + n_val:],
    }

    for split_name, split_files in sets.items():
        dest = PROCESSED / split_name / class_name
        dest.mkdir(parents=True, exist_ok=True)
        for f in tqdm(split_files,
                      desc=f"  {class_name:>4} → {split_name:>5}",
                      leave=False):
            shutil.copy(f, dest / f.name)

    print(f"  {class_name:<6}  "
          f"train={len(sets['train'])}  "
          f"val={len(sets['val'])}  "
          f"test={len(sets['test'])}")


def main():
    random.seed(SEED)

    print("\n📂  Preparing dataset splits...")
    print(f"    Ratio: {int(SPLITS['train']*100)}% train / "
          f"{int(SPLITS['val']*100)}% val / "
          f"{int(SPLITS['test']*100)}% test\n")

    split_and_copy(RAW_REAL, "real")
    split_and_copy(RAW_AI,   "ai")

    print("\n📊  Final dataset:")
    for split in ("train", "val", "test"):
        for cls in ("real", "ai"):
            d = PROCESSED / split / cls
            n = len(list(d.glob("*.jpg"))) if d.exists() else 0
            print(f"    {split}/{cls:<6}: {n} images")

    print(f"\n  ✅  Dataset ready → {PROCESSED}")
    print("  Next → run: python model/train.py")


if __name__ == "__main__":
    main()
