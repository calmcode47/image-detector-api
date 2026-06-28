"""
data/purge_mislabeled.py
─────────────────────────────────────────────────────────────────────
Removes mislabeled images from data/raw/ before training.

Uses the trained model to find files sitting in the wrong folder and
moves them to data/raw_quarantine/. Run this BEFORE balance_and_prepare.

Usage:
  python data/purge_mislabeled.py
  python data/purge_mislabeled.py --dry-run
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

RAW_AI = PROJECT_ROOT / "data/raw/ai"
RAW_REAL = PROJECT_ROOT / "data/raw/real"
QUARANTINE = PROJECT_ROOT / "data/raw_quarantine"

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_model(weights: Path, device):
    ckpt = torch.load(weights, map_location=device, weights_only=True)
    from model.architecture_v2 import SentryEyeV2
    model = SentryEyeV2()
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt["class_to_idx"]["ai"]


def ai_probability(model, ai_idx, tf, device, path: Path) -> float:
    x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        return F.softmax(model(x), dim=1)[0, ai_idx].item()


def purge(dry_run: bool, weights: str, margin: float):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    weights_path = PROJECT_ROOT / weights
    model, ai_idx = load_model(weights_path, device)
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    suspects = []
    for folder, expected in [(RAW_AI, "ai"), (RAW_REAL, "real")]:
        if not folder.exists():
            continue
        for path in tqdm(sorted(folder.glob("*.jpg")), desc=f"Scan {folder.name}"):
            try:
                prob = ai_probability(model, ai_idx, tf, device, path)
            except Exception:
                continue
            if expected == "ai" and prob < (0.5 - margin):
                suspects.append((path, prob, "looks_real_in_ai_folder"))
            elif expected == "real" and prob > (0.5 + margin):
                suspects.append((path, prob, "looks_ai_in_real_folder"))

    print(f"\n🔍  Found {len(suspects)} mislabeled file(s)")
    if not suspects:
        print("  ✅  Raw dataset is clean.")
        return

    for path, prob, reason in suspects[:15]:
        print(f"  {path.name}: ai_prob={prob:.3f} ({reason})")
    if len(suspects) > 15:
        print(f"  ... and {len(suspects) - 15} more")

    if dry_run:
        print("\n  Dry run — re-run without --dry-run to quarantine these files.")
        return

    QUARANTINE.mkdir(parents=True, exist_ok=True)
    for path, _, reason in suspects:
        dest = QUARANTINE / reason / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(path, dest)

    print(f"\n  ✅  Quarantined {len(suspects)} file(s) → {QUARANTINE}")
    print("  Next:")
    print("    python data/balance_and_prepare.py --per_class 3500")
    print("    python model/train_v4.py --epochs 20 --batch 32")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="weights/detector_v4_best.pth")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--margin", type=float, default=0.15,
                        help="Confidence margin beyond 0.5 to flag mislabels")
    args = parser.parse_args()
    purge(args.dry_run, args.weights, args.margin)
