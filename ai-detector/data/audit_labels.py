"""
data/audit_labels.py
─────────────────────────────────────────────────────────────────────
Finds likely mislabeled images in data/raw/ using the current model.
Moves suspects to data/raw_quarantine/ so they don't poison retraining.

Usage:
  python data/audit_labels.py
  python data/audit_labels.py --weights weights/detector_v4_best.pth
  python data/audit_labels.py --dry-run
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


def load_model(weights_path: Path, device):
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    version = ckpt.get("model_version", "v4")
    if version in ("v2", "v3", "v4"):
        from model.architecture_v2 import SentryEyeV2
        model = SentryEyeV2()
    else:
        from model.architecture import AIDetector
        model = AIDetector()
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt["class_to_idx"]["ai"]


def audit(dry_run: bool, weights: str, ai_high: float, real_low: float):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    weights_path = PROJECT_ROOT / weights
    if not weights_path.exists():
        print(f"❌  Weights not found: {weights_path}")
        sys.exit(1)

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
        for img_path in tqdm(sorted(folder.glob("*.jpg")), desc=f"Scan {folder.name}"):
            try:
                x = tf(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
                with torch.no_grad():
                    prob = F.softmax(model(x), dim=1)[0, ai_idx].item()
            except Exception:
                continue

            if expected == "ai" and prob < real_low:
                suspects.append((img_path, prob, "in_ai_folder_but_looks_real"))
            elif expected == "real" and prob > ai_high:
                suspects.append((img_path, prob, "in_real_folder_but_looks_ai"))

    print(f"\n🔍  Label audit complete — {len(suspects)} suspect(s)")
    if not suspects:
        print("  ✅  No mislabeled files detected.")
        return

    if not dry_run:
        QUARANTINE.mkdir(parents=True, exist_ok=True)

    for path, prob, reason in suspects[:20]:
        print(f"  {path.name}: ai_prob={prob:.3f} ({reason})")
    if len(suspects) > 20:
        print(f"  ... and {len(suspects) - 20} more")

    if dry_run:
        print("\n  Dry run — no files moved. Re-run without --dry-run to quarantine.")
        return

    moved = 0
    for path, _, reason in suspects:
        dest = QUARANTINE / reason / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(path, dest)
        moved += 1

    print(f"\n  ✅  Moved {moved} file(s) → {QUARANTINE}")
    print("  Next → python data/balance_and_prepare.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="weights/detector_v4_best.pth")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ai-high", type=float, default=0.80,
                        help="Real-folder images above this AI prob are suspects")
    parser.add_argument("--real-low", type=float, default=0.20,
                        help="AI-folder images below this AI prob are suspects")
    args = parser.parse_args()
    audit(args.dry_run, args.weights, args.ai_high, args.real_low)
