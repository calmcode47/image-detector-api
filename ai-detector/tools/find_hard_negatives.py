"""
tools/find_hard_negatives.py
─────────────────────────────────────────────────────────────────────
Finds real images that the model incorrectly classifies as AI
(false positives) and saves them for inspection.

After running: look at results/hard_negatives/ to understand
what types of real images are confusing the model.
Then add more images of that style to data/raw/real/.

Usage:
  python tools/find_hard_negatives.py
"""

import json
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Resolve project root dynamically to support running from workspace root or project root
current_dir = Path(__file__).resolve().parent.parent
if (current_dir / "ai-detector").exists():
    project_root = current_dir / "ai-detector"
else:
    project_root = current_dir

sys.path.insert(0, str(project_root))

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
DATA = project_root / "data/processed"
OUT  = project_root / "results/hard_negatives"
OUT.mkdir(parents=True, exist_ok=True)


def load_model():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    cal_path = project_root / "weights/calibration.json"
    threshold, weights_name = 0.55, "weights/detector_v3_best.pth"
    if cal_path.exists():
        with open(cal_path) as f:
            cfg = json.load(f)
        threshold = cfg.get("threshold", 0.55)
        weights_name = cfg.get("weights", weights_name)

    weights = project_root / weights_name
    if not weights.exists():
        weights = project_root / "weights" / Path(weights_name).name

    ckpt = torch.load(weights, map_location=device, weights_only=True)
    from model.architecture_v3 import SentryEyeV3
    model = SentryEyeV3()
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, device, threshold


def run():
    model, device, threshold = load_model()
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    # Check all real images in the full raw dataset
    real_dir = project_root / "data/raw/real"
    all_real  = sorted(real_dir.glob("*.jpg"))

    print(f"\n🔍  Hard Negative Mining")
    print(f"    Checking {len(all_real)} real images...")
    print(f"    Threshold: {threshold}\n")

    hard_negatives = []

    for img_path in tqdm(all_real, desc="Scanning real images"):
        try:
            x = tf(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = F.softmax(model(x), dim=1)[0]
            ai_p = probs[0].item()
            if ai_p >= threshold:   # real image predicted as AI
                hard_negatives.append({
                    "file":      str(img_path),
                    "ai_prob":   round(ai_p * 100, 2),
                    "confidence":round(ai_p * 100, 2),
                })
                # Copy to inspection folder
                shutil.copy(img_path, OUT / img_path.name)
        except Exception:
            continue

    # Sort by confidence (most wrong first)
    hard_negatives.sort(key=lambda x: x["ai_prob"], reverse=True)

    print(f"\n  Found {len(hard_negatives)} false positives "
          f"out of {len(all_real)} real images")
    print(f"  False positive rate: "
          f"{len(hard_negatives)/len(all_real)*100:.1f}%")

    if hard_negatives:
        print(f"\n  Top 10 most confused real images:")
        print(f"  {'File':<35} {'AI Prob':>8}")
        print(f"  {'-'*46}")
        for r in hard_negatives[:10]:
            print(f"  {Path(r['file']).name:<35} {r['ai_prob']:>7.1f}%")
        print(f"\n  Images saved for inspection → {OUT}")
        print(f"  Look at these images to understand what confuses the model.")
        print(f"  Common patterns: studio portraits, clean backgrounds,")
        print(f"  perfect lighting, product photography.")

    report_out = project_root / "results/hard_negatives_report.json"
    with open(report_out, "w") as f:
        json.dump(hard_negatives, f, indent=2)
    print(f"\n  Full list saved → {report_out}")


if __name__ == "__main__":
    run()
