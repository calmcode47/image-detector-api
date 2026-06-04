"""
tools/evaluate_cross_generator.py
─────────────────────────────────────────────────────────────────────
Tests the model separately on each AI generator in the test set.
This reveals whether the model is truly generalising or still biased.

Usage:
  python tools/evaluate_cross_generator.py
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Establish absolute project root directory
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
TEST = PROJECT_ROOT / "data/processed/test"


def load_model(weights_path: str, device):
    ckpt    = torch.load(weights_path, map_location=device, weights_only=True)
    version = ckpt.get("model_version", "v1")
    if version == "v3":
        from model.architecture_v3 import SentryEyeV3
        model = SentryEyeV3()
    elif version == "v2":
        from model.architecture_v2 import SentryEyeV2
        model = SentryEyeV2()
    else:
        from model.architecture import AIDetector
        model = AIDetector()
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt.get("class_to_idx", {})


def evaluate_generator(model, device, images, threshold, label):
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    correct = 0
    ai_probs = []
    for img_path in images:
        try:
            x = tf(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = F.softmax(model(x), dim=1)[0]
            ai_p = probs[0].item()
            ai_probs.append(ai_p)
            pred = "ai" if ai_p >= threshold else "real"
            if pred == label:
                correct += 1
        except Exception:
            continue
    n = len(ai_probs)
    return {
        "count":       n,
        "accuracy":    round(correct / n * 100, 1) if n > 0 else 0,
        "avg_ai_prob": round(sum(ai_probs) / n * 100, 1) if n > 0 else 0,
    }


def run(weights: str = "weights/detector_v3_best.pth"):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load calibration
    cal_path = PROJECT_ROOT / "weights/calibration.json"
    threshold = 0.45
    if cal_path.exists():
        with open(cal_path) as f:
            threshold = json.load(f).get("threshold", 0.45)

    # Adjust relative weights path if passed as default but resolved relative to root
    weights_path = Path(weights)
    if not weights_path.is_absolute():
        weights_path = PROJECT_ROOT / weights

    model, class_to_idx = load_model(weights_path, device)
    print(f"\n📊  Cross-Generator Evaluation")
    print(f"    Weights   : {weights_path}")
    print(f"    Threshold : {threshold}")
    print(f"    Device    : {device}\n")

    ai_test_dir  = TEST / "ai"
    real_test_dir = TEST / "real"

    if not ai_test_dir.exists() or not real_test_dir.exists():
        print(f"❌  Error: Test data directory not found at {TEST}.")
        print("    Please run data/balance_and_prepare.py first!")
        sys.exit(1)

    # Group AI test images by generator (based on filename prefix)
    generator_groups = {}
    for img in sorted(ai_test_dir.glob("*.jpg")):
        # Extract prefix: sdxl_00001.jpg → sdxl
        prefix = img.stem.split("_")[0]
        generator_groups.setdefault(prefix, []).append(img)

    # Add "all_ai" group
    generator_groups["ALL_AI"] = list(ai_test_dir.glob("*.jpg"))
    real_images               = list(real_test_dir.glob("*.jpg"))

    print(f"  {'Generator':<16} {'Count':>6} {'Accuracy':>9} {'Avg AI Prob':>11}")
    print(f"  {'-'*48}")

    results = {}
    for gen_name, imgs in sorted(generator_groups.items()):
        if not imgs:
            continue
        r = evaluate_generator(model, device, imgs, threshold, "ai")
        results[gen_name] = r
        flag = "✅" if r["accuracy"] >= 80 else "⚠️ " if r["accuracy"] >= 60 else "❌"
        print(f"  {flag} {gen_name:<14} {r['count']:>6} "
              f"{r['accuracy']:>8.1f}% {r['avg_ai_prob']:>10.1f}%")

    # Real images
    r_real = evaluate_generator(model, device, real_images, threshold, "real")
    flag   = "✅" if r_real["accuracy"] >= 90 else "⚠️ "
    print(f"  {flag} {'REAL':<14} {r_real['count']:>6} "
          f"{r_real['accuracy']:>8.1f}% {'(real accuracy)':>11}")

    print(f"\n  Interpretation:")
    print(f"  ≥ 85% accuracy per generator → generalises well ✅")
    print(f"  60–85% → partial generalisation, add more of that generator's data")
    print(f"  < 60%  → model has not seen this generator type in training")

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "cross_generator_eval.json"
    with open(out_path, "w") as f:
        json.dump({"generators": results, "real": r_real}, f, indent=2)
    print(f"\n  Report saved → {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="weights/detector_v3_best.pth")
    args = parser.parse_args()
    run(args.weights)
