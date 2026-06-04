"""
tools/predict_tta.py
─────────────────────────────────────────────────────────────────────
Test-Time Augmentation inference.

Instead of one forward pass, runs 6 augmented versions of the input
image and averages the softmax probabilities. This reduces single-pass
noise and significantly cuts false positives on borderline images.

Usage:
  python tools/predict_tta.py --image path/to/image.jpg
  python tools/predict_tta.py --folder path/to/folder/
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageEnhance
from torchvision import transforms

# Resolve project root dynamically to support running from workspace root or project root
current_dir = Path(__file__).resolve().parent.parent
if (current_dir / "ai-detector").exists():
    project_root = current_dir / "ai-detector"
else:
    project_root = current_dir

sys.path.insert(0, str(project_root))

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# 6 augmentation variants for TTA
# Designed to test robustness without distorting the image
TTA_TRANSFORMS = [
    # 1. Standard centre crop (baseline)
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),
    # 2. Horizontal flip
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),
    # 3. Slightly larger then centre crop (scale jitter)
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),
    # 4. Top-left crop
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.Lambda(lambda img: img.crop((0, 0, 224, 224))),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),
    # 5. Bottom-right crop
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.Lambda(lambda img: img.crop((32, 32, 256, 256))),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),
    # 6. Slight brightness boost (catches exposure-sensitive predictions)
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(
            lambda img: ImageEnhance.Brightness(img).enhance(1.15)
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),
]


def load_model_and_config():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")

    # Load calibration relative to project root
    cal_path = project_root / "weights/calibration.json"
    threshold = 0.55
    weights   = project_root / "weights/detector_v3_best.pth"
    temperature = 1.0
    if cal_path.exists():
        with open(cal_path) as f:
            cfg = json.load(f)
        threshold = cfg.get("threshold", 0.55)
        temperature = cfg.get("temperature", 1.0)
        cfg_w = cfg.get("weights", "")
        if cfg_w:
            weights = project_root / cfg_w
            # Check if this resolved path exists, otherwise fallback to name-only path under weights
            if not weights.exists():
                weights = project_root / "weights" / Path(cfg_w).name

    ckpt    = torch.load(weights, map_location=device, weights_only=True)
    version = ckpt.get("model_version", "v3")

    if version == "v3":
        from model.architecture_v3 import SentryEyeV3 as Model
    elif version == "v2":
        from model.architecture_v2 import SentryEyeV2 as Model
    else:
        from model.architecture import AIDetector as Model

    model = Model()
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}
    return model, device, threshold, idx_to_class, temperature


def predict_with_tta(image_path: str, model, device,
                     threshold: float, temperature: float = 1.0) -> dict:
    pil_img = Image.open(image_path).convert("RGB")
    ai_probs = []

    with torch.no_grad():
        for tf in TTA_TRANSFORMS:
            x = tf(pil_img).unsqueeze(0).to(device)
            probs = F.softmax(model(x) / temperature, dim=1)[0]
            ai_probs.append(probs[0].item())   # index 0 = 'ai'

    # Average across all augmentations
    ai_prob_avg   = sum(ai_probs) / len(ai_probs)
    ai_prob_std   = (
        sum((p - ai_prob_avg) ** 2 for p in ai_probs) / len(ai_probs)
    ) ** 0.5

    verdict = "AI GENERATED" if ai_prob_avg >= threshold else "REAL PHOTO"

    return {
        "file":            Path(image_path).name,
        "verdict":         verdict,
        "confidence":      round(max(ai_prob_avg, 1 - ai_prob_avg) * 100, 2),
        "ai_probability":  round(ai_prob_avg * 100, 2),
        "real_probability":round((1 - ai_prob_avg) * 100, 2),
        "prediction_std":  round(ai_prob_std * 100, 2),
        "tta_votes":       sum(1 for p in ai_probs if p >= threshold),
        "tta_total":       len(ai_probs),
        "threshold_used":  threshold,
        "temperature_used": temperature,
        "individual_probs": [round(p * 100, 1) for p in ai_probs],
    }


def print_result(r: dict):
    icon = "🤖" if "AI" in r["verdict"] else "📷"
    sep  = "=" * 56
    print(f"\n{sep}")
    print(f"  {icon}  File      : {r['file']}")
    print(f"      Verdict   : {r['verdict']}")
    print(f"      Confidence: {r['confidence']}%")
    print(f"      TTA Votes : {r['tta_votes']}/{r['tta_total']} say AI")
    print(f"      Std Dev   : {r['prediction_std']}%  "
          f"({'stable' if r['prediction_std'] < 5 else 'uncertain'})")
    print(f"  {'-'*54}")
    ai   = r['ai_probability']
    real = r['real_probability']
    print(f"  AI Gen    {ai:>6.1f}%  {'█' * int(ai/5)}")
    print(f"  Real      {real:>6.1f}%  {'█' * int(real/5)}")
    print(f"  Per-aug:  {r['individual_probs']}")
    print(f"{sep}\n")


def run(args):
    model, device, threshold, _, temperature = load_model_and_config()

    if args.image:
        r = predict_with_tta(args.image, model, device, threshold, temperature)
        print_result(r)

    elif args.folder:
        folder = Path(args.folder)
        imgs   = (list(folder.glob("*.jpg")) +
                  list(folder.glob("*.png")) +
                  list(folder.glob("*.webp")))
        results = []

        for img_path in sorted(imgs):
            r = predict_with_tta(str(img_path), model, device, threshold, temperature)
            results.append(r)
            icon = "🤖" if "AI" in r["verdict"] else "📷"
            uncertain = " ⚠️" if r["prediction_std"] > 8 else ""
            print(f"  {icon} {r['file']:<38} "
                  f"{r['verdict']:<14} "
                  f"{r['confidence']:>6.1f}%{uncertain}")

        ai_n   = sum(1 for r in results if "AI" in r["verdict"])
        real_n = len(results) - ai_n
        uncertain_n = sum(1 for r in results if r["prediction_std"] > 8)
        print(f"\n  {ai_n} AI  |  {real_n} Real  |  "
              f"{uncertain_n} Uncertain (std>8%) out of {len(results)}")

        out = project_root / "results" / f"tta_{folder.name}.json"
        out.parent.mkdir(exist_ok=True)
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",  help="Single image path")
    parser.add_argument("--folder", help="Folder of images")
    args = parser.parse_args()
    if not args.image and not args.folder:
        parser.print_help()
    else:
        run(args)
