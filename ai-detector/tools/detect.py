"""
tools/detect.py (V2 — uses calibrated threshold + dual-branch model)
─────────────────────────────────────────────────────────────────────
Usage:
  python tools/detect.py --image path/to/image.jpg
  python tools/detect.py --image path/to/image.jpg --heatmap
  python tools/detect.py --folder path/to/folder/
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent.parent))

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

WEIGHTS_V3  = "weights/detector_v3_best.pth"
CALIBRATION = "weights/calibration.json"


def load_config():
    """Load calibrated threshold. Fall back to 0.35 if not calibrated."""
    cal_path = Path(CALIBRATION)
    if cal_path.exists():
        with open(cal_path) as f:
            cfg = json.load(f)
        return cfg.get("threshold", 0.35), cfg.get("weights", WEIGHTS_V3)
    return 0.35, WEIGHTS_V3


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
    return model.to(device).eval(), {v: k for k, v in ckpt["class_to_idx"].items()}


def predict(image_path: str, model, device, threshold: float) -> dict:
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    img   = Image.open(image_path).convert("RGB")
    x     = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]

    ai_p   = probs[0].item()    # 'ai' is index 0 alphabetically
    real_p = probs[1].item()

    return {
        "file":             Path(image_path).name,
        "verdict":          "AI GENERATED" if ai_p >= threshold else "REAL PHOTO",
        "confidence":       round(max(ai_p, real_p) * 100, 2),
        "ai_probability":   round(ai_p * 100, 2),
        "real_probability": round(real_p * 100, 2),
        "threshold_used":   threshold,
    }


def print_result(r: dict):
    bar_ai   = "█" * int(r["ai_probability"] / 5)
    bar_real = "█" * int(r["real_probability"] / 5)
    color    = "🤖" if "AI" in r["verdict"] else "📷"
    sep = "=" * 54
    print(f"\n{sep}")
    print(f"  {color} File       : {r['file']}")
    print(f"     Verdict    : {r['verdict']}")
    print(f"     Confidence : {r['confidence']}%")
    print(f"     Threshold  : {r['threshold_used']:.2f} (calibrated)")
    print(f"  {'-'*52}")
    print(f"  AI Gen   {r['ai_probability']:>6.1f}%  {bar_ai}")
    print(f"  Real     {r['real_probability']:>6.1f}%  {bar_real}")
    print(f"{sep}\n")


def run(args):
    threshold, weights = load_config()
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, _ = load_model(weights, device)

    if args.image:
        r = predict(args.image, model, device, threshold)
        print_result(r)
        if args.heatmap:
            from tools.gradcam import run as gradcam_run
            gradcam_run(args.image, weights, None)

    elif args.folder:
        folder = Path(args.folder)
        imgs   = (list(folder.glob("*.jpg")) +
                  list(folder.glob("*.png")) +
                  list(folder.glob("*.webp")))
        results = []
        for img_path in sorted(imgs):
            r = predict(str(img_path), model, device, threshold)
            results.append(r)
            icon = "🤖" if "AI" in r["verdict"] else "📷"
            print(f"  {icon} {r['file']:<40} "
                  f"{r['verdict']:<14} {r['confidence']:>6.1f}%")

        ai_n   = sum(1 for r in results if "AI" in r["verdict"])
        real_n = len(results) - ai_n
        print(f"\n  {ai_n} AI Generated  |  {real_n} Real Photos  "
              f"|  {len(results)} total")
        out = Path("results") / f"batch_{folder.name}.json"
        out.parent.mkdir(exist_ok=True)
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",   help="Single image path")
    parser.add_argument("--folder",  help="Folder of images")
    parser.add_argument("--heatmap", action="store_true")
    args = parser.parse_args()
    if not args.image and not args.folder:
        parser.print_help()
    else:
        run(args)
