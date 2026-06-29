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
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

WEIGHTS_V3  = "weights/detector_v3_best.pth"
WEIGHTS_V4  = "weights/detector_v4_best.pth"
CALIBRATION = "weights/calibration.json"


def load_config():
    """Load the same calibrated runtime settings used by the API."""
    cal_path = Path(CALIBRATION)
    if cal_path.exists():
        with open(cal_path) as f:
            cfg = json.load(f)
        return {
            "threshold": cfg.get("threshold", 0.38),
            "temperature": cfg.get("temperature", 1.0),
            "use_tta": cfg.get("use_tta", True),
            "weights": cfg.get("weights", WEIGHTS_V4),
            "ensemble_weights": cfg.get("ensemble_weights"),
        }
    return {
        "threshold": 0.5,
        "temperature": 1.0,
        "use_tta": True,
        "weights": WEIGHTS_V4 if Path(WEIGHTS_V4).exists() else WEIGHTS_V3,
    }


def load_model(weights_path: str, device):
    from model.load_utils import load_checkpoint
    model, version, class_to_idx, idx_to_class = load_checkpoint(weights_path, device)
    return model, idx_to_class, class_to_idx["ai"]


def predict(image_path: str, model, device, ai_class_idx: int, threshold: float,
            temperature: float = 1.0, use_tta: bool = True,
            ensemble_weights: dict | None = None) -> dict:
    from model.inference_utils import (
        DEFAULT_ENSEMBLE_WEIGHTS,
        classify_ensemble,
        ensemble_ai_probability,
        predict_probs,
    )

    weights = ensemble_weights or DEFAULT_ENSEMBLE_WEIGHTS
    img = Image.open(image_path).convert("RGB")
    ai_p, real_p, _ = predict_probs(
        model, img, device, ai_class_idx,
        use_tta=use_tta, temperature=temperature,
    )
    ensemble_p, fft_score, hard_score = ensemble_ai_probability(
        ai_p, img,
        model_weight=weights.get("model", DEFAULT_ENSEMBLE_WEIGHTS["model"]),
        fft_weight=weights.get("fft", DEFAULT_ENSEMBLE_WEIGHTS["fft"]),
        hard_weight=weights.get("hard", DEFAULT_ENSEMBLE_WEIGHTS["hard"]),
    )
    is_ai = classify_ensemble(
        ensemble_p, threshold,
        model_ai_prob=ai_p,
        fft_score=fft_score,
        hard_score=hard_score,
    )

    return {
        "file":             Path(image_path).name,
        "verdict":          "AI GENERATED" if is_ai else "REAL PHOTO",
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
    config = load_config()
    threshold = float(config["threshold"])
    temperature = max(float(config["temperature"]), 1e-6)
    use_tta = bool(config["use_tta"])
    weights = config["weights"]
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, _, ai_idx = load_model(weights, device)

    if args.image:
        r = predict(
            args.image, model, device, ai_idx, threshold, temperature, use_tta,
            ensemble_weights=config.get("ensemble_weights"),
        )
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
            r = predict(
                str(img_path), model, device, ai_idx, threshold, temperature, use_tta,
                ensemble_weights=config.get("ensemble_weights"),
            )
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
