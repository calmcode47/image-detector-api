"""
tools/calibrate.py
─────────────────────────────────────────────────────────────────────
Finds the optimal decision threshold on the validation set.

Uses the same TTA + logit-averaging pipeline as production inference so
the saved threshold actually matches runtime behaviour.

Optimizes balanced accuracy — min(AI recall, Real recall).

Usage:
  python tools/calibrate.py
  python tools/calibrate.py --weights weights/detector_v4_best.pth
"""

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from model.inference_utils import predict_probs
from model.load_utils import load_checkpoint

DATA = Path("data/processed")


def calibrate(weights_path: str, use_tta: bool = True):
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, version, class_to_idx, _ = load_checkpoint(weights_path, device)
    ai_idx = class_to_idx["ai"]
    real_idx = class_to_idx["real"]

    val_dir = DATA / "val"
    samples: list[tuple[Path, int]] = []
    for cls_name, cls_idx in class_to_idx.items():
        folder = val_dir / cls_name
        if not folder.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for path in folder.glob(ext):
                samples.append((path, cls_idx))

    temperature = 1.0
    cal_path = Path("weights/calibration.json")
    if cal_path.exists():
        with open(cal_path) as f:
            temperature = json.load(f).get("temperature", 1.0)

    all_probs: list[float] = []
    all_labels: list[int] = []
    model.eval()
    for path, label in tqdm(samples, desc="TTA inference (calibration)"):
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            continue
        ai_p, _, _ = predict_probs(
            model, img, device, ai_idx,
            use_tta=use_tta, temperature=temperature,
        )
        all_probs.append(ai_p)
        all_labels.append(label)

    n_ai = sum(1 for l in all_labels if l == ai_idx)
    n_real = len(all_labels) - n_ai

    print(f"\n🎯  Threshold Calibration on Validation Set")
    print(f"    Pipeline : {'TTA + logit avg' if use_tta else 'single pass'}")
    print(f"    Samples  : {len(all_labels)} (AI={n_ai}, Real={n_real})")
    print(f"    Temperature: {temperature}\n")

    print(f"  {'Thresh':>7} | {'AI Rec':>7} | {'Real Rec':>8} | {'Balanced':>8} | {'Acc':>6}")
    print(f"  {'-'*52}")

    best_balanced = 0.0
    best_threshold = 0.5
    best_f1 = 0.0
    results = []

    for t in [i / 100 for i in range(5, 96, 5)]:
        tp = fp = fn = tn = 0
        for p, l in zip(all_probs, all_labels):
            pred_ai = p >= t
            if l == ai_idx and pred_ai:
                tp += 1
            elif l == real_idx and pred_ai:
                fp += 1
            elif l == ai_idx and not pred_ai:
                fn += 1
            else:
                tn += 1

        ai_recall   = tp / (tp + fn + 1e-8)
        real_recall = tn / (tn + fp + 1e-8)
        balanced    = min(ai_recall, real_recall)
        acc         = (tp + tn) / len(all_labels)
        prec        = tp / (tp + fp + 1e-8)
        f1          = 2 * prec * ai_recall / (prec + ai_recall + 1e-8)

        results.append({
            "threshold": t,
            "ai_recall": ai_recall,
            "real_recall": real_recall,
            "balanced": balanced,
            "precision": prec,
            "f1": f1,
            "accuracy": acc,
        })

        marker = ""
        if balanced > best_balanced:
            best_balanced = balanced
            best_threshold = t
            best_f1 = f1
            marker = " ← best balanced"

        print(f"  {t:>7.2f} | {ai_recall*100:>6.1f}% | {real_recall*100:>7.1f}% | "
              f"{balanced*100:>7.1f}% | {acc*100:>5.1f}%{marker}")

    print(f"\n  ✅  Optimal threshold (balanced): {best_threshold:.2f}")
    print(f"      Balanced accuracy           : {best_balanced * 100:.1f}%")
    print(f"      At this threshold — AI recall: "
          f"{next(r['ai_recall'] for r in results if r['threshold'] == best_threshold) * 100:.1f}%, "
          f"Real recall: "
          f"{next(r['real_recall'] for r in results if r['threshold'] == best_threshold) * 100:.1f}%")

    config = {
        "threshold": best_threshold,
        "decision_mode": "threshold",
        "temperature": temperature,
        "use_tta": use_tta,
        "best_f1": round(best_f1 * 100, 2),
        "balanced_accuracy": round(best_balanced * 100, 2),
        "weights": weights_path,
        "model_version": version,
        "calibration_results": results,
    }
    Path("weights").mkdir(exist_ok=True)
    with open(cal_path, "w") as f:
        json.dump(config, f, indent=2)

    api_cal = Path(__file__).parent.parent.parent / "sentryeye-api/weights/calibration.json"
    if api_cal.parent.exists():
        with open(api_cal, "w") as f:
            json.dump(config, f, indent=2)
        print(f"  Synced → {api_cal}")

    print(f"\n  Saved → {cal_path}")
    print(f"\nNext → bash scripts/deploy_model.sh")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="weights/detector_v4_best.pth")
    parser.add_argument("--no-tta", action="store_true",
                        help="Calibrate without TTA (not recommended)")
    args = parser.parse_args()
    calibrate(args.weights, use_tta=not args.no_tta)
