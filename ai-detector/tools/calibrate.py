"""
tools/calibrate.py
─────────────────────────────────────────────────────────────────────
Finds the optimal decision threshold on the validation set.

Uses the same TTA + ensemble pipeline as production inference so the
saved threshold matches runtime behaviour.

Default mode optimizes weighted accuracy (60% AI recall + 40% real recall)
to catch more AI-generated images while preserving real-photo precision.

Usage:
  python tools/calibrate.py
  python tools/calibrate.py --weights weights/detector_v4_best.pth
  python tools/calibrate.py --mode balanced
"""

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from model.inference_utils import (
    DEFAULT_ENSEMBLE_WEIGHTS,
    classify_ensemble,
    ensemble_ai_probability,
    predict_probs,
)
from model.load_utils import load_checkpoint

DATA = Path("data/processed")


def _predict_ai(
    model,
    img: Image.Image,
    device,
    ai_idx: int,
    *,
    use_tta: bool,
    temperature: float,
    ensemble_weights: dict,
) -> tuple[float, float, float, float]:
    model_ai_prob, _, _ = predict_probs(
        model, img, device, ai_idx,
        use_tta=use_tta, temperature=temperature,
    )
    ensemble_prob, fft_score, hard_score = ensemble_ai_probability(
        model_ai_prob,
        img,
        model_weight=ensemble_weights["model"],
        fft_weight=ensemble_weights["fft"],
        hard_weight=ensemble_weights["hard"],
    )
    return model_ai_prob, ensemble_prob, fft_score, hard_score


def _metrics_at_threshold(
    samples: list[tuple[float, float, float, float, int]],
    threshold: float,
    ai_idx: int,
    real_idx: int,
) -> dict:
    tp = fp = fn = tn = 0
    for model_ai, ensemble_ai, fft_score, hard_score, label in samples:
        pred_ai = classify_ensemble(
            ensemble_ai,
            threshold,
            model_ai_prob=model_ai,
            fft_score=fft_score,
            hard_score=hard_score,
        )
        if label == ai_idx and pred_ai:
            tp += 1
        elif label == real_idx and pred_ai:
            fp += 1
        elif label == ai_idx and not pred_ai:
            fn += 1
        else:
            tn += 1

    ai_recall = tp / (tp + fn + 1e-8)
    real_recall = tn / (tn + fp + 1e-8)
    balanced = min(ai_recall, real_recall)
    acc = (tp + tn) / len(samples)
    prec = tp / (tp + fp + 1e-8)
    f1 = 2 * prec * ai_recall / (prec + ai_recall + 1e-8)
    weighted = 0.60 * ai_recall + 0.40 * real_recall

    return {
        "threshold": threshold,
        "ai_recall": ai_recall,
        "real_recall": real_recall,
        "balanced": balanced,
        "weighted": weighted,
        "precision": prec,
        "f1": f1,
        "accuracy": acc,
    }


def calibrate(weights_path: str, use_tta: bool = True, mode: str = "ai_priority"):
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, version, class_to_idx, _ = load_checkpoint(weights_path, device)
    ai_idx = class_to_idx["ai"]
    real_idx = class_to_idx["real"]

    val_dir = DATA / "val"
    files: list[tuple[Path, int]] = []
    for cls_name, cls_idx in class_to_idx.items():
        folder = val_dir / cls_name
        if not folder.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for path in folder.glob(ext):
                files.append((path, cls_idx))

    temperature = 1.0
    ensemble_weights = dict(DEFAULT_ENSEMBLE_WEIGHTS)
    cal_path = Path("weights/calibration.json")
    if cal_path.exists():
        with open(cal_path) as f:
            existing = json.load(f)
            temperature = existing.get("temperature", 1.0)
            ensemble_weights.update(existing.get("ensemble_weights", {}))

    samples: list[tuple[float, float, float, float, int]] = []
    model.eval()
    for path, label in tqdm(files, desc="Ensemble inference (calibration)"):
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            continue
        model_ai, ensemble_ai, fft_score, hard_score = _predict_ai(
            model, img, device, ai_idx,
            use_tta=use_tta,
            temperature=temperature,
            ensemble_weights=ensemble_weights,
        )
        samples.append((model_ai, ensemble_ai, fft_score, hard_score, label))

    n_ai = sum(1 for *_, label in samples if label == ai_idx)
    n_real = len(samples) - n_ai

    print(f"\n🎯  Ensemble Threshold Calibration")
    print(f"    Pipeline : {'TTA + ensemble' if use_tta else 'single pass + ensemble'}")
    print(f"    Mode     : {mode}")
    print(f"    Samples  : {len(samples)} (AI={n_ai}, Real={n_real})")
    print(f"    Temperature: {temperature}")
    print(f"    Weights  : model={ensemble_weights['model']}, "
          f"fft={ensemble_weights['fft']}, hard={ensemble_weights['hard']}\n")

    print(f"  {'Thresh':>7} | {'AI Rec':>7} | {'Real Rec':>8} | {'Weighted':>8} | {'F1':>6}")
    print(f"  {'-'*52}")

    results = []
    best_score = -1.0
    best_threshold = 0.38
    best_f1 = 0.0
    best_balanced = 0.0

    for t_int in range(20, 56, 2):
        t = t_int / 100
        entry = _metrics_at_threshold(samples, t, ai_idx, real_idx)
        results.append(entry)

        if mode == "balanced":
            score = entry["balanced"]
            marker_label = "best balanced"
        elif mode == "f1":
            score = entry["f1"]
            marker_label = "best f1"
        else:
            score = 0.75 * entry["ai_recall"] + 0.25 * entry["real_recall"]
            if entry["real_recall"] < 0.50:
                score -= 0.20
            marker_label = "best ai_priority"

        marker = ""
        if score > best_score:
            best_score = score
            best_threshold = t
            best_f1 = entry["f1"]
            best_balanced = entry["balanced"]
            marker = f" ← {marker_label}"

        print(
            f"  {t:>7.2f} | {entry['ai_recall']*100:>6.1f}% | "
            f"{entry['real_recall']*100:>7.1f}% | "
            f"{entry['weighted']*100:>7.1f}% | "
            f"{entry['f1']*100:>5.1f}%{marker}"
        )

    best_entry = next(r for r in results if r["threshold"] == best_threshold)
    print(f"\n  ✅  Optimal threshold ({mode}): {best_threshold:.2f}")
    print(f"      AI recall                 : {best_entry['ai_recall'] * 100:.1f}%")
    print(f"      Real recall               : {best_entry['real_recall'] * 100:.1f}%")
    print(f"      Balanced accuracy         : {best_balanced * 100:.1f}%")
    print(f"      F1                        : {best_f1 * 100:.1f}%")

    config = {
        "threshold": best_threshold,
        "decision_mode": f"ensemble_{mode}",
        "temperature": temperature,
        "use_tta": use_tta,
        "ensemble_weights": ensemble_weights,
        "best_f1": round(best_f1 * 100, 2),
        "balanced_accuracy": round(best_balanced * 100, 2),
        "ai_recall": round(best_entry["ai_recall"] * 100, 2),
        "real_recall": round(best_entry["real_recall"] * 100, 2),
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
    parser.add_argument("--mode", default="ai_priority",
                        choices=["ai_priority", "balanced", "f1"],
                        help="Threshold selection strategy")
    args = parser.parse_args()
    calibrate(args.weights, use_tta=not args.no_tta, mode=args.mode)
