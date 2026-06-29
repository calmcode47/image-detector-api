"""
tools/evaluate.py
─────────────────────────────────────────────────────────────────────
Evaluates the trained detector on the held-out TEST set.

Outputs:
  Accuracy, Precision, Recall, F1 per class
  Confusion matrix
  ROC curve (AUC score)
  results/eval_report.json

Usage:
  python tools/evaluate.py
  python tools/evaluate.py --weights weights/detector_final.pth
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

DATA_DIR    = Path("data/processed")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

CALIBRATION = Path("weights/calibration.json")


def load_runtime_config(weights_path: str) -> dict:
    if not CALIBRATION.exists():
        return {
            "threshold": 0.5,
            "temperature": 1.0,
            "use_tta": True,
            "weights": weights_path,
        }

    with open(CALIBRATION) as f:
        cfg = json.load(f)
    return {
        "threshold": cfg.get("threshold", 0.38),
        "temperature": cfg.get("temperature", 1.0),
        "use_tta": cfg.get("use_tta", True),
        "weights": weights_path or cfg.get("weights", "weights/detector_v4_best.pth"),
        "ensemble_weights": cfg.get("ensemble_weights", dict(DEFAULT_ENSEMBLE_WEIGHTS)),
    }


def collect_samples(split_dir: Path, class_to_idx: dict[str, int]) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for class_name, class_idx in class_to_idx.items():
        class_dir = split_dir / class_name
        if not class_dir.exists():
            continue
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            samples.extend((path, class_idx) for path in class_dir.glob(pattern))
    return sorted(samples)


def evaluate(weights_path: str):
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")

    config = load_runtime_config(weights_path)
    threshold = float(config["threshold"])
    temperature = max(float(config["temperature"]), 1e-6)
    use_tta = bool(config["use_tta"])
    weights = config["weights"]
    ensemble_weights = config.get("ensemble_weights", dict(DEFAULT_ENSEMBLE_WEIGHTS))

    model, version, class_to_idx, idx_to_class = load_checkpoint(weights, device)
    ai_idx = class_to_idx["ai"]
    samples = collect_samples(DATA_DIR / "test", class_to_idx)

    print(f"\n📊  Evaluating on test set")
    print(f"    Weights    : {weights}")
    print(f"    Version    : {version}")
    print(f"    Threshold  : {threshold:.2f}")
    print(f"    Temperature: {temperature:.2f}")
    print(f"    TTA        : {use_tta}")
    print(f"    Ensemble   : model={ensemble_weights['model']}, "
          f"fft={ensemble_weights['fft']}, hard={ensemble_weights['hard']}\n")

    class_names = [idx_to_class[i] for i in sorted(idx_to_class)]
    all_labels, all_preds, all_probs = [], [], []

    for path, label in tqdm(samples, desc="Testing"):
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            continue
        ai_prob, real_prob, _ = predict_probs(
            model, img, device, ai_idx,
            use_tta=use_tta, temperature=temperature,
        )
        ensemble_prob, fft_score, hard_score = ensemble_ai_probability(
            ai_prob,
            img,
            model_weight=ensemble_weights.get("model", DEFAULT_ENSEMBLE_WEIGHTS["model"]),
            fft_weight=ensemble_weights.get("fft", DEFAULT_ENSEMBLE_WEIGHTS["fft"]),
            hard_weight=ensemble_weights.get("hard", DEFAULT_ENSEMBLE_WEIGHTS["hard"]),
        )
        is_ai = classify_ensemble(
            ensemble_prob,
            threshold,
            model_ai_prob=ai_prob,
            fft_score=fft_score,
            hard_score=hard_score,
        )
        pred = ai_idx if is_ai else class_to_idx["real"]
        decision_prob = ensemble_prob if is_ai else (1.0 - ensemble_prob)
        probs_by_idx = [0.0] * len(idx_to_class)
        probs_by_idx[ai_idx] = decision_prob
        probs_by_idx[class_to_idx["real"]] = 1.0 - decision_prob
        all_labels.append(label)
        all_preds.append(pred)
        all_probs.append(probs_by_idx)

    n          = len(all_labels)
    acc        = sum(p == l for p, l in zip(all_preds, all_labels)) / n
    avg_conf   = sum(max(p) for p in all_probs) / n

    confusion  = [[0, 0], [0, 0]]
    for true, pred in zip(all_labels, all_preds):
        confusion[true][pred] += 1

    per_class = {}
    for i, cls in enumerate(class_names):
        tp = confusion[i][i]
        fp = sum(confusion[j][i] for j in range(2) if j != i)
        fn = sum(confusion[i][j] for j in range(2) if j != i)
        pr = tp / (tp + fp + 1e-8)
        re = tp / (tp + fn + 1e-8)
        f1 = 2 * pr * re / (pr + re + 1e-8)
        per_class[cls] = {
            "precision": round(pr * 100, 1),
            "recall":    round(re * 100, 1),
            "f1":        round(f1 * 100, 1),
            "support":   sum(confusion[i]),
        }

    print(f"\n{'='*60}")
    print(f"  TEST SET RESULTS")
    print(f"{'='*60}")
    print(f"  Overall Accuracy   : {acc * 100:.2f}%")
    print(f"  Average Confidence : {avg_conf * 100:.1f}%")
    print(f"\n  {'Class':<10} {'Precision':>10} {'Recall':>8} "
          f"{'F1':>6} {'Count':>7}")
    print(f"  {'-'*45}")
    for cls, m in per_class.items():
        print(f"  {cls:<10} {m['precision']:>9.1f}% {m['recall']:>7.1f}% "
              f"{m['f1']:>5.1f}% {m['support']:>7}")
    print(f"\n  Confusion Matrix (rows=true, cols=predicted):")
    print(f"  {'':>12}", end="")
    for c in class_names:
        print(f"  {c:>8}", end="")
    print()
    for i, cls in enumerate(class_names):
        print(f"  {cls:>12}", end="")
        for j in range(2):
            print(f"  {confusion[i][j]:>8}", end="")
        print()
    print(f"{'='*60}")

    report = {
        "accuracy": round(acc * 100, 2),
        "avg_confidence": round(avg_conf * 100, 2),
        "weights": weights,
        "model_version": version,
        "threshold": threshold,
        "temperature": temperature,
        "use_tta": use_tta,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "class_names": class_names,
        "test_samples": n,
    }
    out_path = RESULTS_DIR / "eval_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved → {out_path}")
    print(f"  Next → python tools/detect.py --image path/to/any/image.jpg")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="")
    args = parser.parse_args()
    evaluate(args.weights)
