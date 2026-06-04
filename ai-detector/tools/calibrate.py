"""
tools/calibrate.py
─────────────────────────────────────────────────────────────────────
Finds the optimal decision threshold on the validation set.

A threshold of 0.5 is mathematically neutral but NOT optimal for
imbalanced or cost-asymmetric problems. This script sweeps thresholds
from 0.05 to 0.95 and finds the one that maximises F1 score on
the validation set.

The found threshold is saved and used automatically by detect.py.

Usage:
  python tools/calibrate.py
  python tools/calibrate.py --weights weights/detector_v2_best.pth
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
DATA = Path("data/processed")


def load_model(weights_path: str, device):
    ckpt     = torch.load(weights_path, map_location=device, weights_only=True)
    version  = ckpt.get("model_version", "v1")

    if version in ["v2", "v3"]:
        from model.architecture_v2 import SentryEyeV2
        model = SentryEyeV2().to(device)
    else:
        from model.architecture import AIDetector
        model = AIDetector().to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, version, {v: k for k, v in ckpt["class_to_idx"].items()}


def calibrate(weights_path: str):
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    model, version, idx_to_class = load_model(weights_path, device)

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_ds     = datasets.ImageFolder(DATA / "val", transform=tf)
    val_loader = DataLoader(val_ds, batch_size=64,
                            shuffle=False, num_workers=0)

    # class_to_idx is {'ai': 0, 'real': 1} alphabetically
    AI_IDX = val_ds.class_to_idx["ai"]

    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(val_loader, desc="Collecting probs"):
            probs = F.softmax(model(imgs.to(device)), dim=1)
            all_probs.extend(probs[:, AI_IDX].cpu().tolist())
            all_labels.extend(labels.tolist())

    print(f"\n🎯  Threshold Calibration on Validation Set")
    print(f"    Samples: {len(all_labels)} "
          f"(AI={all_labels.count(AI_IDX)}, "
          f"Real={len(all_labels)-all_labels.count(AI_IDX)})\n")

    print(f"  {'Threshold':>10} | {'AI Prec':>8} | {'AI Recall':>9} | "
          f"{'AI F1':>7} | {'Acc':>6}")
    print(f"  {'-'*52}")

    best_f1        = 0.0
    best_threshold = 0.5
    results        = []

    for t in [i / 100 for i in range(5, 96, 5)]:
        preds = [1 if p >= t else 0 for p in all_probs]
        # AI is class 0, Real is class 1
        # "positive" = AI prediction
        tp = sum(1 for p, l in zip(preds, all_labels)
                 if p == 1 and l == AI_IDX)
        fp = sum(1 for p, l in zip(preds, all_labels)
                 if p == 1 and l != AI_IDX)
        fn = sum(1 for p, l in zip(preds, all_labels)
                 if p == 0 and l == AI_IDX)
        tn = sum(1 for p, l in zip(preds, all_labels)
                 if p == 0 and l != AI_IDX)

        prec   = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1     = 2 * prec * recall / (prec + recall + 1e-8)
        acc    = (tp + tn) / len(all_labels)

        results.append({
            "threshold": t, "precision": prec,
            "recall": recall, "f1": f1, "accuracy": acc
        })

        marker = ""
        if f1 > best_f1:
            best_f1        = f1
            best_threshold = t
            marker         = " ← best F1"

        print(f"  {t:>10.2f} | {prec*100:>7.1f}% | {recall*100:>8.1f}% | "
              f"{f1*100:>6.1f}% | {acc*100:>5.1f}%{marker}")

    print(f"\n  ✅  Optimal threshold: {best_threshold:.2f}")
    print(f"      Best F1 score    : {best_f1 * 100:.1f}%")

    # Save calibration config — detect.py reads this automatically
    config = {
        "threshold":      best_threshold,
        "best_f1":        round(best_f1 * 100, 2),
        "weights":        weights_path,
        "model_version":  version,
        "calibration_results": results,
    }
    Path("weights").mkdir(exist_ok=True)
    with open("weights/calibration.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n  Calibration saved → weights/calibration.json")
    print(f"  detect.py will now use threshold {best_threshold:.2f} "
          f"instead of 0.50")
    print(f"\nNext → python tools/evaluate_v2.py")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",
                        default="weights/detector_v2_best.pth")
    args = parser.parse_args()
    calibrate(args.weights)
