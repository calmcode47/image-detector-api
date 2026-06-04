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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.architecture import AIDetector

DATA_DIR    = Path("data/processed")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


def load_model(weights_path: str, device):
    ckpt    = torch.load(weights_path, map_location=device, weights_only=True)
    version = ckpt.get("model_version", "v1")
    if version in ["v2", "v3"]:
        from model.architecture_v2 import SentryEyeV2
        model = SentryEyeV2().to(device)
    else:
        model = AIDetector().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}
    return model, idx_to_class, ckpt.get("val_acc", 0)


def evaluate(weights_path: str):
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")

    model, idx_to_class, val_acc = load_model(weights_path, device)
    print(f"\n📊  Evaluating on test set")
    print(f"    Weights  : {weights_path}")
    print(f"    Val acc  : {val_acc*100:.1f}% (during training)\n")

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_ds     = datasets.ImageFolder(DATA_DIR / "test", transform=tf)
    test_loader = DataLoader(test_ds, batch_size=64,
                             shuffle=False, num_workers=0)
    class_names = [idx_to_class[i] for i in range(2)]

    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Testing"):
            imgs   = imgs.to(device)
            out    = model(imgs)
            probs  = F.softmax(out, dim=1)
            preds  = out.argmax(dim=1)
            all_labels.extend(labels.tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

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
    parser.add_argument("--weights", default="weights/detector_best.pth")
    args = parser.parse_args()
    evaluate(args.weights)
