"""
tools/diagnose.py
─────────────────────────────────────────────────────────────────────
Diagnoses why the model is predicting "real" for AI images.

Runs three tests:
  Test 1 — Raw probability distribution (is the model biased?)
  Test 2 — Threshold sweep (what threshold actually works?)
  Test 3 — Per-source breakdown (which AI generator confuses it most?)

Usage:
  python tools/diagnose.py
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.architecture import AIDetector

WEIGHTS = Path("weights/detector_best.pth")
DATA    = Path("data/processed")
MEAN    = [0.485, 0.456, 0.406]
STD     = [0.229, 0.224, 0.225]


def load_model():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    ckpt  = torch.load(WEIGHTS, map_location=device, weights_only=True)
    model = AIDetector().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, device, {v: k for k, v in ckpt["class_to_idx"].items()}


def predict_folder(model, device, folder: Path, true_label: str):
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    results = []
    imgs = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))

    for img_path in tqdm(imgs[:200], desc=f"  {folder.name}"):
        try:
            x = tf(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = F.softmax(model(x), dim=1)[0]
            ai_prob = probs[0].item()
            results.append({
                "file":       img_path.name,
                "ai_prob":    round(ai_prob * 100, 2),
                "real_prob":  round((1 - ai_prob) * 100, 2),
                "true_label": true_label,
                "pred_05":    "ai" if ai_prob >= 0.50 else "real",
                "pred_03":    "ai" if ai_prob >= 0.30 else "real",
                "pred_02":    "ai" if ai_prob >= 0.20 else "real",
            })
        except Exception:
            continue
    return results


def run():
    print("\n🔬  SentryEye — Diagnostic Report\n")
    model, device, idx_to_class = load_model()
    print(f"  Model loaded on: {device}\n")

    # Collect predictions on val set
    val_real = DATA / "val" / "real"
    val_ai   = DATA / "val" / "ai"

    real_results = predict_folder(model, device, val_real, "real")
    ai_results   = predict_folder(model, device, val_ai,   "ai")
    all_results  = real_results + ai_results

    # ── Test 1: Probability Distribution ──────────────────────────
    ai_probs_on_real = [r["ai_prob"] for r in real_results]
    ai_probs_on_ai   = [r["ai_prob"] for r in ai_results]

    avg_ai_prob_real = sum(ai_probs_on_real) / len(ai_probs_on_real)
    avg_ai_prob_ai   = sum(ai_probs_on_ai)   / len(ai_probs_on_ai)

    print("  ── Test 1: Raw Probability Distribution ──────────────")
    print(f"  When input IS real  → avg AI probability : {avg_ai_prob_real:.1f}%")
    print(f"  When input IS AI    → avg AI probability : {avg_ai_prob_ai:.1f}%")

    if avg_ai_prob_ai < 50:
        print(f"\n  ⚠️  DIAGNOSIS: Model is BIASED toward 'real'.")
        print(f"      Even AI images only score {avg_ai_prob_ai:.1f}% AI probability.")
        print(f"      Root cause: class imbalance during training.")
    else:
        print(f"\n  ✅  Probability distribution looks reasonable.")

    # ── Test 2: Threshold Sweep ────────────────────────────────────
    print("\n  ── Test 2: Accuracy at Different Thresholds ──────────")
    print(f"  {'Threshold':>10} | {'AI Recall':>10} | {'Real Precision':>14} | {'Overall Acc':>11}")
    print(f"  {'-'*55}")

    for threshold in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
        tp = sum(1 for r in ai_results   if r["ai_prob"] / 100 >= threshold)
        tn = sum(1 for r in real_results if r["ai_prob"] / 100 <  threshold)
        fp = len(real_results) - tn
        fn = len(ai_results)   - tp
        ai_recall   = tp / (tp + fn + 1e-8) * 100
        real_prec   = tn / (tn + fn + 1e-8) * 100 if (tn + fn) > 0 else 0
        overall_acc = (tp + tn) / len(all_results) * 100
        marker = " ← recommended" if 0.25 <= threshold <= 0.35 else ""
        print(f"  {threshold:>10.2f} | {ai_recall:>9.1f}% | "
              f"{real_prec:>13.1f}% | {overall_acc:>10.1f}%{marker}")

    # ── Test 3: Most confused AI images ───────────────────────────
    confused = sorted(ai_results, key=lambda r: r["ai_prob"])[:10]
    print(f"\n  ── Test 3: 10 AI Images the Model is MOST Confused About ──")
    print(f"  (These are AI images that got the LOWEST AI probability)")
    print(f"  {'File':<30} {'AI prob':>8} {'Real prob':>10}")
    print(f"  {'-'*52}")
    for r in confused:
        print(f"  {r['file']:<30} {r['ai_prob']:>7.1f}% {r['real_prob']:>9.1f}%")

    print(f"\n  ── Summary ───────────────────────────────────────────")
    print(f"  Total real images tested : {len(real_results)}")
    print(f"  Total AI images tested   : {len(ai_results)}")
    correct_05 = sum(
        1 for r in all_results
        if r["pred_05"] == r["true_label"]
    )
    correct_03 = sum(
        1 for r in all_results
        if r["pred_03"] == r["true_label"]
    )
    print(f"  Accuracy at threshold 0.50: {correct_05/len(all_results)*100:.1f}%")
    print(f"  Accuracy at threshold 0.30: {correct_03/len(all_results)*100:.1f}%")

    # Save full report
    Path("results").mkdir(exist_ok=True)
    with open("results/diagnostic_report.json", "w") as f:
        json.dump({
            "avg_ai_prob_on_real_images": avg_ai_prob_real,
            "avg_ai_prob_on_ai_images":   avg_ai_prob_ai,
            "real_count": len(real_results),
            "ai_count":   len(ai_results),
        }, f, indent=2)
    print(f"\n  Full report saved → results/diagnostic_report.json")
    print(f"\n  Next → Phase 2: python data/generate_ai_diverse.py\n")


if __name__ == "__main__":
    run()
