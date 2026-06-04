"""
tools/temperature_scale.py
─────────────────────────────────────────────────────────────────────
Finds the optimal temperature T on the validation set using
Negative Log-Likelihood minimization.

Temperature scaling is a post-hoc calibration technique:
  calibrated_probs = softmax(logits / T)

A T > 1 makes predictions less extreme (reduces overconfidence).
A T < 1 makes predictions more extreme.

Optimal T is saved to weights/calibration.json alongside threshold.
Once saved, it is automatically applied by the inference pipeline.

Usage:
  python tools/temperature_scale.py
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# Resolve project root dynamically to support running from workspace root or project root
current_dir = Path(__file__).resolve().parent.parent
if (current_dir / "ai-detector").exists():
    project_root = current_dir / "ai-detector"
else:
    project_root = current_dir

sys.path.insert(0, str(project_root))

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
DATA = project_root / "data/processed"


def load_model(weights_path: str, device):
    ckpt    = torch.load(weights_path, map_location=device, weights_only=True)
    version = ckpt.get("model_version", "v3")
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
    model.to(device).eval()
    return model, ckpt["class_to_idx"]


def collect_logits(model, device, loader):
    all_logits, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Collecting logits"):
            logits = model(imgs.to(device))
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
    return torch.cat(all_logits), torch.cat(all_labels)


def find_temperature(logits: torch.Tensor,
                     labels: torch.Tensor) -> float:
    """Grid search for optimal temperature T."""
    best_t   = 1.0
    best_nll = float("inf")

    print(f"\n  Sweeping temperature T...")
    print(f"  {'T':>6} | {'NLL Loss':>10} | {'ECE':>8}")
    print(f"  {'-'*32}")

    for t in [0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 1.8, 2.0,
              2.5, 3.0, 3.5, 4.0, 5.0]:
        scaled = logits / t
        nll    = F.cross_entropy(scaled, labels).item()
        probs  = F.softmax(scaled, dim=1)

        # ECE (Expected Calibration Error) — lower is better
        confidences = probs.max(dim=1).values
        predictions = probs.argmax(dim=1)
        correct     = (predictions == labels).float()
        ece         = 0.0
        for i in range(10):
            lo, hi = i / 10, (i + 1) / 10
            mask   = (confidences >= lo) & (confidences < hi)
            if mask.sum() > 0:
                ece += (mask.float().mean() *
                        (correct[mask].mean() -
                         confidences[mask].mean()).abs()).item()

        marker = " ← best" if nll < best_nll else ""
        print(f"  {t:>6.1f} | {nll:>10.4f} | {ece:>7.4f}{marker}")

        if nll < best_nll:
            best_nll = nll
            best_t   = t

    return best_t


def run():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")

    cal_path     = project_root / "weights/calibration.json"
    weights_name = "weights/detector_v3_best.pth"
    if cal_path.exists():
        with open(cal_path) as f:
            weights_name = json.load(f).get("weights", weights_name)

    weights_path = project_root / weights_name
    if not weights_path.exists():
        weights_path = project_root / "weights" / Path(weights_name).name

    print(f"\n🌡️   Temperature Scaling Calibration")
    print(f"    Weights : {weights_path}")
    print(f"    Device  : {device}\n")

    model, class_to_idx = load_model(str(weights_path), device)

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_ds     = datasets.ImageFolder(DATA / "val", transform=tf)
    val_loader = DataLoader(val_ds, batch_size=64,
                            shuffle=False, num_workers=0)

    logits, labels = collect_logits(model, device, val_loader)
    best_t         = find_temperature(logits, labels)

    print(f"\n  ✅  Optimal temperature: T = {best_t:.1f}")
    if best_t > 1.0:
        print(f"      Model was overconfident → T > 1 reduces confidence")
    elif best_t < 1.0:
        print(f"      Model was underconfident → T < 1 sharpens predictions")
    else:
        print(f"      Model is well-calibrated → T = 1, no change needed")

    # Update calibration.json with temperature
    cal = {}
    if cal_path.exists():
        with open(cal_path) as f:
            cal = json.load(f)
    cal["temperature"] = best_t
    with open(cal_path, "w") as f:
        json.dump(cal, f, indent=2)

    print(f"\n  Saved T={best_t} to {cal_path}")
    print(f"  The inference pipeline will now divide logits by T={best_t}")
    print(f"  before softmax, producing better-calibrated probabilities.\n")


if __name__ == "__main__":
    run()
