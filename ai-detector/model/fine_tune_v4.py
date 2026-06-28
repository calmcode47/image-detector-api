"""
model/fine_tune_v4.py
─────────────────────────────────────────────────────────────────────
Fine-tune an existing V4 checkpoint on hard AI failure cases (Gemini collages,
commercial generators) without full retraining from scratch.

Oversamples filenames matching HARD_PREFIXES so the model learns modern
composite / collage AI images that look like real flat-lay photos.

Usage:
  python data/ingest_hard_ai.py --image path/to/gemini.png
  python data/balance_and_prepare.py --per_class 4000
  python model/fine_tune_v4.py --epochs 8 --hard_weight 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from model.architecture_v3 import count_params
from model.load_utils import load_checkpoint
from model.metrics import balanced_val_accuracy
from model.train_v4 import (
    DATA_DIR,
    FocalLossWithSmoothing,
    WEIGHTS_DIR,
    LOG_DIR,
    get_transforms,
    mixup_batch,
    run_epoch,
)

WEIGHTS_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

HARD_PREFIXES = ("gemini_", "collage_", "hard_", "defactify_")


def _is_hard_sample(path: str) -> bool:
    name = Path(path).name
    return any(name.startswith(p) for p in HARD_PREFIXES)


def make_hard_weighted_loader(dataset, batch_size: int, hard_weight: float) -> DataLoader:
    weights = []
    hard_n = 0
    for path, label in dataset.samples:
        w = hard_weight if label == dataset.class_to_idx.get("ai", 0) and _is_hard_sample(path) else 1.0
        if w > 1.0:
            hard_n += 1
        weights.append(w)

    print(f"  Hard AI oversampling: {hard_n} files × {hard_weight:.0f}x weight")
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    return DataLoader(dataset, batch_size=batch_size,
                      sampler=sampler, num_workers=0, pin_memory=False)


def fine_tune(epochs: int, batch: int, head_lr: float, backbone_lr: float,
              hard_weight: float, resume: str):
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else "cpu")

    resume_path = Path(resume)
    if not resume_path.exists():
        print(f"❌  Checkpoint not found: {resume_path}")
        sys.exit(1)

    if not DATA_DIR.exists():
        print(f"❌  Processed data not found at {DATA_DIR}.")
        print("    Run: python data/balance_and_prepare.py")
        sys.exit(1)

    print(f"\n🔧  SentryEye V4 — Hard-case fine-tune")
    print(f"    Device     : {device}")
    print(f"    Resume     : {resume_path}")
    print(f"    Epochs     : {epochs}")
    print(f"    Hard weight: {hard_weight}x\n")

    train_tf, eval_tf = get_transforms()
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_DIR / "val",   transform=eval_tf)

    model, version, _, _ = load_checkpoint(str(resume_path), device)
    if version != "v4":
        print(f"  ⚠️  Expected v4 checkpoint, got {version}")

    criterion = FocalLossWithSmoothing(gamma=2.0, alpha=0.65, smoothing=0.08)
    train_loader = make_hard_weighted_loader(train_ds, batch, hard_weight)
    val_loader   = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=0)

    for param in model.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW([
        {"params": model.spatial_backbone.parameters(), "lr": backbone_lr},
        {"params": model.freq_branch.parameters(),      "lr": head_lr},
        {"params": model.head.parameters(),             "lr": head_lr},
    ], weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-7)

    p = count_params(model)
    print(f"  Trainable: {p['trainable']:,} / {p['total']:,}\n")

    best_balanced = 0.0
    log = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion,
                                    optimizer, device, True,
                                    f"FT{epoch:02d} Train")
        va_loss, va_acc = run_epoch(model, val_loader, criterion,
                                    optimizer, device, False,
                                    f"FT{epoch:02d} Val  ")
        va_balanced = balanced_val_accuracy(
            model, val_loader, device, train_ds.class_to_idx["ai"])
        scheduler.step()
        elapsed = time.time() - t0

        entry = {
            "epoch": epoch, "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc * 100, 2),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc * 100, 2),
            "val_balanced": round(va_balanced * 100, 2),
            "elapsed_s": round(elapsed, 1),
        }
        log.append(entry)

        marker = ""
        if va_balanced > best_balanced:
            best_balanced = va_balanced
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_acc": va_acc,
                "val_balanced": va_balanced,
                "class_to_idx": train_ds.class_to_idx,
                "model_version": "v4",
            }, WEIGHTS_DIR / "detector_v4_finetuned.pth")
            marker = "  ← best balanced ✓"

        print(f"  Epoch {epoch:>2}/{epochs} | "
              f"tr={tr_loss:.4f}/{tr_acc*100:.1f}% | "
              f"va={va_loss:.4f}/{va_acc*100:.1f}% | "
              f"bal={va_balanced*100:.1f}% | "
              f"{elapsed:.0f}s{marker}")

    with open(LOG_DIR / "fine_tune_v4_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Fine-tune complete — best balanced acc: {best_balanced * 100:.1f}%")
    print(f"  Weights: weights/detector_v4_finetuned.pth")
    print(f"  (Main training checkpoint weights/detector_v4_best.pth is unchanged)")
    print(f"{'='*60}")
    print(f"\nNext → python tools/calibrate.py --weights weights/detector_v4_finetuned.pth")
    print(f"       Compare with: python tools/calibrate.py --weights weights/detector_v4_best.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",      type=int,   default=8)
    parser.add_argument("--batch",       type=int,   default=32)
    parser.add_argument("--head_lr",     type=float, default=5e-5)
    parser.add_argument("--backbone_lr", type=float, default=5e-6)
    parser.add_argument("--hard_weight", type=float, default=3.0,
                        help="Sampler multiplier for gemini_/defactify_/hard_ AI files")
    parser.add_argument("--resume",      default="weights/detector_v4_final.pth")
    args = parser.parse_args()
    fine_tune(args.epochs, args.batch, args.head_lr, args.backbone_lr,
              args.hard_weight, args.resume)
