"""
model/train.py
─────────────────────────────────────────────────────────────────────
Two-phase training:
  Phase 1 (epochs 1–5):   Backbone frozen. Train head only. LR = 3e-4.
  Phase 2 (epochs 6–end): Full fine-tune. Backbone LR = 3e-5, head LR = 1e-4.

This prevents the pretrained backbone weights being destroyed early in
training when the head is still random.

Usage:
  python model/train.py
  python model/train.py --epochs 25 --batch 32
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.architecture import build_model, count_params

DATA_DIR    = Path("data/processed")
WEIGHTS_DIR = Path("weights")
LOG_DIR     = Path("logs")

WEIGHTS_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# ImageNet normalisation (required for pretrained EfficientNet)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((232, 232)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.05),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def run_epoch(model, loader, criterion, optimizer,
              device, is_train: bool, phase: str):
    model.train(is_train)
    total_loss = 0.0
    correct    = 0
    total      = 0

    with torch.set_grad_enabled(is_train):
        for imgs, labels in tqdm(loader, desc=phase, leave=False):
            imgs, labels = imgs.to(device), labels.to(device)

            out  = model(imgs)
            loss = criterion(out, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds  = out.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += imgs.size(0)

    return total_loss / total, correct / total


def train(epochs: int, batch_size: int,
          head_lr: float, backbone_lr: float,
          phase2_start: int):

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\n🔍  AI Image Detector — Training")
    print(f"    Device     : {device}")
    print(f"    Epochs     : {epochs} (Phase 1: 1–{phase2_start-1}, "
          f"Phase 2: {phase2_start}–{epochs})")
    print(f"    Batch size : {batch_size}")
    print(f"    Head LR    : {head_lr}")
    print(f"    Backbone LR: {backbone_lr} (Phase 2)\n")

    train_tf, eval_tf = get_transforms()
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_DIR / "val",   transform=eval_tf)

    print(f"  Class mapping : {train_ds.class_to_idx}")
    print(f"  Train samples : {len(train_ds)}")
    print(f"  Val samples   : {len(val_ds)}\n")

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)

    # Phase 1 — frozen backbone
    model = build_model(freeze_backbone=True).to(device)
    p     = count_params(model)
    print(f"  Phase 1 — backbone frozen")
    print(f"  Trainable params: {p['trainable']:,} / {p['total']:,}\n")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Phase 1 optimizer (head only)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=head_lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )

    best_val_acc = 0.0
    log = []

    for epoch in range(1, epochs + 1):
        # Switch to Phase 2: unfreeze backbone at phase2_start
        if epoch == phase2_start:
            print(f"\n  → Phase 2: unfreezing backbone (epoch {epoch})")
            for param in model.backbone.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": model.backbone.parameters(),
                 "lr": backbone_lr},
                {"params": model.head.parameters(),
                 "lr": head_lr},
            ], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs - phase2_start + 1, eta_min=1e-6
            )
            p = count_params(model)
            print(f"  Trainable params: {p['trainable']:,} / {p['total']:,}\n")

        t0 = time.time()
        tr_loss, tr_acc = run_epoch(
            model, train_loader, criterion, optimizer, device,
            is_train=True, phase=f"Ep{epoch:02d} Train")
        va_loss, va_acc = run_epoch(
            model, val_loader, criterion, optimizer, device,
            is_train=False, phase=f"Ep{epoch:02d} Val  ")
        scheduler.step()
        elapsed = time.time() - t0

        entry = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_acc":  round(tr_acc * 100, 2),
            "val_loss":   round(va_loss, 4),
            "val_acc":    round(va_acc * 100, 2),
            "elapsed_s":  round(elapsed, 1),
        }
        log.append(entry)

        marker = ""
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_acc":     va_acc,
                "class_to_idx": train_ds.class_to_idx,
            }, WEIGHTS_DIR / "detector_best.pth")
            marker = "  ← best ✓"

        print(f"  Epoch {epoch:>3}/{epochs} | "
              f"tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:.1f}% | "
              f"va_loss={va_loss:.4f} va_acc={va_acc*100:.1f}% | "
              f"{elapsed:.0f}s{marker}")

    # Save final
    torch.save({
        "epoch": epochs,
        "model_state": model.state_dict(),
        "val_acc": va_acc,
        "class_to_idx": train_ds.class_to_idx,
    }, WEIGHTS_DIR / "detector_final.pth")

    with open(LOG_DIR / "training_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best val accuracy : {best_val_acc * 100:.1f}%")
    print(f"  Best weights      : weights/detector_best.pth")
    print(f"  Training log      : logs/training_log.json")
    print(f"{'='*60}")
    print(f"\nNext → python tools/evaluate.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",       type=int,   default=20)
    parser.add_argument("--batch",        type=int,   default=32)
    parser.add_argument("--head_lr",      type=float, default=3e-4)
    parser.add_argument("--backbone_lr",  type=float, default=3e-5)
    parser.add_argument("--phase2_start", type=int,   default=6,
                        help="Epoch to unfreeze backbone (default: 6)")
    args = parser.parse_args()
    train(args.epochs, args.batch, args.head_lr,
          args.backbone_lr, args.phase2_start)
