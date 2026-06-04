"""
model/train_v3.py
─────────────────────────────────────────────────────────────────────
Retraining on the V3 dataset with key improvements:
  1. Robust path resolution (resolves data, weights, and log directories relative to project root).
  2. Focal Loss for handling hard sample gradients.
  3. Balanced sampling to guarantee 50/50 batches.
  4. Spatio-frequency dual-branch architecture.

Usage:
  python ai-detector/model/train_v3.py --epochs 3 --batch 16
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from tqdm import tqdm

# Establish absolute project root directory
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))
from model.architecture_v3 import build_model_v3, count_params

def mixup_batch(imgs: torch.Tensor, labels: torch.Tensor,
                alpha: float = 0.3):
    """
    MixUp augmentation: blends pairs of images and their labels.
    This forces the model to learn smooth decision boundaries
    instead of sharp ones, which reduces overconfident wrong predictions.
    alpha controls blend strength: 0.3 = subtle, 1.0 = strong
    """
    if alpha <= 0:
        return imgs, labels, labels, 1.0

    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    lam = max(lam, 1 - lam)   # always blend more toward original

    batch_size = imgs.size(0)
    idx = torch.randperm(batch_size, device=imgs.device)

    mixed_imgs   = lam * imgs + (1 - lam) * imgs[idx]
    labels_a     = labels
    labels_b     = labels[idx]
    return mixed_imgs, labels_a, labels_b, lam

DATA_DIR    = PROJECT_ROOT / "data/processed"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
LOG_DIR     = PROJECT_ROOT / "logs"

WEIGHTS_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


# ── Focal Loss ─────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al. 2017).
    FL(pt) = -alpha * (1 - pt)^gamma * log(pt)

    gamma > 0 reduces the relative loss for well-classified examples,
    putting more focus on hard, misclassified ones.
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt      = torch.exp(-ce_loss)

        # Per-sample alpha weight: alpha for class 0 (ai), 1-alpha for class 1 (real)
        alpha_t = torch.where(targets == 0,
                              torch.tensor(self.alpha, device=logits.device),
                              torch.tensor(1 - self.alpha, device=logits.device))

        focal   = alpha_t * (1 - pt) ** self.gamma * ce_loss
        return focal.mean()


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((240, 240)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.05),
        transforms.ColorJitter(
            brightness=0.3, contrast=0.3,
            saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.RandomRotation(degrees=10),
        # JPEG compression augmentation
        transforms.RandomApply([
            transforms.Lambda(lambda img: __import__('io').BytesIO(
                (lambda buf: (img.save(buf, format='JPEG',
                               quality=__import__('random').randint(60, 95)),
                               buf)[1])(
                    __import__('io').BytesIO()
                ).getvalue()
            ) and img or img)
        ], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def make_balanced_loader(dataset, batch_size: int) -> DataLoader:
    """
    WeightedRandomSampler ensures every batch has ~50% real, ~50% AI.
    """
    class_counts = [0] * len(dataset.classes)
    for _, label in dataset.samples:
        class_counts[label] += 1

    total = sum(class_counts)
    weights = [total / class_counts[label]
               for _, label in dataset.samples]

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )
    return DataLoader(dataset, batch_size=batch_size,
                      sampler=sampler, num_workers=0, pin_memory=False)


def run_epoch(model, loader, criterion, optimizer,
              device, is_train: bool, tag: str):
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for imgs, labels in tqdm(loader, desc=tag, leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            if is_train:
                imgs_m, labels_a, labels_b, lam = mixup_batch(
                    imgs, labels, alpha=0.3)
                out  = model(imgs_m)
                # MixUp loss = weighted combination of two class losses
                loss = (lam * criterion(out, labels_a) +
                        (1 - lam) * criterion(out, labels_b))
            else:
                out  = model(imgs)
                loss = criterion(out, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct    += (out.argmax(1) == labels).sum().item()
            total      += imgs.size(0)

    return total_loss / total, correct / total


def train(epochs: int, batch: int, head_lr: float,
          backbone_lr: float, phase2_start: int,
          focal_gamma: float, focal_alpha: float):

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n🔍  SentryEye V3 — Training")
    print(f"    Device      : {device}")
    print(f"    Epochs      : {epochs}")
    print(f"    Batch size  : {batch}")
    print(f"    Focal gamma : {focal_gamma}")
    print(f"    Focal alpha : {focal_alpha} "
          f"(>0.5 = up-weight AI class)\n")

    train_tf, eval_tf = get_transforms()

    if not DATA_DIR.exists():
        print(f"❌  Error: Processed data directory not found at {DATA_DIR}.")
        print("    Please run data/balance_and_prepare.py first!")
        sys.exit(1)

    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_DIR / "val",   transform=eval_tf)

    print(f"  Class mapping : {train_ds.class_to_idx}")
    counts = {}
    for _, lbl in train_ds.samples:
        counts[lbl] = counts.get(lbl, 0) + 1
    print(f"  Train samples : {counts}")
    print(f"  Val samples   : {len(val_ds)}\n")

    train_loader = make_balanced_loader(train_ds, batch)
    val_loader   = DataLoader(val_ds, batch_size=batch,
                               shuffle=False, num_workers=0)

    # Phase 1: backbone frozen
    model     = build_model_v3(freeze_backbone=True).to(device)
    p         = count_params(model)
    criterion = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)

    print(f"  Phase 1 — backbone frozen")
    print(f"  Trainable: {p['trainable']:,} / {p['total']:,}\n")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=head_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = 0.0
    log = []

    for epoch in range(1, epochs + 1):
        # Unfreeze backbone at phase2_start
        if epoch == phase2_start:
            print(f"\n  → Phase 2: unfreezing backbone (epoch {epoch})")
            for param in model.spatial_backbone.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": model.spatial_backbone.parameters(),
                 "lr": backbone_lr},
                {"params": model.freq_branch.parameters(),
                 "lr": head_lr},
                {"params": model.head.parameters(),
                 "lr": head_lr},
            ], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs - phase2_start + 1,
                eta_min=1e-6)
            p = count_params(model)
            print(f"  Trainable: {p['trainable']:,} / {p['total']:,}\n")

        t0 = time.time()
        tr_loss, tr_acc = run_epoch(
            model, train_loader, criterion, optimizer,
            device, True,  f"Ep{epoch:02d} Train")
        va_loss, va_acc = run_epoch(
            model, val_loader, criterion, optimizer,
            device, False, f"Ep{epoch:02d} Val  ")
        scheduler.step()
        elapsed = time.time() - t0

        entry = {
            "epoch":      epoch,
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
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "val_acc":      va_acc,
                "class_to_idx": train_ds.class_to_idx,
                "model_version": "v3",
            }, WEIGHTS_DIR / "detector_v3_best.pth")
            marker = "  ← best ✓"

        print(f"  Epoch {epoch:>3}/{epochs} | "
              f"tr={tr_loss:.4f}/{tr_acc*100:.1f}% | "
              f"va={va_loss:.4f}/{va_acc*100:.1f}% | "
              f"{elapsed:.0f}s{marker}")

    torch.save({
        "epoch":        epochs,
        "model_state":  model.state_dict(),
        "val_acc":      va_acc,
        "class_to_idx": train_ds.class_to_idx,
        "model_version": "v3",
    }, WEIGHTS_DIR / "detector_v3_final.pth")

    with open(LOG_DIR / "training_v3_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  SentryEye V3 training complete")
    print(f"  Best val accuracy : {best_val_acc * 100:.1f}%")
    print(f"  Weights saved     : weights/detector_v3_best.pth")
    print(f"{'='*60}")
    print(f"\nNext → python tools/calibrate.py --weights weights/detector_v3_best.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",       type=int,   default=20)
    parser.add_argument("--batch",        type=int,   default=32)
    parser.add_argument("--head_lr",      type=float, default=3e-4)
    parser.add_argument("--backbone_lr",  type=float, default=3e-5)
    parser.add_argument("--phase2_start", type=int,   default=6)
    parser.add_argument("--focal_gamma",  type=float, default=2.0)
    parser.add_argument("--focal_alpha",  type=float, default=0.75)
    args = parser.parse_args()
    
    # Adjust phase 2 start dynamic default if epochs is small (e.g. 3)
    p2s = args.phase2_start
    if args.epochs < p2s:
        p2s = max(1, args.epochs - 1)
        
    train(args.epochs, args.batch, args.head_lr,
          args.backbone_lr, p2s,
          args.focal_gamma, args.focal_alpha)
