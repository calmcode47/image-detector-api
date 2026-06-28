"""
model/train_v4.py
─────────────────────────────────────────────────────────────────────
V4 retraining on the expanded multi-generator dataset.

Key improvements over V3:
  1. Stronger augmentations targeting cross-generator generalization.
  2. Label smoothing to prevent overconfidence on seen generators.
  3. Lower learning rate with longer warmup for better convergence.
  4. JPEG compression augmentation (matches real-world social media images).
  5. Gaussian noise augmentation (simulates sensor noise in real photos).

Usage:
  python ai-detector/model/train_v4.py --epochs 20 --batch 16
"""

import argparse
import json
import sys
import time
import io
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF
from tqdm import tqdm
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))
from model.architecture_v3 import build_model_v3, count_params
from model.metrics import balanced_val_accuracy

DATA_DIR    = PROJECT_ROOT / "data/processed"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
LOG_DIR     = PROJECT_ROOT / "logs"

WEIGHTS_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


# ── Augmentation helpers ───────────────────────────────────────────────────────

class GaussianNoise:
    """Add Gaussian noise to simulate camera sensor noise in real photos."""
    def __init__(self, std=0.02):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.3:
            noise = torch.randn_like(tensor) * self.std
            return (tensor + noise).clamp(0, 1)
        return tensor


class JPEGCompression:
    """Simulate JPEG compression artifacts (common in social media images)."""
    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.4:
            quality = random.randint(50, 92)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            return Image.open(buf).copy()
        return img


class RandomErasing:
    """Randomly erase a rectangle — forces model not to rely on single region."""
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.15:
            c, h, w = tensor.shape
            rh = random.randint(h // 10, h // 4)
            rw = random.randint(w // 10, w // 4)
            y  = random.randint(0, h - rh)
            x  = random.randint(0, w - rw)
            tensor[:, y:y+rh, x:x+rw] = torch.randn(c, rh, rw) * 0.1
        return tensor


# ── Focal Loss with label smoothing ───────────────────────────────────────────

class FocalLossWithSmoothing(nn.Module):
    """
    Focal Loss + Label Smoothing.
    Label smoothing (eps=0.1) prevents the model from being overconfident
    on training generators, improving generalization to unseen ones.
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.75,
                 smoothing: float = 0.1):
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)
        # Smooth targets
        with torch.no_grad():
            smooth_targets = torch.full_like(logits,
                                             self.smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1),
                                    1.0 - self.smoothing)

        log_probs = F.log_softmax(logits, dim=1)
        ce_loss   = -(smooth_targets * log_probs).sum(dim=1)
        pt        = torch.exp(-ce_loss)

        alpha_t = torch.where(
            targets == 0,
            torch.tensor(self.alpha, device=logits.device),
            torch.tensor(1 - self.alpha, device=logits.device)
        )
        focal = alpha_t * (1 - pt) ** self.gamma * ce_loss
        return focal.mean()


# ── MixUp ─────────────────────────────────────────────────────────────────────

def mixup_batch(imgs, labels, alpha=0.3):
    if alpha <= 0:
        return imgs, labels, labels, 1.0
    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    lam = max(lam, 1 - lam)
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    return lam * imgs + (1 - lam) * imgs[idx], labels, labels[idx], lam


# ── Transforms ────────────────────────────────────────────────────────────────

def get_transforms():
    train_tf = transforms.Compose([
        JPEGCompression(),
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15,
                               saturation=0.1, hue=0.02),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        GaussianNoise(std=0.02),
        RandomErasing(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


# ── Balanced loader ───────────────────────────────────────────────────────────

def make_balanced_loader(dataset, batch_size: int) -> DataLoader:
    class_counts = [0] * len(dataset.classes)
    for _, label in dataset.samples:
        class_counts[label] += 1
    total   = sum(class_counts)
    weights = [total / class_counts[label] for _, label in dataset.samples]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    return DataLoader(dataset, batch_size=batch_size,
                      sampler=sampler, num_workers=0, pin_memory=False)


# ── Epoch runner ──────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer,
              device, is_train: bool, tag: str):
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for imgs, labels in tqdm(loader, desc=tag, leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            if is_train:
                imgs_m, la, lb, lam = mixup_batch(imgs, labels, alpha=0.3)
                out  = model(imgs_m)
                loss = lam * criterion(out, la) + (1 - lam) * criterion(out, lb)
            else:
                out  = model(imgs)
                loss = criterion(out, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct    += (out.argmax(1) == labels).sum().item()
            total      += imgs.size(0)

    return total_loss / total, correct / total


# ── Main training loop ────────────────────────────────────────────────────────

def train(epochs: int, batch: int, head_lr: float,
          backbone_lr: float, phase2_start: int,
          focal_gamma: float, focal_alpha: float):

    device = torch.device(
        "mps"  if torch.backends.mps.is_available()  else
        "cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n🔍  SentryEye V4 — Multi-Generator Training")
    print(f"    Device      : {device}")
    print(f"    Epochs      : {epochs}")
    print(f"    Batch size  : {batch}")
    print(f"    Focal gamma : {focal_gamma}")
    print(f"    Label smooth: 0.10\n")

    train_tf, eval_tf = get_transforms()

    if not DATA_DIR.exists():
        print(f"❌  Processed data not found at {DATA_DIR}.")
        print("    Run: python data/balance_and_prepare.py")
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
    criterion = FocalLossWithSmoothing(gamma=focal_gamma, alpha=focal_alpha,
                                       smoothing=0.10)
    p = count_params(model)
    print(f"  Phase 1 — backbone frozen")
    print(f"  Trainable: {p['trainable']:,} / {p['total']:,}\n")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=head_lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6)

    best_balanced = 0.0
    log = []

    for epoch in range(1, epochs + 1):
        if epoch == phase2_start:
            print(f"\n  → Phase 2: unfreezing backbone (epoch {epoch})")
            for param in model.spatial_backbone.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": model.spatial_backbone.parameters(),
                 "lr": backbone_lr},
                {"params": model.freq_branch.parameters(), "lr": head_lr},
                {"params": model.head.parameters(),        "lr": head_lr},
            ], weight_decay=2e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs - phase2_start + 1, eta_min=1e-6)
            p = count_params(model)
            print(f"  Trainable: {p['trainable']:,} / {p['total']:,}\n")

        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion,
                                    optimizer, device, True,
                                    f"Ep{epoch:02d} Train")
        va_loss, va_acc = run_epoch(model, val_loader, criterion,
                                    optimizer, device, False,
                                    f"Ep{epoch:02d} Val  ")
        va_balanced = balanced_val_accuracy(
            model, val_loader, device, train_ds.class_to_idx["ai"])
        scheduler.step()
        elapsed = time.time() - t0

        entry = {
            "epoch": epoch, "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc * 100, 2),
            "val_loss": round(va_loss, 4),
            "val_acc":  round(va_acc * 100, 2),
            "val_balanced": round(va_balanced * 100, 2),
            "elapsed_s": round(elapsed, 1),
        }
        log.append(entry)

        marker = ""
        if va_balanced > best_balanced:
            best_balanced = va_balanced
            torch.save({
                "epoch":         epoch,
                "model_state":   model.state_dict(),
                "val_acc":       va_acc,
                "val_balanced":  va_balanced,
                "class_to_idx":  train_ds.class_to_idx,
                "model_version": "v4",
            }, WEIGHTS_DIR / "detector_v4_best.pth")
            marker = "  ← best balanced ✓"

        print(f"  Epoch {epoch:>3}/{epochs} | "
              f"tr={tr_loss:.4f}/{tr_acc*100:.1f}% | "
              f"va={va_loss:.4f}/{va_acc*100:.1f}% | "
              f"bal={va_balanced*100:.1f}% | "
              f"{elapsed:.0f}s{marker}")

    # Save final
    torch.save({
        "epoch":         epochs,
        "model_state":   model.state_dict(),
        "val_acc":       va_acc,
        "class_to_idx":  train_ds.class_to_idx,
        "model_version": "v4",
    }, WEIGHTS_DIR / "detector_v4_final.pth")

    with open(LOG_DIR / "training_v4_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  SentryEye V4 training complete")
    print(f"  Best balanced acc : {best_balanced * 100:.1f}%")
    print(f"  Weights saved     : weights/detector_v4_best.pth")
    print(f"{'='*60}")
    print(f"\nNext → python tools/calibrate.py --weights weights/detector_v4_best.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",       type=int,   default=15)
    parser.add_argument("--batch",        type=int,   default=32)
    parser.add_argument("--head_lr",      type=float, default=3e-4)
    parser.add_argument("--backbone_lr",  type=float, default=3e-5)
    parser.add_argument("--phase2_start", type=int,   default=3)
    parser.add_argument("--focal_gamma",  type=float, default=2.0)
    parser.add_argument("--focal_alpha",  type=float, default=0.75)
    args = parser.parse_args()

    p2s = args.phase2_start
    if args.epochs < p2s:
        p2s = max(1, args.epochs - 1)

    train(args.epochs, args.batch, args.head_lr,
          args.backbone_lr, p2s,
          args.focal_gamma, args.focal_alpha)
