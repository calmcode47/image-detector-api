"""Validation metrics for checkpoint selection."""

from __future__ import annotations

import torch


def balanced_val_accuracy(
    model: torch.nn.Module,
    val_loader,
    device: torch.device,
    ai_idx: int,
) -> float:
    """Min of AI recall and real recall — prevents all-AI or all-real checkpoints."""
    tp = fp = fn = tn = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            preds = model(imgs.to(device)).argmax(dim=1)
            for pred, label in zip(preds.tolist(), labels.tolist()):
                pred_ai = pred == ai_idx
                is_ai = label == ai_idx
                if is_ai and pred_ai:
                    tp += 1
                elif not is_ai and pred_ai:
                    fp += 1
                elif is_ai and not pred_ai:
                    fn += 1
                else:
                    tn += 1
    ai_recall = tp / (tp + fn + 1e-8)
    real_recall = tn / (tn + fp + 1e-8)
    return min(ai_recall, real_recall)
