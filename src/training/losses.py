"""Loss functions for imbalanced multi-class semantic segmentation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.taxonomy import IGNORE_INDEX, NUM_CLASSES


class MultiClassDiceLoss(nn.Module):
    """Soft multi-class Dice loss computed in float32, masking ignore_index pixels."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        ignore_index: int = IGNORE_INDEX,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        valid_mask = (targets != self.ignore_index).unsqueeze(1)  # (B, 1, H, W)
        if not torch.any(valid_mask):
            return logits_f.sum() * 0.0

        probs = F.softmax(logits_f, dim=1) * valid_mask
        safe_targets = targets.clamp(min=0, max=self.num_classes - 1)
        one_hot = (
            F.one_hot(safe_targets, num_classes=self.num_classes)
            .permute(0, 3, 1, 2)
            .float()
            * valid_mask
        )

        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_per_class.mean()


class CompoundSegmentationLoss(nn.Module):
    """Weighted Cross-Entropy + Multi-Class Dice loss with ignore_index masking."""

    def __init__(
        self,
        class_weights: Optional[Sequence[float]] = None,
        ignore_index: int = IGNORE_INDEX,
        num_classes: int = NUM_CLASSES,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
    ) -> None:
        super().__init__()
        weight_tensor = (
            torch.tensor(class_weights, dtype=torch.float32)
            if class_weights is not None
            else None
        )
        self.ce = nn.CrossEntropyLoss(weight=weight_tensor, ignore_index=ignore_index)
        self.dice = MultiClassDiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        ce_val = self.ce(logits_f, targets)
        dice_val = self.dice(logits_f, targets)
        return self.ce_weight * ce_val + self.dice_weight * dice_val


def build_loss_fn(
    class_weights_json: Optional[str | Path] = None,
    ce_weight: float = 0.5,
    dice_weight: float = 0.5,
    device: Optional[torch.device] = None,
) -> CompoundSegmentationLoss:
    """Construct CompoundSegmentationLoss loading train-only weights from JSON if provided."""
    weights = None
    if class_weights_json is not None and Path(class_weights_json).exists():
        with Path(class_weights_json).open("r", encoding="utf-8") as f:
            weights = json.load(f)["weights"]

    loss_fn = CompoundSegmentationLoss(
        class_weights=weights,
        ignore_index=IGNORE_INDEX,
        num_classes=NUM_CLASSES,
        ce_weight=ce_weight,
        dice_weight=dice_weight,
    )
    if device is not None:
        loss_fn = loss_fn.to(device)
    return loss_fn
