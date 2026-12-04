"""Unified semantic segmentation metrics (6-class DeepGlobe & 5-class synopsis)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.data.taxonomy import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES, SYNOPSIS_CLASS_INDICES


class SegmentationEvaluator:
    """Accumulates a global confusion matrix and computes all 9 segmentation metrics."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        ignore_index: int = IGNORE_INDEX,
        class_names: Sequence[str] = CLASS_NAMES,
        synopsis_indices: Sequence[int] = SYNOPSIS_CLASS_INDICES,
    ) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = list(class_names)
        self.synopsis_indices = list(synopsis_indices)
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self) -> None:
        self.cm.fill(0)

    def update(self, preds: np.ndarray, targets: np.ndarray) -> None:
        """Update confusion matrix with integer prediction and ground-truth arrays."""
        if preds.shape != targets.shape:
            raise ValueError(f"Shape mismatch: preds {preds.shape} vs targets {targets.shape}")

        valid = targets != self.ignore_index
        if not np.any(valid):
            return

        t = targets[valid].astype(np.int64, copy=False)
        p = preds[valid].astype(np.int64, copy=False)
        in_range = (t >= 0) & (t < self.num_classes) & (p >= 0) & (p < self.num_classes)
        if not np.all(in_range):
            t = t[in_range]
            p = p[in_range]

        hist = np.bincount(self.num_classes * t + p, minlength=self.num_classes ** 2)
        self.cm += hist.reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict[str, object]:
        """Compute global OA, precision, recall, F1, IoU, Dice, and synopsis subset metrics."""
        cm = self.cm.astype(np.float64)
        total = float(cm.sum())
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        oa = float(tp.sum() / total) if total > 0 else 0.0
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
        iou = np.divide(tp, tp + fp + fn, out=np.zeros_like(tp), where=(tp + fp + fn) > 0)
        dice = f1  # For crisp multi-class predictions, class-wise Dice equals F1

        syn_idx = self.synopsis_indices
        return {
            "total_valid_pixels": int(total),
            "overall_accuracy": oa,
            "macro_precision_6cls": float(np.mean(precision)),
            "macro_recall_6cls": float(np.mean(recall)),
            "macro_f1_6cls": float(np.mean(f1)),
            "miou_6cls": float(np.mean(iou)),
            "mean_dice_6cls": float(np.mean(dice)),
            "macro_precision_5cls_synopsis": float(np.mean(precision[syn_idx])),
            "macro_recall_5cls_synopsis": float(np.mean(recall[syn_idx])),
            "macro_f1_5cls_synopsis": float(np.mean(f1[syn_idx])),
            "miou_5cls_synopsis": float(np.mean(iou[syn_idx])),
            "mean_dice_5cls_synopsis": float(np.mean(dice[syn_idx])),
            "per_class_precision": {self.class_names[i]: float(precision[i]) for i in range(self.num_classes)},
            "per_class_recall": {self.class_names[i]: float(recall[i]) for i in range(self.num_classes)},
            "per_class_f1": {self.class_names[i]: float(f1[i]) for i in range(self.num_classes)},
            "per_class_iou": {self.class_names[i]: float(iou[i]) for i in range(self.num_classes)},
            "per_class_dice": {self.class_names[i]: float(dice[i]) for i in range(self.num_classes)},
            "confusion_matrix": self.cm.tolist(),
        }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
    title: str = "Normalized Confusion Matrix",
    save_path: Optional[str | Path] = None,
    normalize: bool = True,
) -> plt.Figure:
    """Render and optionally save a publication-quality confusion matrix heatmap."""
    arr = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = arr.sum(axis=1, keepdims=True)
        plot_arr = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums > 0) * 100.0
        fmt = ".1f"
        cbar_label = "Row Percentage (%)"
    else:
        plot_arr = arr
        fmt = ".0f"
        cbar_label = "Pixel Count"

    fig, ax = plt.subplots(figsize=(8.5, 7), dpi=150)
    sns.heatmap(
        plot_arr,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": cbar_label},
        ax=ax,
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")
    ax.set_title(title)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
