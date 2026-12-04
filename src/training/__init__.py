"""Training losses, AMP loop, checkpointing, and sliding-window evaluation."""

from src.training.losses import CompoundSegmentationLoss, MultiClassDiceLoss, build_loss_fn
from src.training.engine import (
    ensure_tiles_prepared,
    evaluate_full_tiles_sliding_window,
    plot_training_curves,
    train_segmentation_model,
)

__all__ = [
    "CompoundSegmentationLoss",
    "MultiClassDiceLoss",
    "build_loss_fn",
    "ensure_tiles_prepared",
    "evaluate_full_tiles_sliding_window",
    "plot_training_curves",
    "train_segmentation_model",
]
