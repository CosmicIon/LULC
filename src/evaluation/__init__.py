"""Evaluation metrics, confusion matrix plotting, and experiment registry."""

from src.evaluation.metrics import SegmentationEvaluator, plot_confusion_matrix
from src.evaluation.registry import ExperimentTracker, load_registry, rebuild_registry, save_prediction_overlay

__all__ = [
    "SegmentationEvaluator",
    "plot_confusion_matrix",
    "ExperimentTracker",
    "load_registry",
    "rebuild_registry",
    "save_prediction_overlay",
]
