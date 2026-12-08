"""Visualization utilities for EDA, model comparison, and qualitative overlays."""

from importlib import import_module

from src.visualization.comparison import (
    build_classified_map_strips,
    plot_combined_training_curves,
    plot_confusion_matrices_grid,
    plot_efficiency_vs_accuracy,
    plot_overall_metrics_comparison,
    plot_per_class_heatmaps,
    plot_per_class_iou_comparison,
)

_LAZY_EDA = {
    "plot_augmentation_preview",
    "plot_class_distribution",
    "plot_sample_overlays",
    "plot_split_balance",
}


def __getattr__(name: str):
    if name in _LAZY_EDA:
        mod = import_module("src.visualization.eda")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "plot_augmentation_preview",
    "plot_class_distribution",
    "plot_sample_overlays",
    "plot_split_balance",
    "build_classified_map_strips",
    "plot_combined_training_curves",
    "plot_confusion_matrices_grid",
    "plot_efficiency_vs_accuracy",
    "plot_overall_metrics_comparison",
    "plot_per_class_heatmaps",
    "plot_per_class_iou_comparison",
]
