"""Data loading, taxonomy mapping, splitting, tiling, and validation modules."""

from src.data.taxonomy import (
    CLASS_NAMES,
    IGNORE_INDEX,
    NUM_CLASSES,
    ORIGINAL_NAMES,
    SYNOPSIS_CLASS_INDICES,
    SYNOPSIS_CLASS_NAMES,
    compute_class_pixel_counts,
    compute_train_class_weights,
    id_mask_to_rgb,
    rgb_mask_to_id,
)
from src.data.splits import create_stratified_splits, load_splits, save_splits
from src.data.tiling import compute_grid_coordinates, tile_dataset
from src.data.transforms import get_eval_transforms, get_train_transforms, get_vis_transforms
from src.data.dataset import DeepGlobeFullImageDataset, DeepGlobeTileDataset, build_dataloaders
from src.data.validation import validate_batch, validate_mask_values, validate_splits_no_leakage

__all__ = [
    "CLASS_NAMES",
    "IGNORE_INDEX",
    "NUM_CLASSES",
    "ORIGINAL_NAMES",
    "SYNOPSIS_CLASS_INDICES",
    "SYNOPSIS_CLASS_NAMES",
    "compute_class_pixel_counts",
    "compute_train_class_weights",
    "id_mask_to_rgb",
    "rgb_mask_to_id",
    "create_stratified_splits",
    "load_splits",
    "save_splits",
    "compute_grid_coordinates",
    "tile_dataset",
    "get_eval_transforms",
    "get_train_transforms",
    "get_vis_transforms",
    "DeepGlobeFullImageDataset",
    "DeepGlobeTileDataset",
    "build_dataloaders",
    "validate_batch",
    "validate_mask_values",
    "validate_splits_no_leakage",
]
