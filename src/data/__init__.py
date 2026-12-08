"""Data loading, taxonomy mapping, splitting, tiling, and validation modules."""

from importlib import import_module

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

_LAZY_EXPORTS = {
    "create_stratified_splits": "src.data.splits",
    "load_splits": "src.data.splits",
    "save_splits": "src.data.splits",
    "compute_grid_coordinates": "src.data.tiling",
    "tile_dataset": "src.data.tiling",
    "get_eval_transforms": "src.data.transforms",
    "get_train_transforms": "src.data.transforms",
    "get_vis_transforms": "src.data.transforms",
    "DeepGlobeFullImageDataset": "src.data.dataset",
    "DeepGlobeTileDataset": "src.data.dataset",
    "build_dataloaders": "src.data.dataset",
    "validate_batch": "src.data.validation",
    "validate_mask_values": "src.data.validation",
    "validate_splits_no_leakage": "src.data.validation",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod = import_module(_LAZY_EXPORTS[name])
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
    *_LAZY_EXPORTS.keys(),
]
