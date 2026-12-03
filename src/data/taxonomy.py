"""Canonical Option-B class taxonomy, RGB<->ID conversion, and class weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

NUM_CLASSES = 6
IGNORE_INDEX = 255

CLASS_NAMES: List[str] = [
    "Urban",
    "Agriculture",
    "Rangeland",
    "Forest",
    "Water",
    "Barren Land",
]

ORIGINAL_NAMES: List[str] = [
    "urban_land",
    "agriculture_land",
    "rangeland",
    "forest_land",
    "water",
    "barren_land",
]

# Synopsis 5-class subset indices within canonical 0..5 taxonomy
SYNOPSIS_CLASS_INDICES: List[int] = [0, 1, 3, 4, 5]
SYNOPSIS_CLASS_NAMES: List[str] = [CLASS_NAMES[i] for i in SYNOPSIS_CLASS_INDICES]

# Canonical ID -> RGB color palette (matches DeepGlobe class_dict.csv)
ID_TO_RGB: Dict[int, Tuple[int, int, int]] = {
    0: (0, 255, 255),      # urban_land -> Urban
    1: (255, 255, 0),      # agriculture_land -> Agriculture
    2: (255, 0, 255),      # rangeland -> Rangeland
    3: (0, 255, 0),        # forest_land -> Forest
    4: (0, 0, 255),        # water -> Water
    5: (255, 255, 255),    # barren_land -> Barren Land
    IGNORE_INDEX: (0, 0, 0),  # unknown -> ignore_index
}

# Precomputed bit-packed lookup table for O(H*W) vectorized RGB->ID mapping
_PACKED_TO_ID: Dict[int, int] = {
    (r << 16) | (g << 8) | b: cls_id for cls_id, (r, g, b) in ID_TO_RGB.items()
}

# Lookup array of shape (256, 3) for O(H*W) ID->RGB rendering
_RGB_LUT = np.zeros((256, 3), dtype=np.uint8)
for _cid, _rgb in ID_TO_RGB.items():
    _RGB_LUT[_cid] = _rgb


def rgb_mask_to_id(mask_rgb: np.ndarray, strict: bool = True) -> np.ndarray:
    """Convert an (H, W, 3) uint8 RGB DeepGlobe mask to (H, W) uint8 canonical IDs.

    Canonical IDs are 0..5 for the six valid land-cover classes and 255 for unknown.
    Raises ValueError if any pixel has an unmapped RGB color when strict=True.
    """
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] != 3:
        raise ValueError(f"Expected mask shape (H, W, 3), got {mask_rgb.shape}")

    rgb = mask_rgb.astype(np.uint32, copy=False)
    packed = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]

    out = np.full(packed.shape, IGNORE_INDEX, dtype=np.uint8)
    matched = np.zeros(packed.shape, dtype=bool)
    for key, cls_id in _PACKED_TO_ID.items():
        m = packed == key
        if np.any(m):
            out[m] = cls_id
            matched |= m

    if strict and not np.all(matched):
        bad_vals = np.unique(packed[~matched])
        bad_rgbs = [((v >> 16) & 255, (v >> 8) & 255, v & 255) for v in bad_vals[:5]]
        raise ValueError(f"Found unmapped RGB colors in mask: {bad_rgbs}")

    return out


def id_mask_to_rgb(mask_id: np.ndarray) -> np.ndarray:
    """Convert an (H, W) integer mask (values 0..5, 255) into an (H, W, 3) uint8 RGB image."""
    if mask_id.ndim != 2:
        raise ValueError(f"Expected 2D mask (H, W), got {mask_id.shape}")
    return _RGB_LUT[mask_id.astype(np.uint8, copy=False)]


def compute_class_pixel_counts(mask_id: np.ndarray) -> np.ndarray:
    """Return pixel counts of length 7: [cls0..cls5, unknown(255)]."""
    counts = np.zeros(NUM_CLASSES + 1, dtype=np.int64)
    vals, cnts = np.unique(mask_id, return_counts=True)
    for v, c in zip(vals, cnts):
        if 0 <= int(v) < NUM_CLASSES:
            counts[int(v)] = int(c)
        elif int(v) == IGNORE_INDEX:
            counts[NUM_CLASSES] = int(c)
        else:
            raise ValueError(f"Unexpected mask class ID: {v}")
    return counts


def compute_train_class_weights(
    pixel_counts_per_class: Iterable[int],
    method: str = "inverse_sqrt",
    eps: float = 1e-6,
    min_weight: float = 0.3,
    max_weight: float = 3.0,
) -> Dict[str, object]:
    """Compute normalized class weights strictly from training-split pixel counts."""
    counts = np.asarray(list(pixel_counts_per_class), dtype=np.float64)
    if counts.shape != (NUM_CLASSES,):
        raise ValueError(f"Expected {NUM_CLASSES} class counts, got {counts.shape}")

    total = counts.sum()
    if total <= 0:
        raise ValueError("Training pixel count sum must be positive.")

    freqs = counts / total
    if method == "inverse_sqrt":
        raw = 1.0 / np.sqrt(freqs + eps)
    elif method == "inverse":
        raw = 1.0 / (freqs + eps)
    elif method == "uniform":
        raw = np.ones(NUM_CLASSES, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported weighting method: {method}")

    clipped = np.clip(raw / raw.mean(), min_weight, max_weight)
    normalized = clipped / clipped.mean()

    return {
        "method": method,
        "train_pixel_counts": {CLASS_NAMES[i]: int(counts[i]) for i in range(NUM_CLASSES)},
        "train_pixel_fractions": {CLASS_NAMES[i]: float(freqs[i]) for i in range(NUM_CLASSES)},
        "weights": [float(w) for w in normalized],
        "weights_by_class": {CLASS_NAMES[i]: float(normalized[i]) for i in range(NUM_CLASSES)},
    }


def save_class_weights(weights_dict: Dict[str, object], out_path: str | Path) -> None:
    """Persist computed training class weights to JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(weights_dict, f, indent=2)
