"""Dataset integrity, leakage prevention, tensor shape, and mask domain validators."""

from __future__ import annotations

from typing import Optional, Set

import numpy as np
import pandas as pd
import torch

from src.data.taxonomy import IGNORE_INDEX, NUM_CLASSES

VALID_MASK_VALUES: Set[int] = set(range(NUM_CLASSES)) | {IGNORE_INDEX}


def validate_splits_no_leakage(
    splits_df: pd.DataFrame,
    tiles_df: Optional[pd.DataFrame] = None,
) -> None:
    """Assert zero image_id overlap across train, val, and test splits."""
    required_splits = {"train", "val", "test"}
    found_splits = set(splits_df["split"].unique())
    if not required_splits.issubset(found_splits):
        raise ValueError(f"Expected splits {required_splits}, found {found_splits}")

    split_ids = {
        sp: set(splits_df.loc[splits_df["split"] == sp, "image_id"].astype(int).tolist())
        for sp in required_splits
    }

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = split_ids[a] & split_ids[b]
        if overlap:
            raise AssertionError(f"Data leakage detected between {a} and {b}: {sorted(overlap)[:5]}")

    if tiles_df is not None:
        for sp in required_splits:
            tile_ids = set(tiles_df.loc[tiles_df["split"] == sp, "image_id"].astype(int).tolist())
            if tile_ids != split_ids[sp]:
                raise AssertionError(
                    f"Tile manifest image_ids mismatch splits_df for '{sp}': "
                    f"{len(tile_ids)} vs {len(split_ids[sp])}"
                )


def validate_mask_values(mask: torch.Tensor | np.ndarray) -> None:
    """Assert mask only contains canonical IDs 0..5 and IGNORE_INDEX (255)."""
    arr = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    uniq = set(int(v) for v in np.unique(arr))
    invalid = uniq - VALID_MASK_VALUES
    if invalid:
        raise ValueError(f"Invalid mask label IDs found: {sorted(invalid)} (allowed: {sorted(VALID_MASK_VALUES)})")


def validate_batch(
    images: torch.Tensor,
    masks: torch.Tensor,
    expected_size: int = 512,
) -> None:
    """Validate batch tensor shapes, dtypes, finite values, and mask label domain."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected images shape (B, 3, H, W), got {tuple(images.shape)}")
    if masks.ndim != 3:
        raise ValueError(f"Expected masks shape (B, H, W), got {tuple(masks.shape)}")
    if images.shape[0] != masks.shape[0] or images.shape[2:] != masks.shape[1:]:
        raise ValueError(f"Image/mask batch dimension mismatch: {tuple(images.shape)} vs {tuple(masks.shape)}")
    if images.shape[2] != expected_size or images.shape[3] != expected_size:
        raise ValueError(f"Expected spatial size {expected_size}x{expected_size}, got {tuple(images.shape[2:])}")
    if not torch.isfinite(images).all():
        raise ValueError("Non-finite values detected in image tensor batch.")
    if masks.dtype != torch.long:
        raise TypeError(f"Expected mask dtype torch.long, got {masks.dtype}")

    validate_mask_values(masks)
