"""PyTorch Datasets and DataLoader builders for tiled training & full-image evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.taxonomy import rgb_mask_to_id
from src.data.transforms import get_eval_transforms, get_train_transforms


class DeepGlobeTileDataset(Dataset):
    """Dataset over pre-tiled 512x512 satellite JPGs and uint8 canonical ID PNG masks."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        tiles_root: str | Path,
        transform: Optional[Callable] = None,
    ) -> None:
        self.df = manifest_df.reset_index(drop=True)
        self.tiles_root = Path(tiles_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray]:
        row = self.df.iloc[idx]
        sat_path = self.tiles_root / str(row["sat_path"])
        mask_path = self.tiles_root / str(row["mask_path"])

        bgr = cv2.imread(str(sat_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"Failed to read tile image: {sat_path}")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise IOError(f"Failed to read tile mask: {mask_path}")
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        if isinstance(mask, torch.Tensor):
            mask = mask.long()
        return image, mask


class DeepGlobeFullImageDataset(Dataset):
    """Dataset over full 2448x2448 tiles for sliding-window validation/test evaluation."""

    def __init__(
        self,
        splits_df: pd.DataFrame,
        dataset_root: str | Path,
        transform: Optional[Callable] = None,
    ) -> None:
        self.df = splits_df.reset_index(drop=True)
        self.dataset_root = Path(dataset_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        sat_path = self.dataset_root / str(row["sat_image_path"])
        mask_path = self.dataset_root / str(row["mask_path"])

        bgr = cv2.imread(str(sat_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"Failed to read satellite image: {sat_path}")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        mask_bgr = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
        if mask_bgr is None:
            raise IOError(f"Failed to read mask image: {mask_path}")
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        mask_id = rgb_mask_to_id(mask_rgb, strict=True)

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask_id)
            image = transformed["image"]
            mask_id = transformed["mask"]

        if isinstance(mask_id, torch.Tensor):
            mask_id = mask_id.long()

        return {
            "image_id": int(row["image_id"]),
            "image": image,
            "mask": mask_id,
        }


def build_dataloaders(
    tiles_manifest_csv: str | Path,
    tiles_root: str | Path,
    batch_size: int = 8,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> Dict[str, DataLoader]:
    """Create train, val, and test DataLoaders from tiles_manifest.csv."""
    manifest = pd.read_csv(tiles_manifest_csv)
    train_df = manifest[manifest["split"] == "train"]
    val_df = manifest[manifest["split"] == "val"]
    test_df = manifest[manifest["split"] == "test"]

    train_ds = DeepGlobeTileDataset(train_df, tiles_root=tiles_root, transform=get_train_transforms())
    val_ds = DeepGlobeTileDataset(val_df, tiles_root=tiles_root, transform=get_eval_transforms())
    test_ds = DeepGlobeTileDataset(test_df, tiles_root=tiles_root, transform=get_eval_transforms())

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": (num_workers > 0),
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            **loader_kwargs,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        ),
    }
