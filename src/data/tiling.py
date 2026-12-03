"""Deterministic 512x512 grid tiling for 2448x2448 DeepGlobe imagery."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.taxonomy import rgb_mask_to_id


def compute_grid_coordinates(
    image_size: int = 2448,
    patch_size: int = 512,
    stride: int = 484,
) -> List[int]:
    """Compute 1D patch start offsets covering [0, image_size) with zero padding."""
    if patch_size > image_size:
        raise ValueError(f"patch_size ({patch_size}) cannot exceed image_size ({image_size})")

    coords = list(range(0, image_size - patch_size + 1, stride))
    if coords[-1] + patch_size < image_size:
        coords.append(image_size - patch_size)
    return coords


def tile_dataset(
    splits_df: pd.DataFrame,
    dataset_root: str | Path,
    tiles_out_dir: str | Path,
    patch_size: int = 512,
    stride: int = 484,
    jpeg_quality: int = 95,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Slice 2448x2448 images and RGB masks into 512x512 patches with uint8 ID masks.

    Preserves parent image_id and split in tiles_manifest.csv so splits stay disjoint.
    """
    src_root = Path(dataset_root)
    out_root = Path(tiles_out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    coords_cache: dict[Tuple[int, int], Tuple[List[int], List[int]]] = {}

    for _, row in tqdm(splits_df.iterrows(), total=len(splits_df), desc="Tiling 512x512"):
        image_id = int(row["image_id"])
        split = str(row["split"])
        split_dir = out_root / split
        split_dir.mkdir(parents=True, exist_ok=True)

        sat_src = src_root / str(row["sat_image_path"])
        mask_src = src_root / str(row["mask_path"])

        sat_bgr = None
        mask_id = None

        # Determine expected grid coordinates from first read or cached 2448x2448 shape
        default_key = (2448, 2448)
        if default_key not in coords_cache:
            ys = compute_grid_coordinates(2448, patch_size, stride)
            xs = compute_grid_coordinates(2448, patch_size, stride)
            coords_cache[default_key] = (ys, xs)

        ys_exp, xs_exp = coords_cache[default_key]
        all_exist = not overwrite and all(
            (split_dir / f"{image_id}_r{r}_c{c}_sat.jpg").exists()
            and (split_dir / f"{image_id}_r{r}_c{c}_mask.png").exists()
            for r in range(len(ys_exp))
            for c in range(len(xs_exp))
        )

        if all_exist:
            ys, xs = ys_exp, xs_exp
        else:
            sat_bgr = cv2.imread(str(sat_src), cv2.IMREAD_COLOR)
            if sat_bgr is None:
                raise IOError(f"Unable to read satellite image: {sat_src}")
            mask_bgr = cv2.imread(str(mask_src), cv2.IMREAD_COLOR)
            if mask_bgr is None:
                raise IOError(f"Unable to read mask image: {mask_src}")

            h, w = sat_bgr.shape[:2]
            if mask_bgr.shape[:2] != (h, w):
                raise ValueError(f"Image/mask shape mismatch for {image_id}: {sat_bgr.shape} vs {mask_bgr.shape}")

            mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
            mask_id = rgb_mask_to_id(mask_rgb, strict=True)

            if (h, w) not in coords_cache:
                coords_cache[(h, w)] = (
                    compute_grid_coordinates(h, patch_size, stride),
                    compute_grid_coordinates(w, patch_size, stride),
                )
            ys, xs = coords_cache[(h, w)]

        for r, y0 in enumerate(ys):
            for c, x0 in enumerate(xs):
                sat_rel = f"{split}/{image_id}_r{r}_c{c}_sat.jpg"
                mask_rel = f"{split}/{image_id}_r{r}_c{c}_mask.png"
                sat_dst = out_root / sat_rel
                mask_dst = out_root / mask_rel

                if overwrite or not (sat_dst.exists() and mask_dst.exists()):
                    assert sat_bgr is not None and mask_id is not None
                    sat_patch = sat_bgr[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    mask_patch = mask_id[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    cv2.imwrite(str(sat_dst), sat_patch, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                    cv2.imwrite(str(mask_dst), mask_patch)

                manifest_rows.append(
                    {
                        "patch_id": f"{image_id}_r{r}_c{c}",
                        "image_id": image_id,
                        "split": split,
                        "row": r,
                        "col": c,
                        "y0": y0,
                        "x0": x0,
                        "sat_path": sat_rel,
                        "mask_path": mask_rel,
                    }
                )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(out_root / "tiles_manifest.csv", index=False)
    return manifest_df
