"""Stratified tile-level dataset splitting to guarantee zero spatial leakage."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from src.data.taxonomy import (
    CLASS_NAMES,
    NUM_CLASSES,
    compute_class_pixel_counts,
    rgb_mask_to_id,
)


def scan_labeled_metadata(dataset_root: str | Path) -> pd.DataFrame:
    """Read metadata.csv, keep labeled rows with existing image/mask pairs, and validate paths."""
    root = Path(dataset_root)
    meta_path = root / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.csv not found under {root}")

    df = pd.read_csv(meta_path)
    labeled = df[df["split"] == "train"].copy().reset_index(drop=True)
    if labeled.empty:
        raise ValueError("No labeled 'train' rows found in metadata.csv")

    missing = []
    for _, row in labeled.iterrows():
        sat_p = root / str(row["sat_image_path"])
        mask_p = root / str(row["mask_path"])
        if not sat_p.exists() or not mask_p.exists():
            missing.append((row["image_id"], str(sat_p), str(mask_p)))

    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} image/mask files, first: {missing[0]}")

    return labeled[["image_id", "sat_image_path", "mask_path"]].sort_values("image_id").reset_index(drop=True)


def _scan_single_mask(
    row_tuple: Tuple[int, str, str],
    root: Path,
    minority_threshold: float,
) -> Dict[str, object]:
    image_id, sat_rel, mask_rel = row_tuple
    mask_path = root / mask_rel
    bgr = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Failed to read mask image: {mask_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask_id = rgb_mask_to_id(rgb, strict=True)
    counts = compute_class_pixel_counts(mask_id)

    valid_counts = counts[:NUM_CLASSES]
    valid_total = int(valid_counts.sum())
    unknown_cnt = int(counts[NUM_CLASSES])
    fracs = valid_counts / max(valid_total, 1)

    dominant_cls = int(np.argmax(valid_counts))
    has_water = int(fracs[4] >= minority_threshold)   # class 4: Water
    has_forest = int(fracs[3] >= minority_threshold)  # class 3: Forest
    stratum = f"d{dominant_cls}_w{has_water}_f{has_forest}"

    rec: Dict[str, object] = {
        "image_id": int(image_id),
        "sat_image_path": sat_rel,
        "mask_path": mask_rel,
        "dominant_class": dominant_cls,
        "dominant_name": CLASS_NAMES[dominant_cls],
        "has_water": has_water,
        "has_forest": has_forest,
        "stratum_raw": stratum,
        "valid_pixels": valid_total,
        "unknown_pixels": unknown_cnt,
    }
    for cid, cname in enumerate(CLASS_NAMES):
        slug = cname.lower().replace(" ", "_")
        rec[f"px_{slug}"] = int(valid_counts[cid])
        rec[f"frac_{slug}"] = float(fracs[cid])
    return rec


def _merge_small_strata(series: pd.Series, min_count: int) -> pd.Series:
    """Guarantee every stratum has at least `min_count` members for StratifiedShuffleSplit."""
    s = series.copy()
    counts = s.value_counts()
    small = counts[counts < min_count].index
    if len(small) == 0:
        return s

    s = s.where(~s.isin(small), "rare")
    rare_cnt = int((s == "rare").sum())
    if 0 < rare_cnt < min_count:
        non_rare_counts = s[s != "rare"].value_counts()
        if len(non_rare_counts) > 0:
            s = s.replace("rare", non_rare_counts.index[0])
    return s


def compute_image_class_stats(
    labeled_df: pd.DataFrame,
    dataset_root: str | Path,
    minority_threshold: float = 0.005,
    max_workers: int = 4,
) -> pd.DataFrame:
    """Compute per-tile class pixel counts and composite stratification key."""
    root = Path(dataset_root)
    tasks = [
        (int(r["image_id"]), str(r["sat_image_path"]), str(r["mask_path"]))
        for _, r in labeled_df.iterrows()
    ]

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        records = list(
            tqdm(
                pool.map(lambda t: _scan_single_mask(t, root, minority_threshold), tasks),
                total=len(tasks),
                desc="Scanning masks",
            )
        )

    stats_df = pd.DataFrame(records).sort_values("image_id").reset_index(drop=True)

    # Collapse rare strata (< 4 tiles) into dominant class, then guarantee min_count >= 4
    stratum_counts = stats_df["stratum_raw"].value_counts()
    collapsed = stats_df["stratum_raw"].where(
        stats_df["stratum_raw"].map(stratum_counts) >= 4,
        "d" + stats_df["dominant_class"].astype(str),
    )
    stats_df["stratum"] = _merge_small_strata(collapsed, min_count=4)
    return stats_df


def create_stratified_splits(
    dataset_root: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    minority_threshold: float = 0.005,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Partition labeled tiles into disjoint train/val/test splits at the image_id level."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    labeled_df = scan_labeled_metadata(dataset_root)
    stats_df = compute_image_class_stats(
        labeled_df, dataset_root=dataset_root, minority_threshold=minority_threshold
    )

    # Stage 1: train vs (val + test)
    holdout_ratio = val_ratio + test_ratio
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(sss1.split(stats_df, stats_df["stratum"]))

    # Stage 2: split holdout into val vs test
    holdout_df = stats_df.iloc[holdout_idx].copy()
    holdout_strata_safe = _merge_small_strata(holdout_df["stratum"], min_count=2)

    test_frac_of_holdout = test_ratio / holdout_ratio
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac_of_holdout, random_state=seed)
    val_rel_idx, test_rel_idx = next(sss2.split(holdout_df, holdout_strata_safe))

    val_idx = holdout_df.index[val_rel_idx].to_numpy()
    test_idx = holdout_df.index[test_rel_idx].to_numpy()

    stats_df["split"] = "unassigned"
    stats_df.loc[train_idx, "split"] = "train"
    stats_df.loc[val_idx, "split"] = "val"
    stats_df.loc[test_idx, "split"] = "test"

    if (stats_df["split"] == "unassigned").any():
        raise RuntimeError("Some tiles were not assigned to a split.")

    summary = summarize_splits(stats_df, seed=seed)
    return stats_df, summary


def summarize_splits(splits_df: pd.DataFrame, seed: int = 42) -> Dict[str, object]:
    """Compute tile counts and exact pixel percentages per class across splits."""
    px_cols = [f"px_{c.lower().replace(' ', '_')}" for c in CLASS_NAMES]
    summary: Dict[str, object] = {
        "seed": seed,
        "total_labeled_tiles": int(len(splits_df)),
        "splits": {},
        "max_class_share_drift_pct": 0.0,
    }

    overall_px = splits_df[px_cols].sum().to_numpy(dtype=np.float64)
    overall_pct = 100.0 * overall_px / overall_px.sum()
    summary["overall_class_share_pct"] = {
        CLASS_NAMES[i]: round(float(overall_pct[i]), 4) for i in range(NUM_CLASSES)
    }

    max_drift = 0.0
    for sp in ["train", "val", "test"]:
        sub = splits_df[splits_df["split"] == sp]
        sp_px = sub[px_cols].sum().to_numpy(dtype=np.float64)
        sp_pct = 100.0 * sp_px / max(sp_px.sum(), 1.0)
        drift = float(np.max(np.abs(sp_pct - overall_pct)))
        max_drift = max(max_drift, drift)
        summary["splits"][sp] = {
            "num_tiles": int(len(sub)),
            "valid_pixels": int(sp_px.sum()),
            "unknown_pixels": int(sub["unknown_pixels"].sum()),
            "class_pixel_counts": {CLASS_NAMES[i]: int(sp_px[i]) for i in range(NUM_CLASSES)},
            "class_share_pct": {CLASS_NAMES[i]: round(float(sp_pct[i]), 4) for i in range(NUM_CLASSES)},
        }

    summary["max_class_share_drift_pct"] = round(max_drift, 4)
    return summary


def save_splits(
    splits_df: pd.DataFrame,
    summary: Dict[str, object],
    splits_csv_path: str | Path,
    summary_json_path: str | Path,
) -> None:
    """Save deterministic split manifest CSV and summary JSON."""
    csv_p = Path(splits_csv_path)
    json_p = Path(summary_json_path)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    json_p.parent.mkdir(parents=True, exist_ok=True)

    splits_df.to_csv(csv_p, index=False)
    with json_p.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def load_splits(splits_csv_path: str | Path) -> pd.DataFrame:
    """Load split manifest CSV."""
    path = Path(splits_csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Split manifest not found: {path}")
    return pd.read_csv(path)
