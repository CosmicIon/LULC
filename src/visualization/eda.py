"""Exploratory Data Analysis (EDA) visualization helpers for DeepGlobe LULC."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.taxonomy import CLASS_NAMES, ID_TO_RGB, IGNORE_INDEX, id_mask_to_rgb, rgb_mask_to_id
from src.data.transforms import get_vis_transforms


def _class_legend_handles(include_unknown: bool = True) -> List[mpatches.Patch]:
    handles = []
    for cid, cname in enumerate(CLASS_NAMES):
        rgb = np.array(ID_TO_RGB[cid]) / 255.0
        handles.append(mpatches.Patch(color=rgb, label=f"{cid}: {cname}"))
    if include_unknown:
        handles.append(mpatches.Patch(color=(0.0, 0.0, 0.0), label="255: Unknown (Ignore)"))
    return handles


def plot_class_distribution(
    splits_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot overall pixel distribution across all 6 valid classes + Unknown."""
    px_cols = [f"px_{c.lower().replace(' ', '_')}" for c in CLASS_NAMES]
    counts = [int(splits_df[col].sum()) for col in px_cols] + [int(splits_df["unknown_pixels"].sum())]
    labels = CLASS_NAMES + ["Unknown (Ignore)"]
    colors = [np.array(ID_TO_RGB[i]) / 255.0 for i in range(len(CLASS_NAMES))] + [(0.2, 0.2, 0.2)]

    total = sum(counts)
    pcts = [100.0 * c / total for c in counts]

    order = np.argsort(pcts)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    bars = ax.barh(
        [labels[i] for i in order],
        [pcts[i] for i in order],
        color=[colors[i] for i in order],
        edgecolor="black",
        linewidth=0.7,
    )
    for bar, idx in zip(bars, order):
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{pcts[idx]:.2f}% ({counts[idx]/1e6:.1f}M px)",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, max(pcts) * 1.28)
    ax.set_xlabel("Pixel Share (%)")
    ax.set_title("DeepGlobe Pixel-Level Class Distribution (803 Labeled Tiles)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_split_balance(
    summary: Dict[str, object],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot per-class pixel percentage across Train, Val, and Test splits."""
    splits_info = summary["splits"]
    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
    for offset, (sp, color) in zip([-width, 0.0, width], [("train", "#2b5c8f"), ("val", "#e69f00"), ("test", "#009e73")]):
        vals = [splits_info[sp]["class_share_pct"][cname] for cname in CLASS_NAMES]
        ax.bar(x + offset, vals, width=width, label=f"{sp.title()} ({splits_info[sp]['num_tiles']} tiles)", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=15)
    ax.set_ylabel("Valid Pixel Share (%)")
    ax.set_title(
        f"Stratified Split Class Balance (Max Drift: {summary['max_class_share_drift_pct']:.2f}%)"
    )
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_sample_overlays(
    splits_df: pd.DataFrame,
    dataset_root: str | Path,
    n_samples: int = 4,
    seed: int = 42,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Display raw RGB satellite tiles alongside ground-truth masks and blended overlays."""
    sample_df = splits_df.sample(n=min(n_samples, len(splits_df)), random_state=seed)
    root = Path(dataset_root)

    fig, axes = plt.subplots(len(sample_df), 3, figsize=(13, 4.0 * len(sample_df)), dpi=140)
    if len(sample_df) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (_, row) in enumerate(sample_df.iterrows()):
        sat = cv2.cvtColor(cv2.imread(str(root / row["sat_image_path"])), cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(cv2.imread(str(root / row["mask_path"])), cv2.COLOR_BGR2RGB)
        # Downsample for fast figure rendering without altering source files
        sat_vis = cv2.resize(sat, (512, 512), interpolation=cv2.INTER_AREA)
        mask_id = rgb_mask_to_id(cv2.resize(mask_rgb, (512, 512), interpolation=cv2.INTER_NEAREST), strict=False)
        mask_vis = id_mask_to_rgb(mask_id)
        blend = cv2.addWeighted(sat_vis, 0.55, mask_vis, 0.45, 0)

        axes[row_idx, 0].imshow(sat_vis)
        axes[row_idx, 0].set_title(f"ID {row['image_id']} ({row['split']}) - Satellite")
        axes[row_idx, 1].imshow(mask_vis)
        axes[row_idx, 1].set_title(f"Ground Truth (Dom: {row['dominant_name']})")
        axes[row_idx, 2].imshow(blend)
        axes[row_idx, 2].set_title("Overlay")
        for col_idx in range(3):
            axes[row_idx, col_idx].axis("off")

    fig.legend(
        handles=_class_legend_handles(),
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, -0.02),
    )
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_augmentation_preview(
    tiles_manifest_df: pd.DataFrame,
    tiles_root: str | Path,
    patch_idx: int = 0,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Visualize one 512x512 training patch and three stochastic augmented views."""
    train_tiles = tiles_manifest_df[tiles_manifest_df["split"] == "train"].reset_index(drop=True)
    row = train_tiles.iloc[patch_idx]
    root = Path(tiles_root)

    sat = cv2.cvtColor(cv2.imread(str(root / row["sat_path"])), cv2.COLOR_BGR2RGB)
    mask_id = cv2.imread(str(root / row["mask_path"]), cv2.IMREAD_UNCHANGED)
    aug = get_vis_transforms()

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), dpi=140)
    axes[0, 0].imshow(sat)
    axes[0, 0].set_title(f"Original {row['patch_id']}")
    axes[1, 0].imshow(id_mask_to_rgb(mask_id))
    axes[1, 0].set_title("Original Mask")

    for k in range(1, 4):
        out = aug(image=sat, mask=mask_id)
        axes[0, k].imshow(out["image"])
        axes[0, k].set_title(f"Augmented View {k}")
        axes[1, k].imshow(id_mask_to_rgb(out["mask"]))
        axes[1, k].set_title(f"Aligned Mask {k}")

    for ax in axes.ravel():
        ax.axis("off")

    fig.legend(
        handles=_class_legend_handles(),
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, -0.03),
    )
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
