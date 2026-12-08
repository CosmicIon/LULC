"""Publication-quality comparative charts and multi-model classified map builders."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.taxonomy import CLASS_NAMES

# Consistent display order across all figures
DEFAULT_ORDER = [
    "ml_03_svm_nystrom_30feat_seed42",
    "ml_01_rf_30feat_seed42",
    "ml_02_xgb_30feat_seed42",
    "dl_01_fcn_resnet50_seed42",
    "dl_02_unet_resnet50_seed42",
    "dl_03_deeplabv3plus_resnet50_seed42",
    "tr_01_segformer_mitb2_seed42",
    "tr_02_swin_upernet_tiny_seed42",
]

SHORT_NAMES: Dict[str, str] = {
    "ml_03_svm_nystrom_30feat_seed42": "SVM (Nyström)",
    "ml_01_rf_30feat_seed42": "Random Forest",
    "ml_02_xgb_30feat_seed42": "XGBoost-Hist",
    "dl_01_fcn_resnet50_seed42": "FCN-ResNet50",
    "dl_02_unet_resnet50_seed42": "U-Net (ResNet50)",
    "dl_03_deeplabv3plus_resnet50_seed42": "DeepLabV3+ (ResNet50)",
    "tr_01_segformer_mitb2_seed42": "SegFormer (MiT-B2)",
    "tr_02_swin_upernet_tiny_seed42": "Swin-UPerNet (Tiny)",
}


def _short_label(exp_id: str, fallback: str = "") -> str:
    return SHORT_NAMES.get(exp_id, fallback or exp_id)


def _sort_registry(reg_df: pd.DataFrame) -> pd.DataFrame:
    order_map = {eid: idx for idx, eid in enumerate(DEFAULT_ORDER)}
    df = reg_df.copy()
    df["_ord"] = df["exp_id"].map(lambda x: order_map.get(x, 999))
    df = df.sort_values(["_ord", "test_miou_6cls"]).drop(columns=["_ord"]).reset_index(drop=True)
    df["label"] = [
        _short_label(eid, arch) for eid, arch in zip(df["exp_id"], df["architecture"])
    ]
    return df


def _load_all_payloads(outputs_dir: str | Path) -> Dict[str, Dict[str, object]]:
    out = {}
    for p in sorted((Path(outputs_dir) / "experiments").glob("*/test_metrics.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[d["exp_id"]] = d
    return out


def plot_overall_metrics_comparison(
    reg_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot grouped bars for OA, mIoU (6-cls & 5-cls), Macro F1, Precision, and Recall."""
    df = _sort_registry(reg_df)
    metrics = [
        ("test_oa", "Overall Accuracy", "#4c72b0"),
        ("test_miou_6cls", "mIoU (6-Class)", "#dd8452"),
        ("test_miou_5cls", "mIoU (5-Class Synopsis)", "#55a868"),
        ("test_macro_f1_6cls", "Macro F1 / Dice (6-Class)", "#c44e52"),
        ("test_macro_precision_6cls", "Macro Precision (6-Class)", "#8172b3"),
        ("test_macro_recall_6cls", "Macro Recall (6-Class)", "#937860"),
    ]

    x = np.arange(len(df))
    width = 0.13
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=160)

    offsets = np.linspace(-2.5 * width, 2.5 * width, len(metrics))
    for off, (col, title, color) in zip(offsets, metrics):
        vals = df[col].to_numpy(dtype=np.float64)
        bars = ax.bar(x + off, vals, width=width, label=title, color=color, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], rotation=15, ha="right", fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=11)
    ax.set_title("Overall Test Performance Comparison Across All Models (121 Full Tiles)", fontsize=13, fontweight="bold")
    ax.legend(ncol=3, loc="upper left", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_per_class_iou_comparison(
    reg_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot per-class Test IoU across every model for all 6 land-cover classes."""
    df = _sort_registry(reg_df)
    x = np.arange(len(CLASS_NAMES))
    n_models = len(df)
    width = min(0.8 / max(n_models, 1), 0.14)
    palette = plt.cm.tab10(np.linspace(0, 0.9, n_models))

    fig, ax = plt.subplots(figsize=(14, 6.0), dpi=160)
    offsets = np.linspace(-(n_models - 1) * width / 2, (n_models - 1) * width / 2, n_models)

    for idx, (off, (_, row)) in enumerate(zip(offsets, df.iterrows())):
        vals = [float(row[f"iou_{c.lower().replace(' ', '_')}"]) for c in CLASS_NAMES]
        bars = ax.bar(x + off, vals, width=width, label=row["label"], color=palette[idx], edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=11, fontweight="bold")
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Test IoU (Jaccard Index)", fontsize=11)
    ax.set_title("Per-Class Test IoU Comparison Across Models", fontsize=13, fontweight="bold")
    ax.legend(ncol=3, loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_per_class_heatmaps(
    outputs_dir: str | Path,
    reg_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot 3 annotated heatmaps: Per-Class Precision, Recall, and F1/Dice across models."""
    df = _sort_registry(reg_df)
    payloads = _load_all_payloads(outputs_dir)
    labels = df["label"].tolist()
    exp_ids = df["exp_id"].tolist()

    mats = {}
    for metric_key, title in [
        ("per_class_precision", "Per-Class Precision"),
        ("per_class_recall", "Per-Class Recall"),
        ("per_class_f1", "Per-Class F1-Score / Dice"),
    ]:
        arr = np.zeros((len(exp_ids), len(CLASS_NAMES) + 1), dtype=np.float64)
        for r_i, eid in enumerate(exp_ids):
            tm = payloads[eid]["test_metrics"]
            for c_i, cname in enumerate(CLASS_NAMES):
                arr[r_i, c_i] = float(tm[metric_key][cname])
            arr[r_i, -1] = float(np.mean(arr[r_i, :-1]))
        mats[title] = arr

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 11.5), dpi=160)
    col_labels = CLASS_NAMES + ["Macro Avg"]
    for ax, (title, arr) in zip(axes, mats.items()):
        sns.heatmap(
            arr,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            vmin=0.15,
            vmax=0.96,
            xticklabels=col_labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_yticklabels(labels, rotation=0, fontsize=9.5)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_combined_training_curves(
    outputs_dir: str | Path,
    reg_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> Optional[plt.Figure]:
    """Plot combined Train Loss, Val Loss, and Val mIoU curves across all DL/Transformer runs."""
    df = _sort_registry(reg_df)
    curves: List[tuple[str, pd.DataFrame]] = []
    for _, row in df.iterrows():
        hp = Path(outputs_dir) / "experiments" / row["exp_id"] / "history.csv"
        if hp.exists():
            curves.append((row["label"], pd.read_csv(hp)))

    if not curves:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    for label, hdf in curves:
        axes[0].plot(hdf["epoch"], hdf["train_loss"], marker=".", ms=4, label=label)
        axes[1].plot(hdf["epoch"], hdf["val_loss"], marker=".", ms=4, label=label)
        axes[2].plot(hdf["epoch"], hdf["val_miou_6cls"], marker=".", ms=4, label=label)

    axes[0].set_title("Training Loss (CE + Dice)")
    axes[1].set_title("Validation Loss (CE + Dice)")
    axes[2].set_title("Validation mIoU (6-Class)")
    for ax, ylabel in zip(axes, ["Train Loss", "Val Loss", "Val mIoU"]):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.35)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_confusion_matrices_grid(
    outputs_dir: str | Path,
    reg_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Render a grid of row-normalized (%) test confusion matrices across all models."""
    df = _sort_registry(reg_df)
    n = len(df)
    ncols = 3 if n >= 5 else min(n, 2)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.9 * nrows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()
    short_cls = ["Urb", "Agr", "Rng", "For", "Wat", "Bar"]

    for idx, (_, row) in enumerate(df.iterrows()):
        cm_path = Path(outputs_dir) / "experiments" / row["exp_id"] / "confusion_matrix.npy"
        cm = np.load(cm_path).astype(np.float64)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0) * 100.0

        sns.heatmap(
            cm_pct,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            cbar=False,
            xticklabels=short_cls,
            yticklabels=short_cls,
            ax=axes_flat[idx],
        )
        axes_flat[idx].set_title(f"{row['label']} (mIoU={row['test_miou_6cls']:.3f})", fontsize=10.5, fontweight="bold")
        axes_flat[idx].set_xlabel("Predicted")
        axes_flat[idx].set_ylabel("True")

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    plt.suptitle("Normalized Test Confusion Matrices (%) Across All Models", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_efficiency_vs_accuracy(
    reg_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot Test mIoU vs Inference Speed (s/tile) and Model Checkpoint Size (MB)."""
    df = _sort_registry(reg_df)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    group_colors = {
        "A_Traditional_ML": "#d95f02",
        "B_Deep_Learning_CNN": "#1b9e77",
        "C_Transformer": "#7570b3",
    }

    for grp, gdf in df.groupby("group"):
        col = group_colors.get(grp, "#333333")
        axes[0].scatter(gdf["infer_sec_per_tile"], gdf["test_miou_6cls"], s=130, color=col, label=grp, edgecolors="black")
        axes[1].scatter(gdf["model_size_mb"], gdf["test_miou_6cls"], s=130, color=col, label=grp, edgecolors="black")

    label_offsets = {
        "dl_03_deeplabv3plus_resnet50_seed42": (8, 5),
        "dl_02_unet_resnet50_seed42": (-35, -16),
        "dl_01_fcn_resnet50_seed42": (8, -2),
        "ml_02_xgb_30feat_seed42": (8, 4),
        "ml_01_rf_30feat_seed42": (-28, 9),
        "ml_03_svm_nystrom_30feat_seed42": (8, -6),
        "tr_01_segformer_mitb2_seed42": (8, 7),
        "tr_02_swin_upernet_tiny_seed42": (-15, 10),
    }

    for _, row in df.iterrows():
        off_l = label_offsets.get(row["exp_id"], (6, 4))
        off_r = (-75, -16) if row["exp_id"] == "dl_01_fcn_resnet50_seed42" else (
            (-85, 6) if row["exp_id"] == "dl_02_unet_resnet50_seed42" else (6, 6) if row["exp_id"] == "dl_03_deeplabv3plus_resnet50_seed42" else off_l
        )
        axes[0].annotate(
            row["label"],
            (row["infer_sec_per_tile"], row["test_miou_6cls"]),
            textcoords="offset points",
            xytext=off_l,
            fontsize=8.5,
        )
        axes[1].annotate(
            row["label"],
            (row["model_size_mb"], row["test_miou_6cls"]),
            textcoords="offset points",
            xytext=off_r,
            fontsize=8.5,
        )

    axes[0].set_xscale("log")
    axes[0].set_xlim(left=max(0.4, float(df["infer_sec_per_tile"].min()) * 0.7), right=float(df["infer_sec_per_tile"].max()) * 1.6)
    axes[0].set_ylim(bottom=0.25, top=max(0.82, float(df["test_miou_6cls"].max()) + 0.06))
    axes[0].set_xlabel("Inference Time per 2448×2448 Tile (sec, log scale) ← Faster")
    axes[0].set_ylabel("Test mIoU (6-Class) ↑ Better")
    axes[0].set_title("Accuracy vs. Inference Latency Trade-Off")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower left")

    axes[1].set_xlim(left=-8, right=float(df["model_size_mb"].max()) + 22)
    axes[1].set_ylim(bottom=0.25, top=max(0.82, float(df["test_miou_6cls"].max()) + 0.06))
    axes[1].set_xlabel("Model Checkpoint Size (MB)")
    axes[1].set_ylabel("Test mIoU (6-Class) ↑ Better")
    axes[1].set_title("Accuracy vs. Model Size Trade-Off")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def build_classified_map_strips(
    outputs_dir: str | Path,
    reg_df: pd.DataFrame,
    tile_ids: Sequence[int],
    out_dir: str | Path,
) -> List[Path]:
    """Stack each model's 4-panel classified map PNG cleanly per test tile for side-by-side review."""
    df = _sort_registry(reg_df)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    for tid in tile_ids:
        panels: List[np.ndarray] = []
        for _, row in df.iterrows():
            img_p = Path(outputs_dir) / "experiments" / row["exp_id"] / "sample_predictions" / f"tile_{tid}.png"
            if not img_p.exists():
                continue
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue

            # Add clean white left banner with model name and score
            banner_w = 430
            h, w = bgr.shape[:2]
            canvas = np.full((h, w + banner_w, 3), 255, dtype=np.uint8)
            canvas[:, banner_w:] = bgr
            cv2.putText(
                canvas,
                row["label"],
                (18, h // 2 - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"mIoU(6): {row['test_miou_6cls']:.3f} | OA: {row['test_oa']*100:.1f}%",
                (18, h // 2 + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (60, 60, 60),
                2,
                cv2.LINE_AA,
            )
            panels.append(canvas)

        if not panels:
            continue

        # Normalize widths in case any plot differed by a few pixels
        target_w = max(p.shape[1] for p in panels)
        padded = []
        for p in panels:
            if p.shape[1] < target_w:
                pad = np.full((p.shape[0], target_w - p.shape[1], 3), 255, dtype=np.uint8)
                p = np.hstack([p, pad])
            padded.append(p)
            padded.append(np.full((12, target_w, 3), 230, dtype=np.uint8))

        combined = np.vstack(padded[:-1])
        out_path = out_root / f"classified_maps_comparison_tile_{tid}.png"
        cv2.imwrite(str(out_path), combined)
        saved_paths.append(out_path)

    return saved_paths
