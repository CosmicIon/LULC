"""Centralized experiment tracking, artifact saving, and qualitative visualization."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.taxonomy import CLASS_NAMES, ID_TO_RGB, IGNORE_INDEX, id_mask_to_rgb
from src.evaluation.metrics import plot_confusion_matrix


def _get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


class ExperimentTracker:
    """Manages per-experiment directories and updates experiment_registry.csv."""

    def __init__(
        self,
        outputs_dir: str | Path,
        exp_id: str,
        group: str,
        architecture: str,
        backbone: str,
        seed: int = 42,
    ) -> None:
        self.outputs_dir = Path(outputs_dir)
        self.exp_id = exp_id
        self.group = group
        self.architecture = architecture
        self.backbone = backbone
        self.seed = seed

        self.exp_dir = self.outputs_dir / "experiments" / exp_id
        self.ckpt_dir = self.exp_dir / "checkpoints"
        self.pred_dir = self.exp_dir / "sample_predictions"
        self.registry_csv = self.outputs_dir / "metrics" / "experiment_registry.csv"

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.pred_dir.mkdir(parents=True, exist_ok=True)
        self.registry_csv.parent.mkdir(parents=True, exist_ok=True)

    def save_config(self, config: Dict[str, Any]) -> None:
        payload = {
            "exp_id": self.exp_id,
            "group": self.group,
            "architecture": self.architecture,
            "backbone": self.backbone,
            "seed": self.seed,
            "git_commit": _get_git_commit(),
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "config": config,
        }
        with (self.exp_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def save_history(self, history_rows: List[Dict[str, Any]]) -> None:
        if not history_rows:
            return
        pd.DataFrame(history_rows).to_csv(self.exp_dir / "history.csv", index=False)

    def save_results(
        self,
        test_metrics: Dict[str, Any],
        efficiency: Dict[str, Any],
        val_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Save test_metrics.json, confusion_matrix.npy/.png, and update experiment_registry.csv."""
        cm = np.asarray(test_metrics["confusion_matrix"], dtype=np.int64)
        np.save(self.exp_dir / "confusion_matrix.npy", cm)
        fig = plot_confusion_matrix(
            cm,
            title=f"{self.exp_id} — Test Confusion Matrix (Row %)",
            save_path=self.exp_dir / "confusion_matrix.png",
            normalize=True,
        )
        plt.close(fig)

        full_payload = {
            "exp_id": self.exp_id,
            "group": self.group,
            "architecture": self.architecture,
            "backbone": self.backbone,
            "seed": self.seed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "efficiency": efficiency,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        with (self.exp_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(full_payload, f, indent=2)

        row = {
            "exp_id": self.exp_id,
            "group": self.group,
            "architecture": self.architecture,
            "backbone": self.backbone,
            "seed": self.seed,
            "val_miou_6cls": float(val_metrics["miou_6cls"]) if val_metrics else np.nan,
            "test_oa": float(test_metrics["overall_accuracy"]),
            "test_macro_precision_6cls": float(test_metrics["macro_precision_6cls"]),
            "test_macro_recall_6cls": float(test_metrics["macro_recall_6cls"]),
            "test_macro_f1_6cls": float(test_metrics["macro_f1_6cls"]),
            "test_miou_6cls": float(test_metrics["miou_6cls"]),
            "test_mean_dice_6cls": float(test_metrics["mean_dice_6cls"]),
            "test_macro_f1_5cls": float(test_metrics["macro_f1_5cls_synopsis"]),
            "test_miou_5cls": float(test_metrics["miou_5cls_synopsis"]),
            "train_time_sec": float(efficiency.get("train_time_sec", np.nan)),
            "infer_sec_per_tile": float(efficiency.get("infer_sec_per_tile", np.nan)),
            "num_params": int(efficiency.get("num_params", 0)),
            "model_size_mb": float(efficiency.get("model_size_mb", np.nan)),
            "peak_gpu_mem_mb": float(efficiency.get("peak_gpu_mem_mb", np.nan)),
        }
        for cname in CLASS_NAMES:
            slug = cname.lower().replace(" ", "_")
            row[f"iou_{slug}"] = float(test_metrics["per_class_iou"][cname])
            row[f"f1_{slug}"] = float(test_metrics["per_class_f1"][cname])

        if self.registry_csv.exists():
            reg_df = pd.read_csv(self.registry_csv)
            reg_df = reg_df[reg_df["exp_id"] != self.exp_id]
            reg_df = pd.concat([reg_df, pd.DataFrame([row])], ignore_index=True)
        else:
            reg_df = pd.DataFrame([row])

        reg_df.to_csv(self.registry_csv, index=False)
        return row


def load_registry(outputs_dir: str | Path) -> pd.DataFrame:
    """Load the centralized experiment_registry.csv if present."""
    path = Path(outputs_dir) / "metrics" / "experiment_registry.csv"
    if not path.exists():
        raise FileNotFoundError(f"Registry CSV not found: {path}")
    return pd.read_csv(path)


def rebuild_registry(outputs_dir: str | Path) -> pd.DataFrame:
    """Rebuild experiment_registry.csv from all outputs/experiments/*/test_metrics.json files."""
    out_root = Path(outputs_dir)
    exp_root = out_root / "experiments"
    rows: List[Dict[str, Any]] = []

    for json_path in sorted(exp_root.glob("*/test_metrics.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        tm = payload["test_metrics"]
        vm = payload.get("val_metrics") or {}
        eff = payload.get("efficiency") or {}

        row: Dict[str, Any] = {
            "exp_id": payload["exp_id"],
            "group": payload["group"],
            "architecture": payload["architecture"],
            "backbone": payload["backbone"],
            "seed": int(payload.get("seed", 42)),
            "val_miou_6cls": float(vm["miou_6cls"]) if "miou_6cls" in vm else np.nan,
            "test_oa": float(tm["overall_accuracy"]),
            "test_macro_precision_6cls": float(tm["macro_precision_6cls"]),
            "test_macro_recall_6cls": float(tm["macro_recall_6cls"]),
            "test_macro_f1_6cls": float(tm["macro_f1_6cls"]),
            "test_miou_6cls": float(tm["miou_6cls"]),
            "test_mean_dice_6cls": float(tm["mean_dice_6cls"]),
            "test_macro_f1_5cls": float(tm["macro_f1_5cls_synopsis"]),
            "test_miou_5cls": float(tm["miou_5cls_synopsis"]),
            "train_time_sec": float(eff.get("train_time_sec", np.nan)),
            "infer_sec_per_tile": float(eff.get("infer_sec_per_tile", np.nan)),
            "num_params": int(eff.get("num_params", 0)),
            "model_size_mb": float(eff.get("model_size_mb", np.nan)),
            "peak_gpu_mem_mb": float(eff.get("peak_gpu_mem_mb", np.nan)),
        }
        for cname in CLASS_NAMES:
            slug = cname.lower().replace(" ", "_")
            row[f"iou_{slug}"] = float(tm["per_class_iou"][cname])
            row[f"f1_{slug}"] = float(tm["per_class_f1"][cname])
        rows.append(row)

    reg_df = pd.DataFrame(rows)
    reg_csv = out_root / "metrics" / "experiment_registry.csv"
    reg_csv.parent.mkdir(parents=True, exist_ok=True)
    reg_df.to_csv(reg_csv, index=False)
    return reg_df


def save_prediction_overlay(
    image_rgb: np.ndarray,
    gt_mask_id: np.ndarray,
    pred_mask_id: np.ndarray,
    out_path: str | Path,
    title: str = "",
    vis_size: int = 512,
) -> None:
    """Save a 4-panel figure: Satellite RGB | Ground Truth | Prediction | Error Map."""
    img_v = cv2.resize(image_rgb, (vis_size, vis_size), interpolation=cv2.INTER_AREA)
    gt_v = cv2.resize(gt_mask_id, (vis_size, vis_size), interpolation=cv2.INTER_NEAREST)
    pr_v = cv2.resize(pred_mask_id, (vis_size, vis_size), interpolation=cv2.INTER_NEAREST)

    gt_rgb = id_mask_to_rgb(gt_v)
    pr_rgb = id_mask_to_rgb(pr_v)

    # Error map: green=correct, red=misclassified, gray=ignored unknown
    err_rgb = np.zeros((vis_size, vis_size, 3), dtype=np.uint8)
    valid = gt_v != IGNORE_INDEX
    err_rgb[valid & (gt_v == pr_v)] = (46, 160, 67)
    err_rgb[valid & (gt_v != pr_v)] = (220, 53, 69)
    err_rgb[~valid] = (110, 110, 110)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), dpi=140)
    panels = [
        (img_v, "Satellite RGB"),
        (gt_rgb, "Ground Truth"),
        (pr_rgb, "Prediction"),
        (err_rgb, "Error Map (Green=OK, Red=Err)"),
    ]
    for ax, (arr, sub) in zip(axes, panels):
        ax.imshow(arr)
        ax.set_title(sub, fontsize=10)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=12)

    handles = [
        mpatches.Patch(color=np.array(ID_TO_RGB[i]) / 255.0, label=CLASS_NAMES[i])
        for i in range(len(CLASS_NAMES))
    ]
    handles.append(mpatches.Patch(color=(0.0, 0.0, 0.0), label="Unknown"))
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
