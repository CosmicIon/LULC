"""Shared PyTorch AMP training engine, checkpointing, and sliding-window evaluator."""

from __future__ import annotations

import contextlib
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import build_dataloaders
from src.data.taxonomy import NUM_CLASSES, rgb_mask_to_id
from src.data.tiling import compute_grid_coordinates, tile_dataset
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from src.data.validation import validate_splits_no_leakage
from src.evaluation.metrics import SegmentationEvaluator
from src.evaluation.registry import ExperimentTracker, save_prediction_overlay


def _autocast_ctx(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=True)
        return torch.cuda.amp.autocast(enabled=True)
    return contextlib.nullcontext()


def _make_scaler(device: torch.device, enabled: bool):
    use = enabled and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use)
    return torch.cuda.amp.GradScaler(enabled=use)


def ensure_tiles_prepared(
    splits_df: pd.DataFrame,
    dataset_root: str | Path,
    tiles_dir: str | Path,
    patch_size: int = 512,
    stride: int = 484,
) -> Path:
    """Ensure 512x512 pre-tiled cache exists in the active Kaggle/Colab session."""
    tiles_root = Path(tiles_dir)
    manifest_path = tiles_root / "tiles_manifest.csv"

    # Also check attached Kaggle Input directories for precomputed tiles_512
    if not manifest_path.exists() and Path("/kaggle/input").exists():
        for cand in Path("/kaggle/input").rglob("tiles_manifest.csv"):
            print(f"Found pre-tiled cache in Kaggle Input: {cand.parent}")
            return cand.parent

    if manifest_path.exists():
        manifest_df = pd.read_csv(manifest_path)
        validate_splits_no_leakage(splits_df, tiles_df=manifest_df)
        print(f"Reusing existing 512x512 tile cache at {tiles_root} ({len(manifest_df)} patches)")
        return tiles_root

    print(f"Building 512x512 tile cache at {tiles_root} (one-time per session)...")
    manifest_df = tile_dataset(
        splits_df=splits_df,
        dataset_root=dataset_root,
        tiles_out_dir=tiles_root,
        patch_size=patch_size,
        stride=stride,
        overwrite=False,
    )
    validate_splits_no_leakage(splits_df, tiles_df=manifest_df)
    print(f"Tile cache ready: {len(manifest_df)} patches.")
    return tiles_root


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int = 3,
    min_lr_ratio: float = 0.005,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * initial_lr."""
    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    scaler: Any,
    device: torch.device,
    use_amp: bool,
    grad_accum_steps: int,
    max_grad_norm: float,
) -> float:
    model.train()
    running_loss = 0.0
    n_batches = len(loader)
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(enumerate(loader), total=n_batches, desc="Train", leave=False)
    for step, (images, masks) in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with _autocast_ctx(device, use_amp):
            logits = model(images)
            loss = loss_fn(logits, masks)
            scaled_loss = loss / grad_accum_steps

        scaler.scale(scaled_loss).backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == n_batches:
            if max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_loss += float(loss.item())
        if step % 50 == 0:
            pbar.set_postfix(loss=f"{running_loss / (step + 1):.4f}")

    return running_loss / max(n_batches, 1)


@torch.no_grad()
def _validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, Dict[str, Any]]:
    model.eval()
    running_loss = 0.0
    evaluator = SegmentationEvaluator()

    for images, masks in tqdm(loader, total=len(loader), desc="Val", leave=False):
        images = images.to(device, non_blocking=True)
        masks_dev = masks.to(device, non_blocking=True)

        with _autocast_ctx(device, use_amp):
            logits = model(images)
            loss = loss_fn(logits, masks_dev)

        running_loss += float(loss.item())
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        evaluator.update(preds, masks.numpy())

    return running_loss / max(len(loader), 1), evaluator.compute()


def plot_training_curves(
    history_df: pd.DataFrame,
    exp_id: str,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot Train/Val loss curves and Val mIoU/Macro-F1 progression."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=140)

    axes[0].plot(history_df["epoch"], history_df["train_loss"], marker="o", ms=3, label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], marker="s", ms=3, label="Val Loss")
    axes[0].set_title(f"{exp_id} — Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Compound Loss (CE + Dice)")
    axes[0].legend()
    axes[0].grid(alpha=0.35)

    axes[1].plot(history_df["epoch"], history_df["val_miou_6cls"], marker="o", ms=3, label="Val mIoU (6-cls)")
    axes[1].plot(history_df["epoch"], history_df["val_macro_f1_6cls"], marker="^", ms=3, label="Val Macro F1 (6-cls)")
    axes[1].set_title(f"{exp_id} — Validation Segmentation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(alpha=0.35)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def train_segmentation_model(
    model: nn.Module,
    tracker: ExperimentTracker,
    tiles_root: Path,
    loss_fn: nn.Module,
    train_cfg: Dict[str, Any],
    device: torch.device,
    resume: bool = True,
    use_multi_gpu: bool = True,
) -> Tuple[Path, List[Dict[str, Any]], float, float]:
    """Train a PyTorch segmentation model with AMP, DataParallel (if >1 GPU), cosine warmup, and resume."""
    loaders = build_dataloaders(
        tiles_manifest_csv=tiles_root / "tiles_manifest.csv",
        tiles_root=tiles_root,
        batch_size=int(train_cfg["batch_size"]),
        num_workers=int(train_cfg.get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
    )

    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    raw_model = raw_model.to(device)

    best_ckpt = tracker.ckpt_dir / "best_model.pth"
    last_ckpt = tracker.ckpt_dir / "last_checkpoint.pth"

    epochs = int(train_cfg["epochs"])
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    use_amp = bool(train_cfg.get("amp", True))
    patience = int(train_cfg.get("early_stopping_patience", 8))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))

    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    if use_multi_gpu and n_gpus > 1:
        train_model: nn.Module = nn.DataParallel(raw_model)
        print(f"[{tracker.exp_id}] Multi-GPU DataParallel enabled across {n_gpus} GPUs!")
    else:
        train_model = raw_model

    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        epochs=epochs,
        warmup_epochs=int(train_cfg.get("warmup_epochs", 3)),
    )
    scaler = _make_scaler(device, enabled=use_amp)

    start_epoch = 0
    best_val_miou = -1.0
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    prior_train_sec = 0.0

    if resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        state = {k.replace("module.", "", 1): v for k, v in ckpt["model_state_dict"].items()}
        raw_model.load_state_dict(state)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_miou = float(ckpt["best_val_miou"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        history = list(ckpt["history"])
        prior_train_sec = float(ckpt.get("elapsed_train_sec", 0.0))
        print(
            f"[{tracker.exp_id}] Resumed from epoch {start_epoch} "
            f"(best_val_mIoU={best_val_miou:.4f}, prior_time={prior_train_sec/60:.1f}m)"
        )

    if device.type == "cuda":
        for gpu_idx in range(max(n_gpus, 1)):
            torch.cuda.reset_peak_memory_stats(gpu_idx)

    session_t0 = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        ep_t0 = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = _train_one_epoch(
            model=train_model,
            loader=loaders["train"],
            optimizer=optimizer,
            loss_fn=loss_fn,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_accum_steps=grad_accum,
            max_grad_norm=max_grad_norm,
        )
        val_loss, val_metrics = _validate_one_epoch(
            model=train_model,
            loader=loaders["val"],
            loss_fn=loss_fn,
            device=device,
            use_amp=use_amp,
        )
        scheduler.step()

        val_miou = float(val_metrics["miou_6cls"])
        val_f1 = float(val_metrics["macro_f1_6cls"])
        val_oa = float(val_metrics["overall_accuracy"])
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch + 1,
            "lr": float(current_lr),
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_oa": round(val_oa, 5),
            "val_miou_6cls": round(val_miou, 5),
            "val_macro_f1_6cls": round(val_f1, 5),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)
        tracker.save_history(history)

        improved = val_miou > best_val_miou
        if improved:
            best_val_miou = val_miou
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "best_val_miou": best_val_miou,
                    "model_state_dict": raw_model.state_dict(),
                },
                best_ckpt,
            )
        else:
            epochs_no_improve += 1

        total_elapsed = prior_train_sec + (time.perf_counter() - session_t0)
        torch.save(
            {
                "epoch": epoch,
                "best_val_miou": best_val_miou,
                "epochs_no_improve": epochs_no_improve,
                "elapsed_train_sec": total_elapsed,
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "history": history,
            },
            last_ckpt,
        )

        flag = " *BEST*" if improved else f" (patience {epochs_no_improve}/{patience})"
        print(
            f"Epoch {epoch+1:02d}/{epochs:02d} | lr={current_lr:.2e} | "
            f"tr_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_mIoU={val_miou:.4f} | val_F1={val_f1:.4f} | {ep_sec:.1f}s{flag}"
        )

        if epochs_no_improve >= patience:
            print(f"[{tracker.exp_id}] Early stopping triggered at epoch {epoch+1}.")
            break

    total_train_sec = prior_train_sec + (time.perf_counter() - session_t0)
    peak_vram_mb = (
        max(torch.cuda.max_memory_allocated(i) for i in range(max(n_gpus, 1))) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    if history:
        fig = plot_training_curves(
            pd.DataFrame(history),
            exp_id=tracker.exp_id,
            save_path=tracker.exp_dir / "training_curves.png",
        )
        plt.close(fig)

    return best_ckpt, history, total_train_sec, peak_vram_mb


@torch.no_grad()
def evaluate_full_tiles_sliding_window(
    model: nn.Module,
    best_ckpt_path: Path,
    splits_df: pd.DataFrame,
    split_name: str,
    dataset_root: str | Path,
    device: torch.device,
    patch_size: int = 512,
    stride: int = 484,
    eval_batch_size: int = 16,
    use_amp: bool = True,
    sample_save_dir: Optional[Path] = None,
    sample_image_ids: Optional[List[int]] = None,
    use_multi_gpu: bool = True,
) -> Tuple[Dict[str, Any], float]:
    """Evaluate best checkpoint on full 2448x2448 tiles with overlapping softmax averaging."""
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    state = {k.replace("module.", "", 1): v for k, v in ckpt["model_state_dict"].items()}
    raw_model.load_state_dict(state)
    raw_model = raw_model.to(device)

    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    eval_model: nn.Module = nn.DataParallel(raw_model) if (use_multi_gpu and n_gpus > 1) else raw_model
    eval_model.eval()

    sub_df = splits_df[splits_df["split"] == split_name].reset_index(drop=True)
    root = Path(dataset_root)
    evaluator = SegmentationEvaluator()
    sample_id_set = set(sample_image_ids or [])

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    t0 = time.perf_counter()
    for _, row in tqdm(sub_df.iterrows(), total=len(sub_df), desc=f"SlidingWindow ({split_name})"):
        image_id = int(row["image_id"])
        sat_rgb = cv2.cvtColor(cv2.imread(str(root / row["sat_image_path"])), cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(cv2.imread(str(root / row["mask_path"])), cv2.COLOR_BGR2RGB)
        gt_id = rgb_mask_to_id(mask_rgb, strict=True)

        h, w = sat_rgb.shape[:2]
        ys = compute_grid_coordinates(h, patch_size, stride)
        xs = compute_grid_coordinates(w, patch_size, stride)
        coords = [(y0, x0) for y0 in ys for x0 in xs]

        img_t = torch.from_numpy(sat_rgb).to(device, non_blocking=True).permute(2, 0, 1).float() / 255.0
        img_t = (img_t.unsqueeze(0) - mean_t) / std_t  # (1, 3, H, W)

        prob_canvas = torch.zeros((NUM_CLASSES, h, w), device=device, dtype=torch.float32)
        count_canvas = torch.zeros((1, h, w), device=device, dtype=torch.float32)

        for start in range(0, len(coords), eval_batch_size):
            batch_coords = coords[start : start + eval_batch_size]
            patches = torch.cat(
                [img_t[:, :, y0 : y0 + patch_size, x0 : x0 + patch_size] for (y0, x0) in batch_coords],
                dim=0,
            )
            with _autocast_ctx(device, use_amp):
                logits = eval_model(patches)
            probs = F.softmax(logits.float(), dim=1)

            for b_idx, (y0, x0) in enumerate(batch_coords):
                prob_canvas[:, y0 : y0 + patch_size, x0 : x0 + patch_size] += probs[b_idx]
                count_canvas[:, y0 : y0 + patch_size, x0 : x0 + patch_size] += 1.0

        pred_id = torch.argmax(prob_canvas / count_canvas, dim=0).cpu().numpy().astype(np.uint8)
        evaluator.update(pred_id, gt_id)

        if sample_save_dir is not None and image_id in sample_id_set:
            save_prediction_overlay(
                sat_rgb,
                gt_id,
                pred_id,
                out_path=sample_save_dir / f"tile_{image_id}.png",
                title=f"Tile {image_id} ({split_name})",
            )

    elapsed = time.perf_counter() - t0
    return evaluator.compute(), elapsed / max(len(sub_df), 1)
