"""Standalone PyTorch DistributedDataParallel (DDP) training entrypoint for 2x GPU Kaggle runs."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.data import DeepGlobeTileDataset, get_eval_transforms, get_train_transforms, load_splits
from src.evaluation import ExperimentTracker, SegmentationEvaluator
from src.models.cnn_models import build_cnn_model, count_torch_parameters
from src.models.transformer_models import build_transformer_model
from src.training.engine import (
    _autocast_ctx,
    _make_scaler,
    build_warmup_cosine_scheduler,
    plot_training_curves,
)
from src.training.losses import build_loss_fn
from src.utils.reproducibility import load_config, resolve_paths, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--base-config", type=str, default="configs/base.yaml")
    parser.add_argument("--model-key", type=str, required=True)
    parser.add_argument("--group", type=str, default="C_Transformer")
    parser.add_argument("--tiles-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_dist = world_size > 1

    if is_dist:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = local_rank == 0

    cfg = load_config(args.base_config)
    exp_cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    seed_everything(seed + local_rank)

    paths = resolve_paths(cfg, repo_root=Path("."))
    model_cfg = exp_cfg["models"][args.model_key]
    train_cfg = dict(exp_cfg["training_defaults"])
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        train_cfg["grad_accum_steps"] = args.grad_accum
    if args.num_workers is not None:
        train_cfg["num_workers"] = args.num_workers
    exp_id = model_cfg["exp_id"]

    def _create_model() -> torch.nn.Module:
        if args.group == "B_Deep_Learning_CNN":
            return build_cnn_model(
                architecture=model_cfg["architecture"],
                backbone=model_cfg["backbone"],
                num_classes=cfg["taxonomy"]["num_classes"],
                encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
            )
        return build_transformer_model(
            architecture=model_cfg["architecture"],
            pretrained_name=model_cfg["pretrained_name"],
            num_classes=cfg["taxonomy"]["num_classes"],
        )

    # Rank 0 downloads pretrained weights first so rank 1 reads cleanly from cache
    if is_main:
        model = _create_model()
    if is_dist:
        dist.barrier()
    if not is_main:
        model = _create_model()

    param_stats = count_torch_parameters(model)
    tracker = ExperimentTracker(
        outputs_dir=paths["outputs_dir"],
        exp_id=exp_id,
        group=args.group,
        architecture=model_cfg["display_name"],
        backbone=model_cfg["backbone"],
        seed=seed,
    )
    if is_main:
        tracker.save_config(
            {
                "model": model_cfg,
                "training": train_cfg,
                "loss": exp_cfg["loss"],
                "param_stats": param_stats,
                "num_gpus": world_size,
                "distributed": "DDP",
            }
        )

    tiles_root = Path(args.tiles_dir)
    manifest = pd.read_csv(tiles_root / "tiles_manifest.csv")
    train_ds = DeepGlobeTileDataset(
        manifest[manifest["split"] == "train"],
        tiles_root=tiles_root,
        transform=get_train_transforms(),
    )
    val_ds = DeepGlobeTileDataset(
        manifest[manifest["split"] == "val"],
        tiles_root=tiles_root,
        transform=get_eval_transforms(),
    )

    per_gpu_batch = max(1, int(train_cfg["batch_size"]) // max(world_size, 1))
    num_workers = max(1, int(train_cfg.get("num_workers", 4)) // max(world_size, 1))

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=local_rank, shuffle=True) if is_dist else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=local_rank, shuffle=False) if is_dist else None

    train_loader = DataLoader(
        train_ds,
        batch_size=per_gpu_batch,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=per_gpu_batch,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True,
    )

    raw_model = model.to(device)
    loss_fn = build_loss_fn(
        class_weights_json=paths["class_weights_json"],
        ce_weight=exp_cfg["loss"]["ce_weight"],
        dice_weight=exp_cfg["loss"]["dice_weight"],
        device=device,
    )

    epochs = int(train_cfg["epochs"])
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    use_amp = bool(train_cfg.get("amp", True))
    patience = int(train_cfg.get("early_stopping_patience", 7))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))

    default_wd = 1e-4 if args.group == "B_Deep_Learning_CNN" else 1e-2
    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", default_wd)),
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        epochs=epochs,
        warmup_epochs=int(train_cfg.get("warmup_epochs", 2)),
    )
    scaler = _make_scaler(device, enabled=use_amp)

    best_ckpt = tracker.ckpt_dir / "best_model.pth"
    last_ckpt = tracker.ckpt_dir / "last_checkpoint.pth"
    start_epoch = 0
    best_val_miou = -1.0
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    prior_train_sec = 0.0

    if args.resume and last_ckpt.exists():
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
        if is_main:
            print(f"[{exp_id}] Resumed DDP from epoch {start_epoch} (best_val_mIoU={best_val_miou:.4f})")

    ddp_model: torch.nn.Module = (
        DDP(raw_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        if is_dist
        else raw_model
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if is_main:
        print(f"[{exp_id}] DDP training started on {world_size} GPU(s), batch/GPU={per_gpu_batch}, total_eff_batch={per_gpu_batch * world_size * grad_accum}")

    session_t0 = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        ep_t0 = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        # Train
        ddp_model.train()
        tr_loss_sum = 0.0
        n_tr = len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        iterator = tqdm(enumerate(train_loader), total=n_tr, desc=f"Ep {epoch+1} Train", leave=False) if is_main else enumerate(train_loader)

        for step, (images, masks) in iterator:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with _autocast_ctx(device, use_amp):
                logits = ddp_model(images)
                loss = loss_fn(logits, masks)
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == n_tr:
                if max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            tr_loss_sum += float(loss.item())

        tr_loss_t = torch.tensor([tr_loss_sum / max(n_tr, 1)], device=device, dtype=torch.float64)
        if is_dist:
            dist.all_reduce(tr_loss_t, op=dist.ReduceOp.SUM)
            tr_loss_t /= float(world_size)
        train_loss = float(tr_loss_t.item())

        # Validate
        ddp_model.eval()
        va_loss_sum = 0.0
        evaluator = SegmentationEvaluator()
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks_dev = masks.to(device, non_blocking=True)
                with _autocast_ctx(device, use_amp):
                    logits = ddp_model(images)
                    loss = loss_fn(logits, masks_dev)
                va_loss_sum += float(loss.item())
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                evaluator.update(preds, masks.numpy())

        va_loss_t = torch.tensor([va_loss_sum / max(len(val_loader), 1)], device=device, dtype=torch.float64)
        cm_t = torch.tensor(evaluator.cm, device=device, dtype=torch.int64)
        if is_dist:
            dist.all_reduce(va_loss_t, op=dist.ReduceOp.SUM)
            va_loss_t /= float(world_size)
            dist.all_reduce(cm_t, op=dist.ReduceOp.SUM)
        evaluator.cm = cm_t.cpu().numpy()
        val_loss = float(va_loss_t.item())
        val_metrics = evaluator.compute()

        scheduler.step()

        stop_signal = torch.tensor([0], device=device, dtype=torch.int64)
        if is_main:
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
                print(f"[{exp_id}] Early stopping triggered at epoch {epoch+1}.")
                stop_signal[0] = 1

        if is_dist:
            dist.broadcast(stop_signal, src=0)
        if int(stop_signal.item()) == 1:
            break

    local_peak = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    peak_t = torch.tensor([local_peak], device=device, dtype=torch.float64)
    if is_dist:
        dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)

    if is_main:
        total_train_sec = prior_train_sec + (time.perf_counter() - session_t0)
        meta_path = tracker.exp_dir / "ddp_train_meta.json"
        import json
        meta_path.write_text(
            json.dumps(
                {
                    "total_train_sec": round(total_train_sec, 2),
                    "peak_gpu_mem_mb": round(float(peak_t.item()), 1),
                    "num_gpus": world_size,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if history:
            fig = plot_training_curves(
                pd.DataFrame(history),
                exp_id=exp_id,
                save_path=tracker.exp_dir / "training_curves.png",
            )
            plt.close(fig)

    if is_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
