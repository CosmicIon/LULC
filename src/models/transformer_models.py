"""Transformer-based semantic segmentation builders (SegFormer & Swin-UPerNet)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.taxonomy import NUM_CLASSES


class HuggingFaceSegWrapper(nn.Module):
    """Wrap HuggingFace segmentation models to output upsampled (B, num_classes, H, W) logits."""

    def __init__(self, hf_model: nn.Module) -> None:
        super().__init__()
        self.hf_model = hf_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.hf_model(pixel_values=x)
        logits = out.logits
        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(
                logits,
                size=x.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
        return logits


def build_transformer_model(
    architecture: str,
    pretrained_name: str,
    num_classes: int = NUM_CLASSES,
) -> nn.Module:
    """Build a Group C Transformer segmentation model outputting (B, num_classes, H, W) logits."""
    arch = architecture.lower()

    if arch == "segformer":
        from transformers import SegformerForSemanticSegmentation

        # Default recommended checkpoint: nvidia/mit-b2 (ImageNet-1k encoder, fresh 6-class All-MLP head)
        hf_model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
        return HuggingFaceSegWrapper(hf_model)

    if arch in ("swin_upernet", "upernet_swin"):
        from transformers import UperNetForSemanticSegmentation

        # Default recommended checkpoint: openmmlab/upernet-swin-tiny (512x512 Swin-Tiny + UPerNet head)
        hf_model = UperNetForSemanticSegmentation.from_pretrained(
            pretrained_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
        # Ensure auxiliary head doesn't waste compute when we supervise main logits
        if hasattr(hf_model.config, "use_auxiliary_head"):
            hf_model.config.use_auxiliary_head = False
        return HuggingFaceSegWrapper(hf_model)

    raise ValueError(f"Unsupported Transformer architecture: {architecture}")
