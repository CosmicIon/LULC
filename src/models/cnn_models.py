"""CNN semantic segmentation builders (DeepLabV3+, U-Net, FCN-ResNet50)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from src.data.taxonomy import NUM_CLASSES


class TorchvisionSegWrapper(nn.Module):
    """Wrap torchvision segmentation models so forward() returns logits tensor (B, C, H, W)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        return out["out"] if isinstance(out, dict) else out


def build_cnn_model(
    architecture: str,
    backbone: str = "resnet50",
    num_classes: int = NUM_CLASSES,
    encoder_weights: str = "imagenet",
) -> nn.Module:
    """Build a Group B CNN segmentation model outputting raw (B, num_classes, H, W) logits."""
    arch = architecture.lower()

    if arch in ("deeplabv3plus", "deeplabv3+"):
        import segmentation_models_pytorch as smp

        return smp.DeepLabV3Plus(
            encoder_name=backbone,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes,
            activation=None,
        )

    if arch in ("unet", "u-net"):
        import segmentation_models_pytorch as smp

        return smp.Unet(
            encoder_name=backbone,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes,
            activation=None,
        )

    if arch in ("fcn", "fcn_resnet50"):
        from torchvision.models import ResNet50_Weights
        from torchvision.models.segmentation import fcn_resnet50

        if backbone != "resnet50":
            raise ValueError(f"torchvision fcn_resnet50 supports backbone='resnet50', got {backbone}")
        # Strictly ImageNet-1k pretrained backbone (no COCO segmentation weights) for fair comparison
        tv_model = fcn_resnet50(
            weights=None,
            weights_backbone=ResNet50_Weights.IMAGENET1K_V1 if encoder_weights == "imagenet" else None,
            num_classes=num_classes,
            aux_loss=False,
        )
        return TorchvisionSegWrapper(tv_model)

    raise ValueError(f"Unsupported CNN architecture: {architecture}")


def count_torch_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}
