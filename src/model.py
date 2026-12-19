"""ResNet-18 backbone, a one-logit head, the freeze stages, and checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(pretrained: bool = True) -> nn.Module:
    """ResNet-18 from ImageNet with a single-logit head for two classes."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze everything except the head."""
    for name, parameter in model.named_parameters():
        if not name.startswith("fc."):
            parameter.requires_grad = trainable


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """The parameters that currently require a gradient."""
    return [p for p in model.parameters() if p.requires_grad]


def save_checkpoint(path: str | Path, model: nn.Module, threshold: float, meta: dict[str, Any]) -> None:
    """Write the weights, the tuned threshold and the run metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "threshold": float(threshold), "meta": meta}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, float, dict[str, Any]]:
    """Rebuild the model from a checkpoint and put it in eval mode."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, float(checkpoint["threshold"]), dict(checkpoint.get("meta", {}))
