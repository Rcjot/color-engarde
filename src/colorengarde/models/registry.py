"""Model architecture registry and forward dispatch."""

from __future__ import annotations

from typing import Type

import torch
import torch.nn as nn

from .unet import ConditionedUNet, ImageOnlyUNet, SemanticConditionedUNet

MODEL_REGISTRY: dict[str, Type[nn.Module]] = {
    "conditioned_unet_film": ConditionedUNet,
    "image_only_unet": ImageOnlyUNet,
    "semantic_conditioned_unet": SemanticConditionedUNet,
}


def get_model_class(name: str) -> Type[nn.Module]:
    try:
        return MODEL_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model architecture: {name}") from exc


def run_model(
    model: nn.Module,
    image: torch.Tensor,
    preferences: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Call conditioned or image-only models through one interface."""
    if getattr(model, "accepts_conditions", True) is False:
        return model(image)
    if preferences is None or expert_ids is None:
        raise ValueError("Conditioned models require preferences and expert_ids")
    return model(image, preferences, expert_ids)
