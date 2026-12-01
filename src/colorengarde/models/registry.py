"""Model architecture registry."""

from __future__ import annotations

from typing import Type

import torch.nn as nn

from .unet import ConditionedUNet

MODEL_REGISTRY: dict[str, Type[nn.Module]] = {
    "conditioned_unet_film": ConditionedUNet,
}
# TODO: 


def get_model_class(name: str) -> Type[nn.Module]:
    try:
        return MODEL_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model architecture: {name}") from exc
