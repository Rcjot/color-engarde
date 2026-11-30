"""Training losses for paired FiveK images."""

from __future__ import annotations

import torch

from .metrics import masked_l1


def masked_l1_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_l1(prediction, target, mask)
