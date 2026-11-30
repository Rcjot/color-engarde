"""Masked image reconstruction metrics."""

import torch


def masked_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.expand_as(prediction)
    return ((prediction - target).abs() * mask).sum() / mask.sum().clamp_min(1.0)


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.expand_as(prediction)
    return (((prediction - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)


def batch_metrics(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
    mse = masked_mse(prediction, target, mask)
    psnr = 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))
    return float(masked_l1(prediction, target, mask).detach().cpu()), float(psnr.detach().cpu())
