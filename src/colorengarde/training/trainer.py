"""Reusable FiveK conditioning trainer."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..constants import EXPERT_TO_ID, PREFERENCE_COLUMNS
from .losses import masked_l1_loss
from .metrics import batch_metrics


@dataclass(frozen=True)
class TrainingConfig:
    patch_size: int = 256
    base_channels: int = 16
    batch_size: int = 4
    epochs: int = 80
    learning_rate: float = 2e-4
    weight_decay: float = 1e-5
    patience: int = 12
    min_delta: float = 1e-4
    use_amp: bool = True
    seed: int = 42
    num_workers: int = 0
    max_train_batches: int | None = None
# TODO: Match tracers hyperparams definition
# TODO: integrate wandb

class FiveKTrainer:
    def __init__(self, model, optimizer, train_loader, validation_loader, device, config, output_dir):
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.device = torch.device(device)
        self.config = config if isinstance(config, TrainingConfig) else TrainingConfig(**dict(config))
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )
        self.history = {"train_masked_l1": [], "validation_masked_l1": [], "validation_psnr": []}
        self.best_validation_loss = float("inf")
        self.best_epoch = 0
        self._set_seed(self.config.seed)

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def fit(self) -> dict:
        self.model.to(self.device)
        scaler = torch.amp.GradScaler("cuda", enabled=self.config.use_amp and self.device.type == "cuda")
        stale_epochs = 0
        best_path = self.output_dir / "best_checkpoint.pt"

        for epoch in range(1, self.config.epochs + 1):
            train_metrics = self._train_epoch(scaler, epoch)
            validation_metrics = self.evaluate(self.validation_loader)
            self.scheduler.step(validation_metrics["masked_l1"])

            self.history["train_masked_l1"].append(train_metrics["masked_l1"])
            self.history["validation_masked_l1"].append(validation_metrics["masked_l1"])
            self.history["validation_psnr"].append(validation_metrics["psnr"])

            improvement = self.best_validation_loss - validation_metrics["masked_l1"]
            if improvement > self.config.min_delta:
                self.best_validation_loss = validation_metrics["masked_l1"]
                self.best_epoch = epoch
                stale_epochs = 0
                self.save_checkpoint(best_path, epoch, validation_metrics["masked_l1"])
            else:
                stale_epochs += 1

            (self.output_dir / "history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
            if stale_epochs >= self.config.patience:
                break

        metadata = {
            "best_epoch": self.best_epoch,
            "best_validation_masked_l1": self.best_validation_loss,
            "history": self.history,
            "training_config": asdict(self.config),
            "preference_feature_order": list(PREFERENCE_COLUMNS),
            "expert_id_mapping": EXPERT_TO_ID,
        }
        (self.output_dir / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata

    def _train_epoch(self, scaler, epoch: int) -> dict:
        self.model.train()
        l1_total = psnr_total = weight_total = 0.0
        for batch_index, batch in enumerate(self.train_loader):
            if self.config.max_train_batches is not None and batch_index >= self.config.max_train_batches:
                break
            image = batch["input"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)
            preferences = batch["preferences"].to(self.device, non_blocking=True)
            expert_ids = batch["expert_id"].to(self.device, non_blocking=True)
            mask = batch["valid_mask"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=self.config.use_amp and self.device.type == "cuda"):
                prediction = self.model(image, preferences, expert_ids)
                loss = masked_l1_loss(prediction, target, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            scaler.step(self.optimizer)
            scaler.update()

            l1, psnr = batch_metrics(prediction, target, mask)
            weight = len(batch["input"])
            l1_total += l1 * weight
            psnr_total += psnr * weight
            weight_total += weight
        return {
            "masked_l1": l1_total / max(weight_total, 1.0),
            "psnr": psnr_total / max(weight_total, 1.0),
            "epoch": epoch,
        }

    def evaluate(self, loader) -> dict:
        self.model.eval()
        l1_total = psnr_total = weight_total = 0.0
        with torch.inference_mode():
            for batch in loader:
                image = batch["input"].to(self.device, non_blocking=True)
                target = batch["target"].to(self.device, non_blocking=True)
                preferences = batch["preferences"].to(self.device, non_blocking=True)
                expert_ids = batch["expert_id"].to(self.device, non_blocking=True)
                mask = batch["valid_mask"].to(self.device, non_blocking=True)
                with torch.autocast("cuda", enabled=self.config.use_amp and self.device.type == "cuda"):
                    prediction = self.model(image, preferences, expert_ids)
                l1, psnr = batch_metrics(prediction, target, mask)
                weight = len(batch["input"])
                l1_total += l1 * weight
                psnr_total += psnr * weight
                weight_total += weight
        return {
            "masked_l1": l1_total / max(weight_total, 1.0),
            "psnr": psnr_total / max(weight_total, 1.0),
        }

    def save_checkpoint(self, path: str | Path, epoch: int, validation_loss: float) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "architecture_name": "conditioned_unet_film",
            "base_channels": int(getattr(self.model, "base_channels", self.config.base_channels)),
            "preference_feature_order": list(PREFERENCE_COLUMNS),
            "expert_id_mapping": EXPERT_TO_ID,
            "preference_mean": getattr(self.model, "preference_mean", [0.0] * 7),
            "preference_std": getattr(self.model, "preference_std", [1.0] * 7),
            "epoch": epoch,
            "best_epoch": epoch,
            "validation_masked_l1": float(validation_loss),
            "training_config": asdict(self.config),
            "random_seed": self.config.seed,
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: str | Path) -> dict:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        return payload
