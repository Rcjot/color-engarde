"""Checkpoint-backed RGB image grading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..constants import EXPERT_TO_ID, PREFERENCE_COLUMNS
from ..models.package import load_model_package
from .preprocessing import preprocess_rgb


class ColorGrader:
    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model, self.package = load_model_package(checkpoint_path, self.device)
        self._validate_package()
        self.last_metadata: dict = {}

    def _validate_package(self) -> None:
        order = tuple(self.package.get("preference_feature_order", PREFERENCE_COLUMNS))
        if order != tuple(PREFERENCE_COLUMNS):
            raise ValueError(f"Checkpoint preference order is incompatible: {order}")
        mean = np.asarray(self.package["preference_mean"], dtype=np.float32)
        std = np.asarray(self.package["preference_std"], dtype=np.float32)
        if mean.shape != (7,) or std.shape != (7,) or not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("Checkpoint preference mean/std are invalid")
        if np.any(std <= 0):
            raise ValueError("Checkpoint preference standard deviations must be positive")

    def predict(self, image, preferences, expert: str) -> np.ndarray:
        expert = str(expert).upper()
        if expert not in EXPERT_TO_ID:
            raise ValueError(f"Expert must be one of A, B, C, D, or E; got {expert!r}")

        if isinstance(preferences, dict):
            missing = [name for name in PREFERENCE_COLUMNS if name not in preferences]
            if missing:
                raise ValueError(f"Missing preference values: {missing}")
            values = np.asarray([preferences[name] for name in PREFERENCE_COLUMNS], dtype=np.float32)
        else:
            values = np.asarray(preferences, dtype=np.float32)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("Preferences must be a finite length-seven vector")

        mean = np.asarray(self.package["preference_mean"], dtype=np.float32)
        std = np.asarray(self.package["preference_std"], dtype=np.float32)
        normalized = (values - mean) / std

        tensor, original_size = preprocess_rgb(
            image,
            int(self.package.get("maximum_image_dimension", self.package.get("max_dimension", 1024))),
        )
        preference_tensor = torch.from_numpy(normalized).unsqueeze(0).to(self.device)
        expert_tensor = torch.tensor([EXPERT_TO_ID[expert]], dtype=torch.long, device=self.device)

        with torch.inference_mode():
            with torch.autocast("cuda", enabled=self.device.type == "cuda"):
                from ..models.registry import run_model

                prediction = run_model(
                    self.model,
                    tensor.to(self.device),
                    preference_tensor,
                    expert_tensor,
                )
        height, width = original_size
        rgb = prediction[0].detach().float().cpu().permute(1, 2, 0).numpy()
        rgb = np.clip(rgb[:height, :width] * 255.0, 0, 255).round().astype(np.uint8)
        self.last_metadata = {
            "expert": expert,
            "expert_id": EXPERT_TO_ID[expert],
            "preference_order": list(PREFERENCE_COLUMNS),
            "preferences": values.tolist(),
        }
        return rgb

    def predict_pil(self, image, preferences, expert):
        return self.predict(image, preferences, expert)
