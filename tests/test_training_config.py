import json

import pytest
import torch

from colorengarde.models import ConditionedUNet
from colorengarde.training.config import (
    ExperimentConfig,
    ExperimentSpec,
    TrainingConfig,
    WandbConfig,
    load_experiment_config,
)
from colorengarde.training.trainer import FiveKTrainer


def _batch(size: int = 2, side: int = 32) -> dict[str, torch.Tensor]:
    return {
        "input": torch.rand(size, 3, side, side),
        "target": torch.rand(size, 3, side, side),
        "preferences": torch.randn(size, 7),
        "expert_id": torch.tensor([0] * size, dtype=torch.long),
        "valid_mask": torch.ones(size, 1, side, side, dtype=torch.bool),
    }


def test_repository_config_loads():
    spec = load_experiment_config("conf/train.yaml")
    assert isinstance(spec, ExperimentSpec)
    assert spec.experiment.num_epochs == 80
    assert spec.experiment.output_dir.startswith("outputs/")
    assert spec.experiment.wandb.project == "color-engarde"
    assert spec.hyperparams.patch_size == 256
    assert spec.hyperparams.base_channels == 16
    assert spec.hyperparams.max_train_batches is None


def test_wandb_disabled_by_default():
    assert load_experiment_config().experiment.wandb.enabled is False
    assert load_experiment_config("conf/train.yaml").experiment.wandb.enabled is False


def test_bare_config_name_resolves_under_conf():
    assert load_experiment_config("train").experiment.num_epochs == 80


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("experiment:\n  num_epochs: 3\n  typo_key: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_experiment_config(path)


def test_missing_config_file_raises():
    with pytest.raises(FileNotFoundError):
        load_experiment_config("conf/does_not_exist.yaml")


def test_training_loop_writes_history_and_metadata(tmp_path):
    model = ConditionedUNet(base_channels=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = [_batch(), _batch()]

    trainer = FiveKTrainer(
        model=model,
        optimizer=optimizer,
        train_loader=batches,
        validation_loader=batches,
        device="cpu",
        config=TrainingConfig(base_channels=4, use_amp=False, patience=5),
        experiment=ExperimentConfig(
            num_epochs=2, output_dir=str(tmp_path), wandb=WandbConfig(enabled=False)
        ),
    )

    metadata = trainer.fit()

    assert len(metadata["history"]["validation_masked_l1"]) == 2
    assert metadata["best_epoch"] >= 1
    assert metadata["wandb_url"] is None
    assert metadata["preference_feature_order"][0] == "pref_exposure"
    assert (tmp_path / "history.json").exists()
    assert (tmp_path / "best_checkpoint.pt").exists()

    saved = json.loads(
        (tmp_path / "experiment_metadata.json").read_text(encoding="utf-8")
    )
    assert saved["experiment_config"]["experiment"]["num_epochs"] == 2


def test_wandb_offline_run_writes_local_files(tmp_path):
    """`offline` mode exercises the full logging path without network access."""
    pytest.importorskip("wandb")
    model = ConditionedUNet(base_channels=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = [_batch()]
    trainer = FiveKTrainer(
        model=model,
        optimizer=optimizer,
        train_loader=batches,
        validation_loader=batches,
        device="cpu",
        config=TrainingConfig(base_channels=4, use_amp=False),
        experiment=ExperimentConfig(
            num_epochs=2,
            output_dir=str(tmp_path),
            wandb=WandbConfig(
                enabled=True,
                project="color-engarde-test",
                mode="offline",
                image_interval=1,
            ),
        ),
    )

    metadata = trainer.fit()

    assert (tmp_path / "wandb").exists()
    assert metadata["wandb_url"] is None
    assert trainer._wandb is None  # run finished
    saved = json.loads(
        (tmp_path / "experiment_metadata.json").read_text(encoding="utf-8")
    )
    assert saved["experiment_config"]["experiment"]["wandb"]["enabled"] is True
