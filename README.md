# Color En Garde

A PyTorch/Gradio research project for preference- and expert-conditioned photographic enhancement using the MIT-Adobe FiveK dataset.

The planned model learns a conditional image transformation:

$$
\hat{Y} = f_\theta(X, P, E)
$$

- $X$: consistently rendered RGB input image.
- $P$: seven absolute Lightroom Develop preference values.
- $E$: categorical expert profile, one of A through E.
- $Y$: corresponding expert-edited FiveK TIFF.

This repository is a research implementation, not a Lightroom replacement. Its initial design uses a compact conditional U-Net with FiLM-style preference/expert conditioning.

## Preferred controls

The seven-value model vector is fixed in this order:

1. `pref_exposure`
2. `pref_contrast`
3. `pref_temperature`
4. `pref_tint`
5. `pref_shadows`
6. `pref_vibrance`
7. `pref_saturation`

These values are model training labels, not guaranteed adjustments relative to rawpy's initial rendering. Missing or non-finite values are rejected rather than silently replaced with zero.

## Project layout

```text
src/colorengarde/
├── catalog/         # Read-only Lightroom catalog and Develop/XMP helpers
├── data/            # Manifests, splitting, normalization, Dataset/DataLoader
├── imaging/         # RAW, ICC, alignment, preprocessing, and resizing
├── models/          # FiLM U-Net, registry, and model packages
├── training/        # Trainer, losses, metrics, evaluation, checkpoints
├── inference/       # RGB/PIL and checkpoint-backed prediction
└── ui/              # Optional Gradio interface

notebooks/data_exploration/  # Reproducible exploration and experiment notebooks
src/scripts/                 # FiveK dataset download utilities
tests/                       # Package unit tests
data/                        # Local datasets and metadata; not committed
outputs/                     # Local experiment and checkpoint outputs
tmp/                         # Optional temporary working files
```

## Requirements

- Windows or Linux
- Python 3.11 or newer
- PyTorch, including CUDA support when using an NVIDIA GPU
- FiveK dataset data and the original Lightroom catalog for metadata extraction
- LittleCMS 2 for the notebook's 16-bit ICC conversion path

The core project dependencies are declared in `pyproject.toml`. PyTorch and Gradio are environment-specific optional dependencies and may need separate installation depending on your platform.

## Setup

Create and activate a virtual environment.

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -e ".[dev]"
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -e ".[dev]"
```

Install a PyTorch build appropriate for the machine:

```powershell
python -m pip install torch torchvision
```

For CUDA-enabled PyTorch, use the command generated for the local CUDA driver and operating system at the official PyTorch installation page.

Install the optional Gradio interface:

```powershell
python -m pip install -e ".[ui]"
```

## Tests

Run the package tests without downloading FiveK data:

```powershell
python -m pytest -q
```

Run a selected test module:

```powershell
python -m pytest tests/test_unet.py -q
python -m pytest tests/test_normalization_and_splitting.py -q
```

Format and lint when Ruff is configured:

```powershell
ruff check src tests
ruff format --check src tests
```

## Dataset setup

The repository uses a separate cloned utility and local datasets. Dataset downloads are intentionally separate from package installation.

The existing utility is expected at:

```text
third_party/fivek_utils/
```

A nine-image pilot download is available through:

```powershell
python src/scripts/download_fivek_pilot.py
```

A configurable subset can be downloaded with deterministic selection:

```powershell
python src/scripts/download_fivek_subset.py --train 200 --val 50 --test 100 --workers 4
```

For the complete official split:

```powershell
python src/scripts/download_fivek_subset.py --train 3500 --val 500 --test 1000 --workers 6
```

The utility-based full downloader is also available:

```powershell
python src/scripts/download_fivek_full.py
```

Preview downloader help before changing the download:

```powershell
python src/scripts/download_fivek_subset.py --help
python src/scripts/download_fivek_full.py --help
python src/scripts/download_fivek_pilot.py --help
```

These scripts should be run only by a user who has obtained the dataset and has appropriate storage and network access. Do not run a full download as an environment validation step.

## Notebooks

Launch Jupyter:

```powershell
python -m pip install ipykernel
python -m ipykernel install --user --name colorengarde --display-name "Color En Garde"
jupyter notebook notebooks/data_exploration
```

Recommended notebook sequence:

1. `01_lrcat_exploration.ipynb`
2. `02_develop_parameter_mapping.ipynb`
3. `02B_full_catalog_develop_parameter_survey.ipynb`
4. `03_dataset_manifest_integration.ipynb`
5. `04_image_preprocessing.ipynb`
6. `05_pytorch_dataset_dataloader.ipynb`
7. `06_color_pipeline_validation.ipynb`
8. `07_unet_architecture_and_training.ipynb`
9. `08_conditioned_full_training_and_evaluation.ipynb`
10. `09_semantic_conditioned_full_training_and_evaluation.ipynb`

Notebook 08 must use held-out test data only for final evaluation; validation data is used for model selection. It is a thin driver over the package: manifests are validated with `colorengarde.data`, the dataset/model/loss/trainer come from `colorengarde.data.dataset`, `colorengarde.models`, and `colorengarde.training`, and every hyperparameter is read from `conf/train.yaml`. Notebook 09 repeats the same protocol with a frozen SegFormer prior fused into the first U-Net stage; keep both runs' artifacts so the paired comparison is possible. Both are config-driven — `conf/train.yaml` for 08, `conf/train_semantic.yaml` for 09, identical except `architecture`, `output_dir` and the W&B run name.

## Experiment configuration

Run settings live in `conf/train.yaml` (same layout as the TRACERS project: an
`experiment` block plus a `hyperparams` block). The schema is a structured
OmegaConf config, so unknown keys and wrong types fail loudly.

```python
from colorengarde.training.config import load_experiment_config

spec = load_experiment_config("conf/train.yaml")  # or a bare name: "train"
spec.experiment.num_epochs        # run-level
spec.experiment.wandb.enabled     # W&B switch
spec.hyperparams.learning_rate    # model/optimisation
```

The YAML is merged onto the dataclass defaults (`ExperimentSpec`), so a partial
file is valid. Validate and echo the resolved config with:

```powershell
colorengarde-train --config conf/train.yaml
colorengarde-train --config conf/train.yaml --num-epochs 5 --wandb
```

## Training API

The reusable trainer is available from `colorengarde.training`:

```python
from colorengarde.training import FiveKTrainer, load_experiment_config

spec = load_experiment_config("conf/train.yaml")

trainer = FiveKTrainer(
    model=model,
    optimizer=optimizer,
    train_loader=train_loader,
    validation_loader=validation_loader,
    device="cuda",
    config=spec.hyperparams,      # also accepts a dict or the YAML path
    experiment=spec.experiment,   # num_epochs, output_dir, wandb settings
)

experiment_metadata = trainer.fit()
```

Passing `config="conf/train.yaml"` (a path) fills both blocks. `output_dir=` still
overrides `experiment.output_dir`. The trainer handles:

- masked L1 training and validation;
- AMP where available;
- gradient clipping;
- learning-rate scheduling;
- early stopping;
- validation-based best-checkpoint selection;
- per-epoch history (`masked_l1`, `psnr`, `learning_rate`, `epoch_seconds`);
- experiment metadata JSON export;
- optional Weights & Biases logging.

Test/evaluation should remain separate from model-selection logic.

### Weights & Biases

Set `experiment.wandb.enabled: true` in the YAML (or pass `--wandb`) and install
the extra:

```powershell
pip install -e .[experiment]
wandb login
```

Logged per epoch: `train/masked_l1`, `train/psnr`, `val/masked_l1`, `val/psnr`,
`val/best_masked_l1`, `metrics/learning_rate`, `time/*`, plus an
input | target | prediction image panel every `image_interval` epochs. The run
config records both blocks of the YAML, the best epoch/loss go to the run summary,
and the run URL is written to `experiment_metadata.json` and the checkpoint.

`wandb.mode` accepts `online`, `offline`, or `disabled`; self-hosted instances use
`WANDB_BASE_URL` (this machine is already logged in to the Forge instance via
`~/netrc`):

```powershell
$env:WANDB_BASE_URL = "https://api.forge.coreweave.com"; colorengarde-train --config conf/train.yaml
```


## Model package

A compatible checkpoint should include the model state and metadata for:

- architecture name and dimensions;
- seven preference names and normalization statistics;
- expert A-E mapping;
- preprocessing and control-schema versions;
- image size and training configuration;
- manifest/split identifiers and random seed.

Save a package with:

```python
from colorengarde.models.package import save_model_package

save_model_package("outputs/best_checkpoint.pt", model, {
    "base_channels": 16,
    "patch_size": 256,
    "maximum_image_dimension": 1024,
    "preference_mean": mean.tolist(),
    "preference_std": std.tolist(),
})
```

Load a compatible package with:

```python
from colorengarde.models.package import load_model_package

model, package = load_model_package("outputs/best_checkpoint.pt", device="cpu")
```

## Inference API

Already-rendered RGB PIL or NumPy images can be graded with:

```python
from colorengarde.inference.predictor import ColorGrader

grader = ColorGrader("outputs/best_checkpoint.pt", device="cuda")
result = grader.predict(
    image,
    preferences={
        "pref_exposure": 0.2,
        "pref_contrast": 5.0,
        "pref_temperature": 5500.0,
        "pref_tint": 0.0,
        "pref_shadows": 10.0,
        "pref_vibrance": 5.0,
        "pref_saturation": 0.0,
    },
    expert="A",
)
```

JPEG/PNG inputs are ordinary RGB images. They are not equivalent to raw DNG inputs unless the project documents and validates a compatible preprocessing path.

## Gradio UI

Launch the UI with the standard checkpoint:

```powershell
colorengarde-ui --checkpoint outputs/best_checkpoint.pt --host 127.0.0.1 --port 7860
```

To expose both model variants in a model selector, also provide the semantic package:

```powershell
colorengarde-ui --checkpoint outputs/best_model_package.pt --semantic-checkpoint outputs/checkpoints/best_semantic_model_package.pt
```

To add the image-only baseline (Notebook 07.5) to the selector as well:

```powershell
colorengarde-ui `
  --checkpoint outputs/checkpoints/best_model_package.pt `
  --image-only-checkpoint outputs/checkpoints/best_image_only_model.pt
```

To add the expert-only baselines as well (Notebook 07.6 plain, Notebook 08.1 with the
frozen SegFormer prior):

```powershell
colorengarde-ui `
  --checkpoint outputs/checkpoints/best_model_package.pt `
  --expert-only-checkpoint outputs/checkpoints/best_expert_only_model.pt `
  --expert-semantic-checkpoint outputs/checkpoints/best_expert_semantic_model.pt
```

To add the SegFormer-encoder model (Notebook 10, M7), which keeps the sliders and the
expert selector and is labelled **SegFormer U-Net**:

```powershell
colorengarde-ui `
  --checkpoint outputs/checkpoints/best_model_package.pt `
  --segformer-unet-checkpoint outputs/checkpoints/best_segformer_unet_package.pt
```

Or through Python:

```powershell
python -m colorengarde.ui.gradio_app --checkpoint outputs/best_checkpoint.pt --semantic-checkpoint outputs/checkpoints/best_semantic_model_package.pt
```

At least one checkpoint must be supplied. A package whose `architecture_name` is
A package is always labelled by what its model consumes: `image_only_unet` → **Image-only baseline**,
`expert_conditioned_unet` → **Expert-only baseline**, `expert_semantic_conditioned_unet` →
**Expert-only semantic**, even when passed via `--checkpoint`.

The UI accepts:

- an RGB image;
- a standard, semantic, image-only, or expert-only model package (any checkpoint flag);
- Exposure;
- Contrast;
- Temperature;
- Tint;
- Shadows;
- Vibrance;
- Saturation.

One click generates all five expert renditions (A–E) side by side; the expert
profile is never chosen one at a time. When a semantic checkpoint is loaded, the
UI also shows an illustrative ADE20k argmax panel computed by the checkpoint's
frozen SegFormer branch, with the largest segments labeled by class name and area
share. That panel describes the pretrained segmenter's view of the photograph; it
is not FiveK ground truth and does not show which regions the enhancement model
edits.

Selecting the **image-only baseline** changes the interface deliberately: that model has
no preference or expert inputs, so the Develop sliders are disabled, the button becomes
"Generate rendition", and one image is produced instead of five. Selecting the
**expert-only baseline** disables the sliders too, but keeps all five expert renditions,
because the expert id is a real input there. The **expert-only semantic** package behaves
the same way and additionally runs the frozen SegFormer prior. The comparison viewer
then shows that single rendition with the A–E chips hidden and a matching tag, and the
status line states that those controls had no effect. The sliders re-enable as soon as a
conditioned model is selected again.

The UI starts only as designed by the available checkpoints and dependencies. Missing checkpoints are reported without silently inventing model weights.

## CLI entry points

The package defines these project scripts:

```text
colorengarde-ui
colorengarde-train
colorengarde-infer
```

After editable installation, list or inspect them by running:

```powershell
colorengarde-ui --help
colorengarde-train --help
colorengarde-infer --help
```

## Data safety

- Never overwrite downloaded DNGs or TIFFs.
- Open `fivek.lrcat` read-only.
- Do not duplicate the original DNG archive as working data.
- Keep all expert variants of one source in the same train/validation/test split.
- Fit normalization only on training source records.
- Preserve ineligible manifest rows for audits.
- Do not claim exact Lightroom parity or causal slider effects.

## Current status

The modular package foundations are implemented and package tests pass. The remaining milestones are:

- complete the record-level pilot and full-catalog settings manifest;
- finish notebook migration to reusable package modules;
- validate aligned/common-color preprocessing;
- run and validate preference/expert-conditioned training;
- evaluate condition sensitivity and held-out test performance;
- package a real trained checkpoint;
- validate tiled or resized full-resolution inference.

## License and dataset terms

MIT-Adobe FiveK and catalog/archive contents remain subject to their original licensing and access terms. Repository code does not supersede those terms.
