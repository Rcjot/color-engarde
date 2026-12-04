# Project Progress — Notebooks 08 and 09

**Reconciled:** 2026-12-04

## Summary

The project has completed its first reproducible full-subset training and held-out evaluation runs for two related architectures:

1. **Notebook 08 — `ConditionedUNet`**: a compact FiLM-conditioned U-Net receiving the source RGB image, seven normalized Lightroom preferences, and expert identity A–E.
2. **Notebook 09 — `SemanticConditionedUNet`**: the same U-Net with a frozen SegFormer-B0 ADE20k semantic prior fused into the first encoder stage.

Both runs used the same manifests, source-grouped split, 256×256 patches, batch size 4, learning-rate schedule, random seed, masked-L1 loss, and checkpoint-selection rule. The test split was evaluated only after validation had selected the best checkpoint.

This is evidence for the available subset and preprocessing configuration, not evidence of generalization to the full FiveK dataset or arbitrary photographs.

## Dataset and split

The two experiments used 966 eligible expert/source pairs from 198 source photographs:

| Split      | Source photographs | Eligible pairs |
| ---------- | -----------------: | -------------: |
| Train      |                126 |            614 |
| Validation |                 32 |            158 |
| Test       |                 40 |            194 |
| **Total**  |            **198** |        **966** |

All renditions of a source photograph remained in the same partition.

The preference vector remained fixed to:

1. `pref_exposure`
2. `pref_contrast`
3. `pref_temperature`
4. `pref_tint`
5. `pref_shadows`
6. `pref_vibrance`
7. `pref_saturation`

## Notebook 08 — plain conditioned U-Net

### Architecture

The baseline model is a compact FiLM-conditioned U-Net with:

- 16 base channels;
- a seven-input preference MLP;
- a learned five-class expert embedding;
- one shared joint condition representation;
- FiLM modulation at the U-Net encoder stages and bottleneck;
- masked-L1 reconstruction loss;
- approximately 2.041 million trainable parameters.

### Training result

- Maximum epochs: 80
- Learning rate: `2e-4`
- Weight decay: `1e-5`
- AMP: enabled on CUDA
- Best epoch: 62
- Best validation masked L1: **0.085038**

Training and validation losses decreased substantially over the run. The best checkpoint was retained according to validation masked L1 rather than test performance.

### Held-out test result

- Test masked L1: **0.084386**
- Test masked PSNR: **20.0388 dB**
- Test pairs: 194

The test metrics confirm reconstruction performance on source photographs withheld from training and checkpoint selection. They do not establish aesthetic preference or object-aware editing quality.

### Artifacts

- `outputs/experiments/notebook08_conditioned_full_training/training_history.csv`
- `outputs/experiments/notebook08_conditioned_full_training/test_per_sample_metrics.csv`
- `outputs/experiments/notebook08_conditioned_full_training/test_prediction_preview_offset0_n5.png`
- `outputs/experiments/notebook08_conditioned_full_training/experiment_summary.json`
- `outputs/best_checkpoint.pt`
- `outputs/best_model_package.pt`

## Notebook 09 — SegFormer-augmented conditioned U-Net

### Architecture

Notebook 09 changes only the model branch: it uses the same FiLM-conditioned U-Net, but adds:

- frozen `nvidia/segformer-b0-finetuned-ade-512-512` SegFormer-B0 weights;
- a semantic resize to 512×512;
- ADE20k class probabilities projected into the U-Net channel width;
- concatenation with the first encoder feature stage before FiLM;
- 3,752,694 frozen SegFormer parameters;
- 2,044,131 trainable parameters.

The SegFormer branch is frozen and forced to evaluation mode. It supplies image features but has no FiveK semantic target, semantic mask loss, or object-level supervision.

### Training result

- Maximum epochs: 80
- Learning rate: `2e-4`
- Weight decay: `1e-5`
- AMP: enabled on CUDA
- Best epoch: 54
- Best validation masked L1: **0.085874**

### Held-out test result

- Test masked L1: **0.103028**
- Test masked PSNR: **18.4743 dB**
- Test pairs: 194

### Semantic package and deployment

Notebook 09 saved and reloaded a semantic deployment package through the project package API. Its package file is:

- `outputs/checkpoints/best_semantic_model_package.pt`

The package includes the semantic architecture name, SegFormer model name and input size, preference order, expert mapping, normalization statistics, and image-dimension configuration.

## Direct Notebook 08 / Notebook 09 comparison

| Metric                    | Notebook 08 | Notebook 09 | Delta 09 − 08 |
| ------------------------- | ----------: | ----------: | ------------: |
| Trainable parameters      |   2,041,139 |   2,044,131 |        +2,992 |
| Best epoch                |          62 |          54 |            −8 |
| Best validation masked L1 |    0.085038 |    0.085874 |     +0.000836 |
| Test masked L1            |    0.084386 |    0.103028 |     +0.018642 |
| Test masked PSNR          |  20.0388 dB |  18.4743 dB |    −1.5645 dB |
| Expert A test L1          |    0.080674 |    0.100680 |     +0.020006 |
| Expert E test L1          |    0.084517 |    0.101046 |     +0.016529 |
| Mean epoch time           |     41.34 s |     66.36 s |      +25.02 s |

The semantic run was worse on validation and substantially worse on the held-out test split. It also required about 60% more average epoch time. The only architectural variable was the SegFormer prior, and all other listed run settings were intended to match.

## Interpretation

### Verified

- The plain conditioned U-Net completed training and selected a checkpoint by held-out-source validation performance.
- The held-out test split produced a 0.084386 masked L1 and 20.0388 dB masked PSNR.
- The semantic model's branch was implemented, froze SegFormer as intended, and produced a deployable package.
- The model comparison run is more detailed and slower, but did not improve reconstruction.

### Strongly indicated

- The frozen ADE20k prior did not provide useful transferable information for this subset and reconstruction loss.
- The simpler FiLM U-Net is the better validated baseline in the measured setting.
- Expert and preference conditioning remain connected to the model forward pass and were preserved in both architectures.

### Not established

- Object-aware or semantically aware photo editing.
- Perceptually superior color grading.
- Generalization to full FiveK, full-resolution inference, or unseen cameras and genres.
- Causal control of individual Develop sliders.
- That changing preferences or expert IDs gives physically meaningful output adjustments for every source photograph.
- Broad transfer of the ADE20k segmentation features to FiveK image enhancement.

Masked L1 and PSNR are pixel-level metrics. Visual previews and qualitative inspection remain necessary for assessing color, tone, and artifacts.

## Decision

**Keep the plain `ConditionedUNet` as the baseline.**

Notebook 09 does not meet the adoption rule: it was not better on validation and was worse on the held-out test split. Its extra checkpoint/package storage and runtime cost are not justified by these results.

The semantic architecture should remain available for isolated future work, but it should not replace the plain conditioned U-Net as the current default checkpoint.

## Remaining work

1. Reconcile and update older status documents whose Notebook 08/09 sections are stale or describe future plans.
2. Inspect the Notebook 08 and Notebook 09 test previews and per-sample/per-expert distributions, not just aggregate metrics.
3. Add explicit preference-sensitivity and expert-sensitivity results to the evaluated baseline.
4. Compare against the image-only baseline using the same eligible subset and source split.
5. Audit whether the subset subset/manifests are representative enough for claims beyond the pilot-scale experiment.
6. Complete full-catalog record-level metadata export and the full FiveK split preparation.
7. Establish a storage-conscious full-resolution or patch preprocessing policy.
8. Package the selected plain conditioned checkpoint with the exact preprocessing and normalization configuration.
9. Validate end-to-end DNG or supported-RGB inference on a real new photograph.
10. Retain the Notebook 09 comparison as a negative/diagnostic architecture experiment rather than an adopted model.
