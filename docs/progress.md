# CSC173 Deep Computer Vision Project Progress Report

**Student:** [Your Name], [ID]  
**Date:** 2026-12-04  
**Repository:** [https://github.com/yourusername/CSC173-DeepCV-YourLastName](https://github.com/yourusername/CSC173-DeepCV-YourLastName)

## 📊 Current Status

| Milestone                        | Status       | Notes                                                                                                                                   |
| -------------------------------- | ------------ | --------------------------------------------------------------------------------------------------------------------------------------- |
| Dataset Preparation              | ✅ Completed | 966 eligible expert/source pairs from 198 source photographs were prepared and grouped by source for training, validation, and testing. |
| Initial Training                 | ✅ Completed | Notebook 08 plain FiLM-conditioned U-Net trained for 80 epochs maximum; best validation checkpoint occurred at epoch 62.                |
| Semantic Architecture Experiment | ✅ Completed | Notebook 09 SegFormer-augmented U-Net trained for 80 epochs maximum; best validation checkpoint occurred at epoch 54.                   |
| Baseline Evaluation              | ✅ Completed | Notebook 08 held-out test masked L1: 0.084386; masked PSNR: 20.0388 dB.                                                                 |
| Architecture Comparison          | ✅ Completed | Notebook 09 was worse than Notebook 08 on validation and test metrics, so the plain conditioned U-Net remains the baseline.             |
| Model Fine-tuning                | ⏳ Pending   | Preference/expert sensitivity, ablation studies, and full-dataset fine-tuning remain.                                                   |

## 1. Dataset Progress

- **Total source photographs:** 198 in the executed subset
- **Eligible expert/source pairs:** 966
- **Train/Val/Test split:** 614/158/194 pairs; 126/32/40 source photographs
- **Classes implemented:** Five categorical expert identities: A, B, C, D, and E
- **Preprocessing applied:** RAW-pair preprocessing, DNG rendering, expert TIFF target loading, aligned/cropped RGB pairs, validity masks, and synchronized 256×256 crops
- **Preference vector:** Seven normalized Lightroom Develop values in fixed order: Exposure, Contrast, Temperature, Tint, Shadows, Vibrance, and Saturation
- **Split policy:** Every expert rendition from a source photograph remained in the same train, validation, or test partition

**Sample test prediction — Notebook 08:**

![Notebook 08 Test Prediction](../outputs/experiments/notebook08_conditioned_full_training/test_prediction_preview_offset0_n5.png)

**Sample test prediction — Notebook 09:**

![Notebook 09 Test Prediction](../outputs/experiments/notebook09_semantic_conditioned_full_training/test_prediction_preview_offset0_n5.png)

## 2. Training Progress

### Notebook 08 — FiLM-Conditioned U-Net

- **Architecture:** Compact U-Net with preference MLP, expert embedding, and FiLM modulation
- **Patch size:** 256×256
- **Batch size:** 4
- **Learning rate:** `2e-4`
- **Weight decay:** `1e-5`
- **Random seed:** 42
- **Loss:** Validity-mask-weighted L1
- **Trainable parameters:** 2,041,139
- **Best checkpoint:** Epoch 62
- **Maximum epochs:** 80

**Training Curves — Notebook 08:**

Training-history and validation curves were recorded in:

- `../outputs/experiments/notebook08_conditioned_full_training/training_history.csv`

The training loss decreased substantially, and validation L1 reached its minimum at epoch 62. The checkpoint was selected using validation masked L1, before test evaluation.

### Notebook 09 — SegFormer-Augmented U-Net

- **Architecture:** Notebook 08 U-Net plus frozen `nvidia/segformer-b0-finetuned-ade-512-512` ADE20k features
- **Frozen SegFormer parameters:** 3,752,694
- **Trainable parameters:** 2,044,131
- **Best checkpoint:** Epoch 54
- **Maximum epochs:** 80

**Training Curves — Notebook 09:**

Training-history and validation curves were recorded in:

- `../outputs/experiments/notebook09_semantic_conditioned_full_training/training_history.csv`

The semantic branch remained frozen and used only its projected segmentation probabilities in the U-Net branch.

### Architecture Comparison

| Metric                    | Notebook 08 — Plain FiLM U-Net | Notebook 09 — SegFormer + FiLM U-Net | Delta (09 − 08) |
| ------------------------- | -----------------------------: | -----------------------------------: | --------------: |
| Trainable parameters      |                      2,041,139 |                            2,044,131 |          +2,992 |
| Best epoch                |                             62 |                                   54 |              −8 |
| Best validation masked L1 |                       0.085038 |                             0.085874 |       +0.000836 |
| Test masked L1            |                       0.084386 |                             0.103028 |       +0.018642 |
| Test masked PSNR          |                     20.0388 dB |                           18.4743 dB |      −1.5645 dB |
| Expert A test L1          |                       0.080674 |                             0.100680 |       +0.020006 |
| Expert E test L1          |                       0.084517 |                             0.101046 |       +0.016529 |
| Mean epoch time           |                        41.34 s |                              66.36 s |        +25.02 s |

**Current Metrics — Notebook 08:**

| Metric             | Train/Validation Result | Held-out Test Result |
| ------------------ | ----------------------- | -------------------- |
| Masked L1          | 0.085038 at epoch 62    | 0.084386             |
| Masked PSNR        | 19.9956 dB at epoch 62  | 20.0388 dB           |
| Eligible pairs     | 614 / 158               | 194                  |
| Source photographs | 126 / 32                | 40                   |

Masked L1 and PSNR are reconstruction metrics, not complete measures of perceptual color-grading quality.

## 3. Challenges Encountered & Solutions

| Issue                                                                              | Status                             | Resolution                                                                                                                               |
| ---------------------------------------------------------------------------------- | ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Metadata and image records could be mixed between catalogs and processed manifests | ✅ Fixed                           | Manifest joins were validated by sample ID and source/expert identity.                                                                   |
| Source-image leakage across train/validation/test                                  | ✅ Fixed                           | A source-grouped split keeps all expert renditions for one photograph in one partition.                                                  |
| Preference values may be missing or non-numeric                                    | ✅ Fixed                           | Individual records were retained in metadata manifests but filtered at Dataset construction by eligibility and finite preference values. |
| CUDA memory constraints                                                            | ✅ Managed                         | Used 256×256 patches, batch size 4, 16 base channels, AMP, and gradient clipping.                                                        |
| Validation and test normalization leakage                                          | ✅ Fixed                           | Preference normalization uses training-source statistics only.                                                                           |
| Frozen semantic branch not improving reconstruction                                | ✅ Resolved for this project stage | Notebook 09 was rejected for adoption; the plain FiLM U-Net remains the baseline.                                                        |
| Runtime cost of SegFormer                                                          | ✅ Resolved for this project stage | Notebook 09 averaged 25 seconds more per epoch, providing no measured benefit.                                                           |
| Full FiveK storage and preprocessing scale                                         | ⏳ Ongoing                         | Pilot storage and full-dataset policy still require a storage-conscious 1024/1536-pixel or patch-based design.                           |
| Full-resolution inference                                                          | ⏳ Pending                         | Deployment support must be validated before claiming arbitrary high-resolution input support.                                            |

## 4. Next Steps (Before Final Submission)

- [ ] Inspect Notebook 08 and Notebook 09 visual previews and per-expert/per-source metrics
- [ ] Add preference-sensitivity tests while holding the input photograph fixed
- [ ] Add expert-sensitivity tests while holding preferences and input fixed
- [ ] Compare the plain conditioned U-Net with an image-only U-Net using the same split
- [ ] Run additional ablations for preference-only and expert-only conditioning
- [ ] Complete full-catalog record-level metadata extraction
- [ ] Finalize storage-conscious preprocessing for the full dataset
- [ ] Generate and validate the full train/validation/test manifest
- [ ] Train and evaluate the plain baseline on the full dataset
- [ ] Package the selected checkpoint with normalization, preference order, expert mapping, and preprocessing configuration
- [ ] Validate end-to-end inference on a new supported photograph
- [ ] Record a demo video showing input, preferences, expert selection, and generated output
- [ ] Write the final README with final datasets, metrics, artifacts, limitations, and instructions

## 5. Current Interpretation and Limitations

- Notebook 08 is the current adopted baseline because it performed better than Notebook 09 on both validation and held-out test metrics.
- Notebook 09 is retained as a documented negative architecture comparison, not as a production model.
- The subset contains 198 source photographs, so these results do not yet establish broad generalization.
- Masked-L1/PSNR metrics do not fully measure aesthetic quality or preference satisfaction.
- Visual previews and condition-sensitivity tests are required before interpreting the model as semantically or physically meaningful.
- The subset models should not yet be presented as full Lightroom replacements or as causal demonstrations of individual slider effects.

## 6. Saved Artifacts

- Notebook 08 checkpoint: `../outputs/best_checkpoint.pt`
- Notebook 08 deployment package: `../outputs/best_model_package.pt`
- Notebook 08 history: `../outputs/experiments/notebook08_conditioned_full_training/training_history.csv`
- Notebook 08 test metrics: `../outputs/experiments/notebook08_conditioned_full_training/test_per_sample_metrics.csv`
- Notebook 08 summary: `../outputs/experiments/notebook08_conditioned_full_training/experiment_summary.json`
- Notebook 09 semantic checkpoint: `../outputs/experiments/notebook09_semantic_conditioned_full_training/best_semantic_conditioned_unet.pt`
- Notebook 09 deployment package: `../outputs/checkpoints/best_semantic_model_package.pt`
- Notebook 09 history: `../outputs/experiments/notebook09_semantic_conditioned_full_training/training_history.csv`
- Notebook 09 test metrics: `../outputs/experiments/notebook09_semantic_conditioned_full_training/test_per_sample_metrics.csv`
- Notebook 09 summary: `../outputs/experiments/notebook09_semantic_conditioned_full_training/experiment_summary.json`
- Direct 08/09 comparison: `../outputs/experiments/notebook09_semantic_conditioned_full_training/notebook08_vs_notebook09_comparison.csv`
