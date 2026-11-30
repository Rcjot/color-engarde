# Notebook Documentation

## Project Overview

This project explores supervised image-to-image learning for automatic photo color grading using the MIT-Adobe FiveK dataset.

The model receives an original photograph, seven Lightroom Develop preferences, and an expert identity. It predicts an edited RGB photograph resembling the corresponding expert rendition:

\[
\hat{Y}=f_\theta(X,P,E)
\]

Where:

- \(X\): original RGB photograph rendered from its DNG.
- \(P\): seven numerical Lightroom Develop preferences.
- \(E\): expert identity (A, B, C, D, or E).
- \(\hat{Y}\): predicted expert-edited RGB photograph.
- \(Y\): corresponding expert-edited TIFF-derived target.

The current model is a U-Net-based image-to-image architecture with an MLP preference encoder, a learned expert embedding, and FiLM-style feature conditioning. It predicts the complete output image in one forward pass; it is not an autoregressive pixel-generation model.

This document distinguishes pilot work that has actually been run from the updated full-dataset pipeline that still needs to be executed.

---

## Dataset and metadata workflow

### Dataset sources

Two resources have separate roles:

1. The existing Lightroom catalog (`fivek.lrcat`) supplies source/expert mappings and active Develop/XMP metadata.
2. The `MITAboveFiveK` utility supplies the working DNG and expert TIFF files used for preprocessing.

Keep the existing nine-image pilot separate from the full image download:

```text
data/
├── fivek_pilot/
│   └── MITAboveFiveK/        # existing nine-image debug subset
└── fivek_full/
    └── MITAboveFiveK/        # train + val + test; 5,000 sources
```

The utility-managed full dataset is expected to contain 5,000 DNGs and five expert TIFF renditions per source (up to 25,000 TIFF targets). Its directory layout includes `raw/` and `processed/tiff16_a/` through `processed/tiff16_e/`.

### Full download script

**Recommended file:** `src/scripts/download_fivek_full.py`

The script should instantiate `MITAboveFiveK` for all three standard splits using the same `data/fivek_full` root:

| Split | Expected source photographs |
|---|---:|
| `train` | 3,500 |
| `val` | 500 |
| `test` | 1,000 |
| **Total** | **5,000** |

It requests experts `a` through `e`. The utility's split argument is `val` (not `validation`). Existing local files are skipped by the utility, so rerunning the script can resume a partially completed download. The script checks each split count and checks that the combined basenames are unique.

Keep `src/scripts/download_fivek_pilot.py` for the `debug` split. Do not point the full download at `data/fivek_pilot`.

Run from the project root:

```bash
python src/scripts/download_fivek_full.py
```

The download step and full-catalog metadata extraction are independent: both can be run without the other. Notebook 03 requires both outputs before it can build the full manifest.

---

## Notebook 01 — Lightroom Catalog Exploration

**File:** `01_lrcat_exploration.ipynb`  
**Purpose:** Understand the SQLite catalog schema and determine how original photographs, virtual copies, expert collections, and metadata are represented.

Main responsibilities:

- Inspect catalog tables and relationships between Lightroom images, source files, and virtual copies.
- Identify the collections corresponding to experts A–E.
- Investigate where Develop settings and XMP metadata are stored.

**Output:** A working understanding of the catalog relationships required to map expert edits to FiveK source photographs.  
**Status:** Completed.

## Notebook 02 — Develop Parameter Mapping (pilot)

**File:** `02_develop_parameter_mapping.ipynb`  
**Purpose:** Explore the pilot catalog/XMP mapping and extract active Develop settings for the pilot source photographs.

Main responsibilities:

- Decode XMP metadata stored in the catalog.
- Parse RDF descriptions and identify active Develop settings.
- Associate Lightroom records with expert collection membership.
- Audit missing or ambiguous settings rather than assuming every stored XMP value represents an active edit.

**Output:** Pilot audit and extracted Develop settings. The full-catalog record-level extraction is now handled by the updated Notebook 02B.  
**Status:** Completed for the pilot; not the source for the full-catalog export.

## Notebook 02B — Full Catalog Develop-Settings Survey and Record-Level Export

**File:** `02B_full_catalog_develop_parameter_survey.ipynb`  
**Updated file:** `02B_full_catalog_develop_parameter_survey_updated.ipynb`

**Purpose:** Inspect the full A–E Lightroom expert collections and export one row for each unique `(source photograph, expert, Lightroom image)` catalog mapping. This notebook is catalog-only; it does not require the full DNG/TIFF download.

Main responsibilities:

- Read the catalog in read-only mode.
- Resolve expert identity from Lightroom collection membership, not from virtual-copy `copyName` alone.
- Parse XMP and accept an active Develop settings block only when exactly one RDF description is marked `crs:HasSettings=True`.
- Preserve the complete active Develop-settings dictionary.
- Extract the seven numeric preference values and record missing/non-numeric values explicitly.
- Preserve non-unique catalog mappings and duplicate membership diagnostics rather than silently treating them as unique.
- Generate aggregate coverage, mapping-quality, property-inventory, and record-level audit reports.

### Seven-control preference vector

The model's initial preference order is fixed as:

1. Exposure (`pref_exposure`)
2. Contrast (`pref_contrast`)
3. Temperature (`pref_temperature`)
4. Tint (`pref_tint`)
5. Shadows (`pref_shadows`)
6. Vibrance (`pref_vibrance`)
7. Saturation (`pref_saturation`)

A record is catalog-side eligible only if its source/expert mapping is unique, its active settings are valid, and all seven controls are numeric and finite. Notebook 03 adds the image-pair availability requirement.

### Important previously measured aggregate results

The earlier full-catalog aggregate survey found 25,000 expected expert renditions, with 24,204 valid active-settings records and 796 missing or unusable records:

| Expert | Valid active settings |
|---|---:|
| A | 4,276 / 5,000 |
| B | 5,000 / 5,000 |
| C | 5,000 / 5,000 |
| D | 4,928 / 5,000 |
| E | 5,000 / 5,000 |

These are prior aggregate survey results. They do not mean the updated record-level export has already been generated. Do not exclude Experts A or D wholesale; eligibility is determined per rendition.

### Required outputs

Default output directory: `data/metadata/full_catalog_develop_survey/`

- `catalog_record_level_develop_metadata.csv` — record-level rows, seven `pref_*` columns, and `develop_settings_json`.
- `catalog_record_level_develop_metadata.jsonl` — same record-level information, with `develop_settings` as a nested JSON object.
- `catalog_record_level_metadata_summary.csv` — per-expert counts for records, valid active settings, complete seven-control vectors, and catalog-side eligibility.
- `catalog_image_expert_audit.csv` and additional aggregate audit CSVs.
- `full_catalog_survey_summary.json` — run scope and export summary.

**Status:** Updated to produce the full record-level export; must still be run against the local `fivek.lrcat` to generate the files above.

## Notebook 03 — Full Dataset Manifest Integration

**File:** `03_dataset_manifest_integration.ipynb`  
**Updated file:** `03_dataset_manifest_integration_updated.ipynb`

**Purpose:** Join the new 02B record-level catalog export with the full utility-managed DNG and Expert A–E TIFF inventory.

Default inputs:

- Dataset root: `data/fivek_full/MITAboveFiveK/`
- DNG directory: `raw/`
- Expert TIFF directories: `processed/tiff16_a/` through `processed/tiff16_e/`
- Catalog metadata: `data/metadata/full_catalog_develop_survey/catalog_record_level_develop_metadata.csv`

Main responsibilities:

- Match each catalog source/expert record to exactly one DNG and exactly one expert TIFF using the normalized source filename stem and expert letter.
- Check that the catalog mapping is unique.
- Attach active Develop settings and the seven preference fields.
- Preserve unresolved records and explicit blocking reasons.
- Determine final conditioned-training eligibility using both catalog-side metadata and DNG/TIFF availability.
- Export the integrated CSV and JSONL manifests.

**Output:**

- `data/metadata/manifests/fivek_full_manifest.csv`
- `data/metadata/manifests/fivek_full_manifest.jsonl`

The manifest is expected to retain records that are ineligible, with reasons recorded. A filename match or file-existence check alone does not prove pixel-level correspondence between Lightroom settings and the TIFF; image alignment and visual validation remain part of the preprocessing stage.

**Pilot result from the earlier version:** 9 source photographs, 45 potential source/expert pairs, and 43 eligible conditioned-training renditions. Two Expert A rows were ineligible because valid active Develop settings were unavailable.

**Status:** Updated to consume the new 02B record-level CSV and the full dataset folders. The full run is pending; run it only after both 02B export and full image download are complete.

## Notebook 04 — Image Preprocessing

**File:** `04_image_preprocessing.ipynb`

**Purpose:** Convert the original DNG photographs and expert TIFFs into consistent, aligned image pairs suitable for training.

Main responsibilities:

- Render each unique source DNG once into an RGB input image.
- Convert expert TIFF targets into a common RGB color representation.
- Align each expert target with its source input.
- Save validity masks for pixels affected by alignment boundaries.
- Write a preprocessed manifest containing the processed paths and preprocessing status.

### Pilot results and full-dataset storage blocker

The pilot processed 9 unique inputs and 45 expert targets, with a mean valid-pixel ratio of approximately 99.29%. At the current full-resolution settings, the pilot consumed approximately 2.70 GiB:

- Inputs: approximately 451.59 MiB.
- Targets: approximately 2,300.21 MiB.
- Masks and previews: approximately 8.72 MiB.

A simple linear extrapolation to 5,000 source photographs is approximately 1.46 TiB of processed outputs. This is a rough estimate, not a guaranteed final size, but it is too large to proceed with the current full-resolution output policy on the available storage.

### Required update before full preprocessing

Test a storage-conscious 16-bit preprocessing policy on the existing pilot before processing all 5,000 sources. Compare maximum image dimensions such as 1024 and 1536 pixels, resizing inputs, aligned targets, and masks consistently (use nearest-neighbor interpolation for masks). Keep the current training crop behavior separate from this stored-image resolution decision.

Notebook 04 must also be pointed at `fivek_full_manifest.csv` and a separate full processed-output directory before the full run.

**Status:** Completed for the pilot at the previous full-resolution settings. Full-dataset run is blocked until the storage policy and paths are updated and pilot-checked.

## Notebook 05 — PyTorch Dataset and DataLoader

**File:** `05_pytorch_dataset_dataloader.ipynb`

**Purpose:** Prepare preprocessed image pairs and conditioning information for PyTorch training.

Main responsibilities:

- Load the preprocessed manifest from Notebook 04.
- Read the seven preference columns and expert identity from the integrated manifest.
- Filter to `conditioned_training_eligible` records with successful preprocessing.
- Keep all expert renditions from one source photograph in the same train/validation/test partition.
- Fit preference normalization using eligible training records only; apply the same statistics to validation and test.
- Return input image, seven-value preference vector, expert ID, target image, validity mask, and identifiers.
- Apply synchronized crops to inputs, targets, and masks.
- Provide the masked L1 reconstruction loss helper.

The expected sample components are:

| Component | Shape / type |
|---|---|
| Input image | `[3, H, W]` |
| Develop preferences | `[7]` |
| Expert ID | Integer from 0–4 |
| Target image | `[3, H, W]` |
| Validity mask | `[1, H, W]` |

Preference order remains Exposure, Contrast, Temperature, Tint, Shadows, Vibrance, Saturation.

**Status:** Implemented and executed on the pilot. Dataset/DataLoader smoke tests passed. Re-run against the full preprocessed manifest after Notebook 04 is updated and executed; no reason to rerun the already-passed pilot tests now.

## Notebook 06 — Color Pipeline Validation

**File:** `06_color_pipeline_validation.ipynb`  
**Purpose:** Diagnose RAW rendering, image alignment, color management, precision, clipping, and preprocessing quality.

The image checks produced useful pilot results. The RAW metadata diagnostic is incomplete because the installed `rawpy 0.28.0` does not expose the `raw.metadata` attribute used by the current diagnostic code. This is not a prerequisite for running the basic preprocessing pipeline unless a relevant issue is found.

**Status:** Partially completed; diagnostic follow-up only where it affects preprocessing decisions.

## Notebook 07 — U-Net Architecture and Training

**File:** `07_unet_architecture_and_training.ipynb`  
**Purpose:** Implement and test the image-to-image model.

The notebook contains:

- An image-only U-Net baseline.
- A preference-conditioned U-Net with an MLP preference encoder.
- A learned embedding for the five expert identities.
- FiLM-style modulation of U-Net features.
- Masked L1 reconstruction loss and small-subset overfit checks.

The conditioned model passed its multi-expert pilot overfitting experiment, including preference/expert gradient checks and sensitivity checks. This verifies that the architecture and conditioning path can fit a small subset; it does not demonstrate generalization to unseen photographs or meaningful preference control at full scale.

**Status:** Implemented and executed on the pilot. Full-dataset training remains pending.

## Notebook 08 — Model Evaluation and Comparison

**Proposed file:** `08_model_evaluation.ipynb`  
**Purpose:** Evaluate model predictions on held-out source photographs.

Potential tasks include image reconstruction metrics (MAE, PSNR, SSIM), visual comparisons, per-expert analysis, generalization analysis, and comparisons between image-only and conditioned models.

**Status:** Planned. Full-dataset evaluation has not yet been performed.

---

## Overall Workflow and Current Status

| Stage | Component | Responsibility | Current status |
|---|---|---|---|
| 1 | Notebook 01 | Understand Lightroom catalog structure | Completed |
| 2 | Notebook 02 | Pilot Develop-parameter mapping | Completed for pilot |
| 3 | Updated Notebook 02B | Full-catalog record-level metadata export | Updated; run pending |
| 4 | `download_fivek_full.py` | Download train/val/test and all experts | Script prepared; full download pending |
| 5 | Updated Notebook 03 | Join catalog metadata with DNG/TIFF inventory | Updated; full run pending |
| 6 | Notebook 04 | Storage-conscious rendering and alignment | Pilot complete; update required before full run |
| 7 | Notebook 05 | Full PyTorch Dataset/DataLoaders | Pilot complete; full run pending |
| 8 | Notebook 06 | Color-pipeline diagnostics | Partially completed |
| 9 | Notebook 07 | Conditioned U-Net pilot implementation | Pilot complete; full training pending |
| 10 | Notebook 08 | Held-out evaluation | Planned |

### Immediate next tasks

1. Run updated Notebook 02B against the existing `fivek.lrcat`. No full image download is needed for this catalog-only step.
2. Run `python src/scripts/download_fivek_full.py` to download the train, val, and test splits with experts A–E into `data/fivek_full`.
3. After both steps finish, run updated Notebook 03 to generate and audit `fivek_full_manifest.csv` and `.jsonl`.
4. Update Notebook 04's dataset/manifest/output paths and test the 1024/1536 maximum-dimension 16-bit storage policy on the pilot. Do not run full-resolution full-dataset preprocessing using the old settings.
5. Run Notebook 04 on the full manifest using the validated storage policy.
6. Run Notebook 05 against the full preprocessed manifest and verify source-level split integrity, eligible sample counts, normalization statistics, and DataLoader outputs.
7. Proceed to full training and held-out evaluation only after the full-data loader checks pass.

### Deferred extensions

Semantic context using a pretrained segmentation model such as SegFormer remains a possible later extension. It should be considered only after the preference- and expert-conditioned baseline has been trained and evaluated on the full dataset. The immediate priority is to scale the validated pilot data pipeline, not to add another model component.

**Current milestone:** Generate the full-catalog record-level metadata and obtain the complete DNG/TIFF dataset, then integrate both through Notebook 03.
