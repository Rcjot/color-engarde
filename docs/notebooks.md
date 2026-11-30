# Notebook Documentation

## Project Overview

This project explores supervised image-to-image learning for automatic photo color grading using the MIT-Adobe FiveK dataset.

The general approach is to use an original photograph, its Lightroom Develop preferences, and an expert identity as model inputs. A neural network learns to transform the original photograph into an image resembling that expert's edit.

The intended model is:

\[
\hat{Y}=f\_\theta(X,P,E)
\]

Where:

- \(X\): original RGB photograph.
- \(P\): seven numerical Lightroom Develop preferences.
- \(E\): expert identity (A, B, C, D, or E).
- \(\hat{Y}\): predicted expert-edited photograph.
- \(Y\): corresponding expert-edited TIFF.

The project uses a U-Net-based image-to-image architecture with preference and expert conditioning. The conditioning information is integrated into the network using a FiLM-style mechanism.

The notebooks are organized into dataset exploration, metadata extraction, image preprocessing, PyTorch data preparation, model implementation, and evaluation.

---

## Completed Notebooks

## Notebook 01 — Lightroom Catalog Exploration

**File:** `01_lrcat_exploration.ipynb`

**Purpose:** Understand the structure of the original Lightroom catalog (`fivek.lrcat`) and determine how original photographs, virtual copies, expert collections, and metadata are represented.

Main responsibilities:

- Inspect the SQLite database schema and relevant tables.
- Examine relationships between Lightroom images, source files, and virtual copies.
- Identify the collections corresponding to experts A–E.
- Investigate how collection membership can be used to associate Lightroom edits with expert identities.
- Explore where Develop settings and XMP metadata are stored.

**Output:** An understanding of the catalog's structure and the relationships needed to map expert edits to the FiveK images.

**Status:** Completed.

## Notebook 02 — Develop Parameter Mapping

**File:** `02_develop_parameter_mapping.ipynb`

**Purpose:** Extract Lightroom Develop settings from catalog XMP metadata and associate them with the corresponding expert-edited photographs.

Main responsibilities:

- Read and decode XMP metadata stored in the catalog.
- Parse RDF descriptions and identify active Develop settings.
- Extract Camera Raw properties such as Exposure, Contrast, Temperature, Tint, Shadows, Vibrance, and Saturation.
- Match extracted settings to the correct image versions and expert identities.
- Audit missing or ambiguous settings rather than assuming that every stored XMP value represents an active edit.
- Export the settings audit and extracted Develop settings for downstream integration.

**Output:** An audit of available Develop parameters and their association with expert edits, together with extracted record-level settings for the pilot.

**Important:** Some records do not contain verified active Develop settings. Values found inside saved presets or `SavedSettings` structures are not automatically treated as the settings used to produce an expert TIFF.

**Status:** Completed for the pilot dataset.

## Notebook 02B — Full Catalog Metadata Survey

**Purpose:** Survey the full Lightroom catalog to establish the availability and coverage of active Develop settings across the five expert collections.

Main responsibilities:

- Inspect all 25,000 expected expert renditions.
- Count records with valid active Develop settings.
- Measure metadata coverage separately for experts A–E.
- Examine numeric availability and missing values for candidate Develop controls.
- Identify suitable controls for the initial preference vector.
- Produce aggregate metadata audit reports.

**Output:** Full-catalog metadata coverage statistics and preference availability reports.

**Important findings:**

- 25,000 expected expert renditions.
- 24,204 records with valid active settings.
- 796 records with missing or unusable active settings.
- Expert A: 4,276 valid records.
- Expert B: 5,000 valid records.
- Expert C: 5,000 valid records.
- Expert D: 4,928 valid records.
- Expert E: 5,000 valid records.

These results do not justify excluding Experts A or D entirely. Eligibility should be determined individually for each rendition.

**Important limitation:** Notebook 02B provides aggregate full-catalog statistics. It does not replace the need for individual record-level Develop settings for all 25,000 renditions.

**Status:** Completed.

## Notebook 03 — Dataset Manifest Integration

**File:** `03_dataset_manifest_integration.ipynb`

**Purpose:** Combine the FiveK dataset information with Lightroom catalog mappings and extracted Develop parameter records.

Main responsibilities:

- Load the dataset manifests produced by the FiveK utility.
- Match DNG source photographs with their expert A–E TIFF targets.
- Integrate catalog expert collection and image-version mappings.
- Attach verified Develop parameters where available.
- Extract the seven core preference values into individual manifest columns.
- Check file existence, duplicate records, expert coverage, and missing metadata.
- Preserve unresolved records while marking whether they are eligible for preference-conditioned training.
- Assign numeric expert IDs.
- Generate per-expert and missing-preference audit reports.

The seven core preference columns are:

| Column             | Preference  |
| ------------------ | ----------- |
| `pref_exposure`    | Exposure    |
| `pref_contrast`    | Contrast    |
| `pref_temperature` | Temperature |
| `pref_tint`        | Tint        |
| `pref_shadows`     | Shadows     |
| `pref_vibrance`    | Vibrance    |
| `pref_saturation`  | Saturation  |

Expert IDs:

```python
EXPERT_TO_ID = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
    "E": 4,
}
```

Training eligibility distinguishes:

- Availability of the original DNG and corresponding TIFF.
- Validity of the active Develop settings.
- Completeness of the seven numeric preferences.
- Overall eligibility for conditioned training.

**Output:** An integrated dataset manifest containing image paths, expert identity, catalog mappings, Develop preferences, and training eligibility.

**Pilot results:**

- 9 source photographs.
- 45 potential source-target pairs.
- 43 eligible conditioned-training renditions.
- 2 Expert A records excluded because they lack valid active Develop settings.

Per-expert eligible records:

| Expert    | Eligible renditions |
| --------- | ------------------: |
| A         |                   7 |
| B         |                   9 |
| C         |                   9 |
| D         |                   9 |
| E         |                   9 |
| **Total** |              **43** |

**Status:** Implemented and executed for the pilot.

## Notebook 04 — Image Preprocessing

**File:** `04_image_preprocessing.ipynb`

**Purpose:** Convert the original DNG photographs and expert-edited TIFFs into consistent, aligned image pairs suitable for neural network training.

Main responsibilities:

- Render DNG files into RGB input images.
- Convert expert TIFF targets into a common color representation.
- Align expert targets with their corresponding input photograph.
- Use one canonical input image per original photograph, rather than generating a separate input for each expert.
- Generate validity masks for pixels affected by alignment boundaries.
- Save processed images and the preprocessing manifest.

**Output:** Preprocessed RGB input images, aligned expert targets, validity masks, and a manifest containing file paths and processing information.

**Pilot results:**

- 9 unique input photographs.
- 45 expert targets.
- All 45 image pairs processed.
- Mean valid-pixel ratio of approximately 99.29%.

**Status:** Completed for the pilot dataset.

## Notebook 05 — PyTorch Dataset and DataLoader

**File:** `05_pytorch_dataset_dataloader.ipynb`

**Purpose:** Prepare image pairs and conditioning information for use in PyTorch training.

Main responsibilities:

- Load the preprocessing manifest from Notebook 04.
- Integrate the preference and expert metadata from Notebook 03.
- Filter records using `conditioned_training_eligible`.
- Create training, validation, and test splits grouped by original photograph to prevent different edits of the same photograph from leaking across splits.
- Calculate preference normalization statistics using only eligible training records.
- Apply the same normalization statistics to validation and test preferences.
- Implement a PyTorch `Dataset` that returns input images, target images, preference vectors, expert IDs, and validity masks.
- Convert image data into normalized floating-point tensors.
- Apply synchronized image crops so inputs, targets, and masks retain the same spatial coordinates.
- Create PyTorch DataLoaders for each dataset split.
- Provide a masked L1 reconstruction loss helper.

Each sample provides:

| Component           | Shape / type     |
| ------------------- | ---------------- |
| Input image         | `[3, H, W]`      |
| Develop preferences | `[7]`            |
| Expert ID           | Integer from 0–4 |
| Target image        | `[3, H, W]`      |
| Validity mask       | `[1, H, W]`      |

The preference vector follows this fixed order:

1. Exposure
2. Contrast
3. Temperature
4. Tint
5. Shadows
6. Vibrance
7. Saturation

**Output:** Conditioned PyTorch datasets and DataLoaders ready for model training.

**Status:** Implemented and executed. Dataset/DataLoader smoke tests passed.

## Notebook 06 — Color Pipeline Validation

**File:** `06_color_pipeline_validation.ipynb`

**Purpose:** Check whether processed images are suitable for training and identify potential problems in RAW rendering, color management, image alignment, and precision.

Main responsibilities:

- Validate processed input and target files.
- Check image dimensions, RGB channels, data types, and file integrity.
- Inspect expert TIFF color profiles and color-space conversions.
- Examine clipping, histograms, and image quality.
- Compare image precision, including 8-bit and 16-bit representations.
- Investigate RAW rendering options such as orientation, white balance, and highlight handling.
- Review alignment and validity-mask behavior.
- Estimate storage requirements for scaling from the pilot to the full dataset.

**Output:** A validation report identifying passed checks, warnings, failed checks, and potential improvements to the preprocessing pipeline.

**Current limitation:** The RAW metadata inspection code encountered a compatibility issue because it accesses `raw.metadata`, which is unavailable in the installed `rawpy 0.28.0`. The basic processed-image checks produced useful results, but the RAW metadata audit remains incomplete.

This notebook is primarily diagnostic. It does not train the model or need to become a prerequisite for every training experiment.

## Notebook 07 — U-Net Architecture and Training

**File:** `07_unet_architecture_and_training.ipynb`

**Purpose:** Implement and test the image-to-image model for automatic expert-conditioned color grading.

The notebook contains both an image-only baseline and the preference- and expert-conditioned architecture.

### Image-only baseline

The initial experiment implements a conventional U-Net:

- Accepts an RGB photograph.
- Predicts an RGB edited photograph.
- Uses masked L1 reconstruction loss.
- Performs a small-subset overfitting experiment.

The image-only experiment established that the U-Net can learn the image-to-image mapping on a small number of training examples.

### Preference- and expert-conditioned U-Net

The updated architecture accepts:

- Original RGB image \(X\).
- Seven numerical Develop preferences \(P\).
- Expert identity \(E\).

The model uses:

- A U-Net image-processing backbone.
- An MLP preference encoder.
- A learned embedding for the five expert identities.
- A FiLM-style conditioning mechanism to modulate U-Net feature representations.

The output is an RGB prediction of the corresponding expert-edited photograph.

\[
\hat{Y}=f\_\theta(X,P,E)
\]

### Conditioned overfitting experiment

The conditioned model was tested on a small subset of training photographs and their available expert renditions.

The experiment includes:

- Multiple expert identities rather than an Expert-A-only model.
- Preference encoder and expert embedding gradient checks.
- Checks that changing the preference vector affects predictions.
- Checks that changing the expert identity affects predictions.
- A small-subset training experiment to verify that the conditioned model can learn the mapping.

**Result:** The conditioned overfitting experiment completed successfully.

This demonstrates that the model architecture and conditioning pipeline can learn the small training subset. It does not establish generalization to unseen photographs or prove that the model has learned meaningful expert preferences.

**Status:** Implemented and executed. Conditioned overfitting test passed.

---

## Planned Notebook

## Notebook 08 — Model Evaluation and Comparison

**Proposed file:** `08_model_evaluation.ipynb`

**Purpose:** Evaluate the trained model using photographs that were not included in training.

Potential evaluation tasks:

- Compare predicted images with expert-edited targets.
- Calculate image reconstruction metrics such as MAE, PSNR, and SSIM.
- Visually inspect predicted color grades.
- Compare results across expert targets.
- Analyze generalization to previously unseen photographs.
- Compare image-only and preference-conditioned models.
- Examine whether expert identity and Develop preferences contribute meaningfully to prediction quality.

**Output:** Evaluation results, visual comparisons, and an analysis of the model's strengths and limitations.

**Status:** Planned. Full-dataset evaluation has not yet been performed.

---

## Overall Workflow and Current Status

| Stage | Notebook | Responsibility                             | Status               |
| ----- | -------- | ------------------------------------------ | -------------------- |
| 1     | 01       | Understand Lightroom catalog structure     | Completed            |
| 2     | 02       | Extract pilot Develop parameters           | Completed            |
| 3     | 02B      | Survey full-catalog metadata coverage      | Completed            |
| 4     | 03       | Integrate metadata and image mappings      | Completed for pilot  |
| 5     | 04       | Render and align image pairs               | Completed for pilot  |
| 6     | 05       | Build conditioned datasets and DataLoaders | Completed and tested |
| 7     | 06       | Validate image and color pipeline          | Partially completed  |
| 8     | 07       | Implement and test conditioned U-Net       | Completed for pilot  |
| 9     | 08       | Evaluate generalization                    | Planned              |

---

## Current Development Priority

The pilot implementation is now functional. The image-only baseline and preference- and expert-conditioned U-Net have both been tested, and the conditioned model successfully completed its small-subset overfitting experiment.

The next phase is to prepare the full MIT-Adobe FiveK dataset for training.

### Immediate next tasks

1. **Full-catalog record-level metadata extraction.** Generate individual Develop preference records for all expert renditions. The aggregate statistics from Notebook 02B are not sufficient for this.
2. **Full metadata integration and audit.** Match individual settings to the correct source photographs and A–E expert TIFFs. Determine eligibility per rendition without excluding entire experts.
3. **Full-dataset storage and preprocessing strategy.** Assess image resolution, crop-based training, compression, and storage requirements before generating the complete processed dataset.
4. **Full training.** Train the conditioned U-Net using the expanded dataset and monitor validation performance.
5. **Evaluation.** Evaluate predictions on held-out source photographs and compare performance across experts.

### Deferred extensions

Semantic context using a pretrained segmentation model such as SegFormer remains a possible future extension. It should be considered only after the preference- and expert-conditioned baseline has been trained and evaluated on the full dataset.

Further architecture experimentation is not the immediate priority. The focus is now on scaling the working pilot pipeline to the full dataset.

**Current milestone:** Move from a successfully tested conditioned pilot to a complete full-catalog metadata and image dataset suitable for training and evaluation.
