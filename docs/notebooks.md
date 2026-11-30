# Notebook Documentation

## Project Overview

This project explores supervised image-to-image learning for automatic photo color grading using the MIT-Adobe FiveK dataset.

The general approach is to use an original photograph as the model input and an expert-edited version of that photograph as the target. A neural network will learn to transform the input into an image resembling the expert's edit.

The notebooks are organized as a preparation and training pipeline. Notebooks 01–06 focus on understanding the dataset, preparing image pairs, and validating the data. Model implementation and training come afterward.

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

## Notebook 02 — Develop Parameter Mapping

**File:** `02_develop_parameter_mapping.ipynb`

**Purpose:** Extract Lightroom Develop settings from catalog XMP metadata and associate them with the corresponding expert-edited photographs.

Main responsibilities:
- Read and decode XMP metadata stored in the catalog.
- Parse RDF descriptions and identify active Develop settings.
- Extract Camera Raw properties such as Exposure, Contrast, Temperature, Tint, Shadows, Vibrance, and Saturation.
- Match extracted settings to the correct image versions and expert identities.
- Audit missing or ambiguous settings rather than assuming that every stored XMP value represents an active edit.

**Output:** An audit of the available Develop parameters and their association with expert edits.

**Important:** Some records do not contain verified active Develop settings. Values found inside saved presets or `SavedSettings` structures are not automatically treated as the settings used to produce an expert TIFF.

## Notebook 03 — Dataset Manifest Integration

**File:** `03_dataset_manifest_integration.ipynb`

**Purpose:** Combine the downloaded FiveK dataset information with the Lightroom catalog mappings and Develop parameter extraction results.

Main responsibilities:
- Load the dataset manifests produced by the FiveK utility.
- Match DNG source photographs with their expert A–E TIFF targets.
- Integrate the catalog's expert collection and image-version mappings.
- Attach verified Develop parameters where available.
- Check file existence, duplicate records, expert coverage, and missing metadata.
- Preserve unresolved records while marking whether they are eligible for preference-conditioned training.

**Output:** An integrated dataset manifest describing the input photographs, expert targets, catalog mappings, and available Develop settings.

The current pilot contains 9 source photographs and 45 potential source-target pairs (9 photographs × 5 experts). Two records have unresolved active Develop settings, so they should not be assumed eligible for preference-conditioned training.

## Notebook 04 — Image Preprocessing

**File:** `04_image_preprocessing.ipynb`

**Purpose:** Convert the original DNG photographs and expert-edited TIFFs into consistent, aligned image pairs suitable for neural network training.

Main responsibilities:
- Render DNG files into RGB input images.
- Convert expert TIFF targets into a common color representation.
- Align expert targets with their corresponding input photograph.
- Use one canonical input image per original photograph, rather than generating a separate input for each expert.
- Generate validity masks for pixels affected by alignment boundaries.
- Save the processed images and preprocessing manifest.

**Output:** A collection of preprocessed RGB input images, aligned expert targets, optional validity masks, and a manifest containing their file paths and processing information.

The current pilot preprocessing produces 9 unique inputs and 45 expert targets.

## Notebook 05 — PyTorch Dataset and DataLoader

**File:** `05_pytorch_dataset_dataloader.ipynb`

**Purpose:** Prepare the preprocessed image pairs for use in PyTorch training.

Main responsibilities:
- Load the preprocessing manifest from Notebook 04.
- Create training, validation, and test splits grouped by original photograph to prevent different edits of the same photograph from leaking across splits.
- Implement a PyTorch `Dataset` for loading input images, target images, and validity masks.
- Convert image data into normalized floating-point tensors.
- Apply synchronized image crops so inputs, targets, and masks retain the same spatial coordinates.
- Create PyTorch DataLoaders for each dataset split.
- Provide a masked L1 reconstruction loss helper.

**Output:** PyTorch-compatible datasets and DataLoaders ready to be used by a training loop.

The current implementation uses image-only training. The preference tensor is intentionally empty because Develop parameter conditioning has been deferred until the basic model is working.

**Important:** This notebook prepares the data for training; it does not implement or train the neural network.

## Notebook 06 — Color Pipeline Validation

**File:** `06_color_pipeline_validation.ipynb`

**Purpose:** Check whether the processed images are suitable for training and identify potential problems in RAW rendering, color management, image alignment, and precision.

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

**Current limitation:** The executed notebook encountered a compatibility issue because its RAW metadata inspection code accesses `raw.metadata`, which is unavailable in the installed `rawpy 0.28.0`. The basic processed-image checks produced useful results, but the RAW metadata audit is incomplete.

This notebook is primarily a diagnostic tool. It does not train the model or need to become a prerequisite for every training experiment.

---

## Planned Notebooks

The following notebooks are part of the intended workflow but are not yet implemented as completed training experiments.

## Notebook 07 — U-Net Architecture and Training

**Proposed file:** `07_unet_training.ipynb`

**Purpose:** Implement and train the first image-to-image neural network for automatic color grading.

Initial approach:
- Implement a relatively small U-Net architecture.
- Accept an RGB photograph as input.
- Predict an RGB edited photograph as output.
- Use masked L1 reconstruction loss to compare predictions against expert-edited targets.
- Train using the PyTorch DataLoaders from Notebook 05.

The first experiment will intentionally overfit a very small subset of image pairs (approximately 2–4 source photographs). This checks whether the model can learn the training examples before attempting larger-scale training.

The initial model will be image-only. Preference conditioning can be introduced after the basic training pipeline works.

## Notebook 08 — Model Evaluation and Comparison

**Proposed file:** `08_model_evaluation.ipynb`

**Purpose:** Evaluate the trained model using photographs that were not included in training.

Potential evaluation tasks:
- Compare predicted images with expert-edited targets.
- Calculate image reconstruction metrics such as MAE, PSNR, and SSIM.
- Visually inspect predicted color grades.
- Compare results across expert targets.
- Analyze generalization to previously unseen photographs.
- Compare image-only and preference-conditioned models if the latter is implemented.

**Output:** Evaluation results, visual comparisons, and an analysis of the model's strengths and limitations.

---

## Overall Workflow

| Stage | Notebook | Main responsibility |
|---|---|---|
| 1. Dataset exploration | 01 | Understand Lightroom catalog structure |
| 2. Metadata extraction | 02 | Extract expert Develop parameters |
| 3. Dataset integration | 03 | Match source images and expert targets |
| 4. Image preprocessing | 04 | Render, align, and prepare image pairs |
| 5. PyTorch preparation | 05 | Build datasets and DataLoaders |
| 6. Data validation | 06 | Inspect preprocessing and color consistency |
| 7. Model training | 07 | Implement and train the U-Net |
| 8. Evaluation | 08 | Measure and inspect model performance |

**Current development priority:** Complete the actual Notebook 05 data-loading check, then proceed to Notebook 07 and the small-subset overfitting experiment. Further color-pipeline investigation should only be undertaken when it blocks usable training data or materially affects the experiment.