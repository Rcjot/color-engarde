# AGENTS.md — FiveK Color-Grading Assistant

**Project status:** GO on the project direction; pilot data validation is still in progress.  
**Last reconciled:** 2026-11-28  
**Primary project:** Preference-conditioned, content-aware photographic enhancement using MIT-Adobe FiveK.

This file is the working design and implementation contract for anyone (including an AI coding assistant) modifying this project. Read it together with `PROJECT_PROGRESS.md` before proposing or implementing changes.

---

## 1. Project direction

Build a photo-enhancement system that accepts:

1. an input photograph; and
2. a set of user-selected editing preferences represented as a numerical control vector;

and generates an edited photograph that reflects those preferences while responding to the content of the image.

The system is **not** intended to be a chatbot, a natural-language photo critic, or merely a collection of fixed filters/presets. The central technical idea is a learned, preference-conditioned image-to-image model.

### 1.1 Working model definition

The initial model is described by:

\[
\hat{Y} = f\_\theta(X, P)
\]

where:

- \(X\) is a consistently developed RGB rendering of the original photograph;
- \(P\) is a numerical vector describing the desired Develop/editing settings;
- \(f\_\theta\) is the trained image-enhancement network; and
- \(\hat{Y}\) is the model-generated edited RGB image.

For a training example, the target image is \(Y\), the corresponding expert-edited TIFF. The model is trained to make \(\hat{Y}\) resemble \(Y\) while being conditioned on the matching expert settings \(P\).

The model does **not** infer the user's preference from the photograph. The preference vector is an explicit input. Image content and the preference vector play different roles:

- **Image content, \(X\):** tells the network what is present in the photograph and where it is. This gives the model spatial context for applying an edit.
- **Preference vector, \(P\):** tells the network what kind of global Develop treatment is requested and how strongly its controls are set.

The research idea is that the network can learn to apply a requested adjustment differently depending on image content, rather than applying the same fixed pixel operation everywhere. For example, a requested highlight reduction may have different spatial consequences in a bright sky than in a face or a reflective object. This is a hypothesis to evaluate, not a result that may be assumed in advance.

### 1.2 Working dataset/model direction

- **Dataset:** MIT-Adobe FiveK.
- **Model input image:** RGB rendering developed consistently from an original FiveK DNG.
- **Model condition:** Develop/editing parameters extracted from the Lightroom/Camera Raw record corresponding to one expert edit.
- **Training target:** the matching expert-edited TIFF (A, B, C, D, or E).
- **Initial architecture:** a compact conditional U-Net.
- **Condition encoder:** an MLP that maps the parameter vector into a learned condition embedding.
- **Condition injection:** feature modulation at one or more U-Net stages (FiLM-style modulation is a candidate). The exact injection locations and architecture are proposals to implement and compare, not completed decisions.
- **Baseline:** an image-only U-Net, which receives \(X\) but not \(P\), to test whether the explicit editing condition adds value.

A conventional/global image-adjustment baseline may also be useful, provided it can be implemented fairly and reproducibly.

The project direction is approved. The exact continuous-control training pipeline is not fully validated until the Lightroom settings can be mapped reliably to the pilot's expert TIFFs and the image preprocessing pipeline is fixed.

### 1.3 Meaning of the parameter vector

The base design treats \(P\) as a vector of **desired Develop control values**, using a documented parameter schema derived from the Lightroom/Camera Raw settings. During training, \(P\_{i,e}\) is taken from expert \(e\)'s Lightroom edit of image \(i\). During inference, the user-supplied vector must follow the same feature definitions, units, ordering, categorical encodings, and normalization.

Do not casually switch between these different meanings:

- **Final/absolute Develop values:** the values of the Lightroom controls for the intended edit.
- **Relative edit amounts:** instructions such as “increase exposure by 0.5 from the current state.”
- **Named or semantic preferences:** labels such as “warm,” “cinematic,” or “soft.”

The current training labels are Lightroom Develop settings, not arbitrary natural-language instructions or relative deltas. Therefore, the initial inference contract should use direct numerical controls that map to the training schema. A future UI may translate a high-level preference into a numerical vector, but that translation is a separate component and must be defined and evaluated. Do not claim that the network understands a word like “cinematic” unless such a condition is explicitly represented in its inputs and supported by training data.

The values in \(P\) should not automatically be interpreted as adjustments relative to the rawpy rendering. The rawpy DNG rendering and Lightroom's Develop pipeline are not guaranteed to share the same zero point or rendering defaults. Document this distinction.

### 1.4 Initial candidate controls

Begin by auditing a compact, interpretable set of global Develop controls. Candidate fields are:

- Exposure
- Contrast
- Temperature / white-balance temperature
- Tint
- Highlights
- Shadows
- Whites
- Blacks
- Vibrance
- Saturation

This is a candidate list, not a final schema. Include a field only after verifying its availability, meaning, units, and extraction behavior in the catalog records. Some fields may be absent when Lightroom uses defaults, represented categorically, or stored differently depending on camera/white-balance mode.

The catalog contains more Develop properties than this compact set. A very small vector can omit important parts of an expert edit; blindly using every available property can also introduce difficult-to-encode settings, irrelevant fields, and data-quality problems. Keep the full extracted settings for traceability, then construct an explicit, curated model-control schema. Consider a compact-versus-broader conditioning ablation once the pilot pipeline is trustworthy.

---

## 2. Dataset provenance and directory policy

### 2.1 The two FiveK sources have different jobs

There are two resources involved, but they do **not** need to be treated as two full image datasets.

#### A. Original FiveK archive: retain the Lightroom catalog, not a duplicate DNG collection

The original archive downloaded separately contains the original DNG photographs, the Lightroom catalog (`fivek.lrcat`), and preview data. The catalog was inspected through read-only SQLite access.

The automatic `MITAboveFiveK` utility download already downloads the DNG files for the requested split, as well as the selected expert TIFFs. Therefore:

- Use the utility-managed download as the working source for DNGs and expert TIFFs.
- Extract and retain `fivek.lrcat` from the original archive because it is needed to retrieve the Lightroom Develop settings and expert-collection mappings.
- Do not extract and retain a second full copy of all original DNGs merely because they are also present in the original archive.
- The Lightroom preview cache (`fivek Previews.lrdata`) is not required for the planned model training pipeline. Do not treat previews as substitutes for original images or expert TIFFs.
- Preserve any catalog companion data supplied alongside the catalog if present (for example, a `.lrcat-data` directory). Do not assume such a companion exists; inspect the archive.
- Keep the original archive intact until the catalog and required metadata extraction have been validated. Do not delete it prematurely.

The catalog may contain references to image files stored elsewhere. The catalog's Develop/XMP metadata is the reason we retain it; the utility-managed download supplies the DNG/TIFF image files used by the model.

Previously observed original archive layout (the exact local path may differ):

```text
fivek_dataset/
└── fivek_dataset/
    └── raw_photos/
        ├── HQa1to700/
        ├── HQa701to1400/
        ├── HQa1400to2100/
        ├── HQa2101to2800/
        ├── HQa2801to3500/
        ├── HQa3501to4200/
        ├── HQa4201to5000/
        ├── fivek.lrcat
        └── fivek Previews.lrdata/
```

The path above is historical workspace context, not a hard-coded requirement. Use configuration for actual local paths.

#### B. Utility-managed dataset: the working source for DNGs and TIFFs

The user cloned the community utility into:

```text
third_party/fivek_utils/
```

Repository:

https://github.com/yuukicammy/mit-adobe-fivek-dataset

The project script imports `MITAboveFiveK` and downloads the requested split and experts. The pilot command used was:

```python
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UTILITY_DIR = PROJECT_ROOT / "third_party" / "fivek_utils"
sys.path.insert(0, str(UTILITY_DIR))

from dataset.fivek import MITAboveFiveK


def main():
    data_root = PROJECT_ROOT / "data" / "fivek_pilot"

    dataset = MITAboveFiveK(
        root=str(data_root),
        split="debug",
        download=True,
        experts=["a", "b", "c", "d", "e"],
        download_workers=2,
    )

    print("Number of original photographs:", len(dataset))
    sample = dataset[0]
    print(sample["basename"])
    print(sample["categories"])
    print(sample["camera"])
    print(sample["files"]["dng"])
    print(sample["files"]["tiff16"])


if __name__ == "__main__":
    main()
```

The pilot downloader created/populated this layout:

```text
data/fivek_pilot/MITAboveFiveK/
├── raw/
│   └── ... DNG files ...
├── processed/
│   ├── tiff16_a/
│   ├── tiff16_b/
│   ├── tiff16_c/
│   ├── tiff16_d/
│   └── tiff16_e/
├── training.json
├── validation.json
├── testing.json
└── debugging.json
```

This `MITAboveFiveK/` layout is created by the cloned utility. It is not the native layout of the separately downloaded original archive.

**Important:** the previous run used `split="debug"`. It downloaded only the nine-image pilot, not the complete 5,000-image dataset. The utility's split metadata should be used to obtain the full training, validation, and testing partitions when the pilot gates pass. Confirm actual counts and paths from the installed utility and its JSON files before launching a large download.

### 2.2 Recommended project data layout

Keep the catalog separate from the utility-managed image datasets. Avoid maintaining a redundant full copy of the original DNG archive.

```text
color-grade/
│
├── data/
│   ├── catalog/
│   │   ├── fivek.lrcat
│   │   └── ... catalog companion data, only if supplied ...
│   │
│   ├── fivek_pilot/
│   │   └── MITAboveFiveK/
│   │       ├── raw/
│   │       ├── processed/
│   │       │   ├── tiff16_a/
│   │       │   ├── tiff16_b/
│   │       │   ├── tiff16_c/
│   │       │   ├── tiff16_d/
│   │       │   └── tiff16_e/
│   │       ├── training.json
│   │       ├── validation.json
│   │       ├── testing.json
│   │       └── debugging.json
│   │
│   ├── fivek_full/
│   │   └── MITAboveFiveK/
│   │       ├── raw/
│   │       ├── processed/
│   │       │   ├── tiff16_a/
│   │       │   ├── tiff16_b/
│   │       │   ├── tiff16_c/
│   │       │   ├── tiff16_d/
│   │       │   └── tiff16_e/
│   │       └── ... full split metadata ...
│   │
│   ├── metadata/
│   │   ├── catalog_exports/
│   │   │   ├── expert_membership.csv
│   │   │   └── extracted_settings.jsonl
│   │   ├── control_schema/
│   │   │   ├── develop_controls.json
│   │   │   └── normalization.json
│   │   └── manifests/
│   │       ├── pilot_manifest.csv
│   │       └── full_manifest.csv
│   │
│   ├── interim/
│   │   ├── input_rgb/
│   │   ├── target_common_color/
│   │   └── alignment/
│   │
│   └── processed/
│       ├── train/
│       ├── validation/
│       └── test/
│
├── third_party/
│   └── fivek_utils/
├── src/
├── scripts/
├── configs/
├── notebooks/
├── experiments/
└── tests/
```

The directory names are recommendations. If the existing repository already uses a different equivalent layout, preserve it unless there is a concrete reason to migrate. Configure paths rather than hard-coding machine-specific locations.

`data/interim/` and `data/processed/` are for derived data created by this project. They must be reproducible from the utility-managed source images, catalog exports, and documented preprocessing configuration. The `processed/` directory may contain cached crops/tensors if useful; it is not mandatory to duplicate every transformed image if an on-the-fly Dataset pipeline is more practical.

Do not commit the original archive, DNGs, TIFFs, catalog, large derived data, or experiment checkpoints to Git. Use `.gitignore` and local configuration. The `third_party/fivek_utils` code is distinct from the downloaded dataset; do not modify vendored utility code without a specific reason.

### 2.3 Pilot inventory and full-dataset scale

The current pilot inventory is:

- 9 original DNGs;
- 9 scene/camera metadata records exposed through the utility's sample interface;
- 45 expert TIFFs (9 photographs × 5 experts).

The full dataset has 5,000 source photographs and five expert renditions per photograph, so it can provide up to 25,000 expert-conditioned training records, assuming the catalog mapping and settings extraction are valid for all five experts and all source images.

Use the utility's sample records (`basename`, `files.dng`, `files.tiff16`, `categories`, `camera`) where practical. Do not recreate its download logic or manually reorganize the pilot without a demonstrated need.

---

## 3. Definition of one dataset example

One original photograph can contribute up to five expert-conditioned examples.

For original photograph \(i\) and expert \(e\):

- \(X_i\): the one consistently developed RGB rendering of the original DNG;
- \(P\_{i,e}\): the Develop parameter vector for expert \(e\)'s edit of photograph \(i\);
- \(Y\_{i,e}\): the corresponding expert-edited TIFF.

The training record is:

\[
(X*i, P*{i,e}, Y\_{i,e})
\]

Example file relationship:

```text
raw/a1384-dvf_095.dng
processed/tiff16_a/a1384-dvf_095.tif
processed/tiff16_b/a1384-dvf_095.tif
processed/tiff16_c/a1384-dvf_095.tif
processed/tiff16_d/a1384-dvf_095.tif
processed/tiff16_e/a1384-dvf_095.tif
```

This produces five possible records:

```text
(X_i, P_i,A, Y_i,A)
(X_i, P_i,B, Y_i,B)
(X_i, P_i,C, Y_i,C)
(X_i, P_i,D, Y_i,D)
(X_i, P_i,E, Y_i,E)
```

These are five separate preference-conditioned examples sharing the same original input. They are **not** five pairings between experts, and they are not five independent source photographs.

A valid record requires all three components to correspond:

1. the correct original DNG;
2. the Lightroom settings for the selected expert's edit of that exact original; and
3. the TIFF from that same expert for that exact original.

A filename match between the DNG and TIFF is established for the current 45 pilot pairs. The Lightroom settings-to-TIFF association must be validated for all nine pilot photographs before claiming that all 45 preference-conditioned triples are complete.

Do not use expert identity (A–E) as the base model's condition unless the design is deliberately changed and evaluated. In the intended base model, the user controls are represented by \(P\); the expert label is provenance identifying which TIFF and Lightroom record form the training example.

---

## 4. Lightroom catalog and Develop-settings rules

The Lightroom catalog is a separate metadata source. The utility-managed image download does not replace it.

### 4.1 Established catalog findings

The following were observed in the catalog inspection:

- `Adobe_images`: 60,000 image/version records.
- `Adobe_AdditionalMetadata`: 60,000 XMP metadata records.
- `AgLibraryFile`: 5,000 source-file records.
- `AgLibraryCollectionImage` provides collection membership.
- Five expert collections A–E were identified; each was observed with 5,000 members and 5,000 distinct source files.
- A source photograph has multiple Lightroom image records/virtual copies.
- `copyName` values such as `Copy 2` or `Copy 6` are **not global expert labels**.

These counts and relationships describe the inspected catalog. Recheck the catalog schema if using a different catalog file or version.

### 4.2 Expert mapping rule

Use the actual A–E expert collection membership through `AgLibraryCollectionImage` to identify which Lightroom image record belongs to each expert. Join that membership to the appropriate Lightroom image/source-file record and then to its XMP metadata.

Do **not** infer the expert from `copyName` alone.

For the sample source `a0067-kme_213.dng`, the inspected mapping was:

| Expert | Catalog image ID | Copy name       |
| ------ | ---------------: | --------------- |
| A      |              293 | Copy 6          |
| B      |              205 | Copy 3          |
| C      |              171 | Copy 2          |
| D      |               93 | Original / null |
| E      |              231 | Copy 4          |

This is evidence for that sample and the catalog collection structure. Do not silently assume that the pilot's 45 catalog mappings have all been exported and checked; that remains a validation task.

### 4.3 XMP extraction rule

- Develop controls are in Adobe Camera Raw Settings (`crs`) metadata, not ordinary EXIF capture properties.
- EXIF `ExposureTime` and `ExposureBiasValue` are camera-capture metadata, not the Lightroom Exposure slider.
- The sample extraction inspected RDF descriptions and selected the description containing `HasSettings=True`.
- For the five sample expert records of `a0067-kme_213`, the selected settings blocks each contained 74 Camera Raw Settings properties.
- This extraction was verified on that five-record sample, not on all 45 pilot records.

Use namespace-aware XML parsing. Inspect the selected RDF description and its context. Do not collect every matching `crs:` property occurrence across the entire XMP payload, because repeated descriptions, history, defaults, or unrelated metadata can be mixed together.

Keep the full extracted settings dictionaries for traceability. Create a separate, explicitly selected and normalized subset for the model's user-facing control vector.

### 4.4 Scope of extraction

Validate all nine pilot photographs first. Once the pilot extraction and matching logic pass, scale the extraction to the **25,000 expert collection members** relevant to the five expert renditions—not indiscriminately to all 60,000 Lightroom image/version records. Preserve the ability to identify unmatched, duplicated, missing, or ambiguous records.

### 4.5 Control schema and normalization

The model must receive a fixed-length vector with a documented and stable feature order. The schema should record at least:

- feature name and source XMP key;
- semantic meaning;
- numeric unit/range or categorical values;
- handling of absent/default values;
- categorical encoding, if applicable;
- normalization transformation;
- feature order and schema version.

Rules:

1. A missing XMP field is not automatically equivalent to numeric zero. Determine whether omission means a Lightroom default, an unavailable value, or an extraction problem.
2. Treat categorical settings (such as a white-balance mode or camera profile) as categorical features, not arbitrary numeric slider values.
3. Do not flatten complex properties such as tone curves or local-adjustment structures into arbitrary numbers without a deliberate representation.
4. Fit numeric normalization statistics on the training partition only. Reuse the saved transformation for validation, test, and inference.
5. Keep raw extracted values and normalized model values separate.
6. Save the parameter order and normalization metadata with each model checkpoint. A checkpoint without its compatible control schema is incomplete for inference.
7. Do not silently clamp unusual user values to the training range. Detect and report out-of-range values; any clipping policy must be explicit and evaluated.

A compact initial vector may use the candidate global controls in Section 1.4. However, Lightroom edits may include additional settings such as tone curves, HSL/color-mixer adjustments, color grading, clarity/texture/dehaze, sharpening, noise reduction, lens corrections, transforms, crops, or local masks. Audit which of these vary across experts and decide deliberately what the model conditions on and what is excluded.

### 4.6 Catalog safety

- Open `fivek.lrcat` read-only for inspection (SQLite read-only mode).
- Never modify, migrate, or overwrite the user's original Lightroom catalog.
- Do not run an indiscriminate extraction over all 60,000 image/version records merely for completeness. Validate the nine pilot source images first; then extract the expert records identified through the five A–E collections.
- Export extracted metadata into project-owned files under `data/metadata/`; do not write derived metadata back into the catalog.

---

## 5. Image rendering, geometry, and color contract

### 5.1 RAW development

A DNG is RAW sensor data, not an ordinary RGB training tensor. It must be rendered consistently before entering the U-Net.

Previous diagnostics used more than one rawpy configuration. In particular, the feature-alignment report used an 8-bit sRGB rendering with `use_camera_wb=True` and `no_auto_bright=True`, and the TIFF loader converted embedded TIFF ICC profiles to sRGB for feature matching.

Those were diagnostic settings. They are **not yet the final training preprocessing contract**.

Record all rawpy options explicitly in any final preprocessing implementation. Avoid silently changing white balance, output color space, gamma/transfer function, bit depth, auto-brightness, demosaicing, or other rendering options between samples.

For each source DNG, produce one deterministic input rendering \(X_i\). Reuse that same input rendering for all five expert examples from the same source photograph. Do not independently render five different inputs for experts A–E.

### 5.2 TIFF characteristics observed in the pilot

The pilot inspection reported that the 45 expert TIFFs are:

- 16-bit-per-channel (`uint16`) RGB;
- three-channel RGB images;
- carrying embedded ICC profiles identified as ROMM / Reference Output Medium Metric (ProPhoto RGB family).

Read and honor the embedded ICC profile when converting TIFFs for display or training. Do not assume that a TIFF is sRGB merely because an image library can open it.

### 5.3 Common color representation

The input RGB rendering and target TIFF must be represented in one documented common color space/encoding before computing pixel losses. The final choice is not yet locked.

Before training:

1. choose a common working color space and transfer encoding;
2. convert each target TIFF using its embedded ICC profile;
3. define and document the fixed rawpy DNG rendering pipeline;
4. inspect representative input and target values and visual results;
5. define numeric scaling for the model tensors (for example, conversion to floating-point values in a known range);
6. keep display-preview conversion separate from model-training conversion.

Do not assume that setting `output_color=ProPhoto` by itself guarantees the same encoding as an embedded TIFF profile. Color space and transfer curve/gamma are separate concerns. Do not silently discard the TIFF's profile or reduce the data to 8-bit before deciding whether that loses useful information.

### 5.4 Geometry and alignment findings

Previous pilot diagnostics established:

- The 9 DNGs were developed to RGB images.
- The 45 TIFFs were matched to DNGs by basename.
- All 45 DNG/TIFF pairs have different stored/display dimensions in the current report; the TIFF is smaller in each listed dimension.
- Two comparison JPGs (`a1384-dvf_095` and `a1525-jmac_MG_0646`) were visually inspected. The scenes and compositions appear corresponding, with no obvious large displacement or rotation.
- The latest SIFT + RANSAC report (`alignment_report.csv`) returned `STRONG_MATCH` for all 45 pairs.

Latest alignment report summary:

| Metric                     |               Result across 45 pairs |
| -------------------------- | -----------------------------------: |
| `STRONG_MATCH` assessments |                              45 / 45 |
| Inlier ratio               |    0.7565–0.9967 (mean about 0.9524) |
| Median reprojection error  | 0.162–0.595 px (mean about 0.334 px) |
| Estimated scale            |                    0.999835–1.000467 |
| Estimated rotation         |                 -0.0394° to +0.0129° |

This is strong evidence that each source render and TIFF contain corresponding spatial content and that the differences are consistent with small crop offsets. It is **not** proof of exact pixel-grid alignment or proof of the exact crop origin. The `STRONG_MATCH` label is the diagnostic script's heuristic classification, not a ground-truth label.

The estimated translations often broadly track half the width/height differences, consistent with a mostly centered crop. Some estimates differ from the ideal half-difference by roughly a pixel or more. Therefore:

- do not claim exact centered cropping has been proven;
- do not blindly center-crop or warp all images;
- verify exact crop offsets and residual alignment on representative images and across all 45 pairs before writing the final pair-preprocessing routine.

A spatial transform applied to the input must be applied consistently to the corresponding target. If a validated mapping requires resampling or a crop, document the transformation and its interpolation method. Avoid unnecessary warping that may introduce blur or alter the target.

### 5.5 Geometry and color are separate

Even if two images align spatially, their pixel values will differ because the DNG rendering and expert TIFF were produced by different development/rendering pipelines. The expert edits are supposed to differ from the input. The goal is not to make the input look identical to the target; it is to establish a consistent, documented color representation in which the model can learn the expert transformation.

Do not use a color-matching operation that removes the very editing differences the model is intended to learn.

---

## 6. Training design and end-to-end workflow

This section defines the intended learning problem. It describes the target behavior and implementation constraints, while leaving architecture hyperparameters and the final control schema open to experiments.

### 6.1 What training is supposed to teach the model

Training teaches the network the relationship between:

- the appearance and spatial content of a photograph, represented by \(X_i\);
- the chosen Develop values, represented by \(P\_{i,e}\); and
- the corresponding expert result, represented by \(Y\_{i,e}\).

The model is not trained to classify photographs, predict which expert edited them, or predict Develop values from the image. It is trained as a conditional renderer/transformer: given an image and a requested settings vector, produce an edited image resembling the target associated with those settings.

For every valid training record:

\[
\hat{Y}_{i,e} = f_\theta(X*i, P*{i,e})
\]

The model parameters \(\theta\) are learned by comparing \(\hat{Y}_{i,e}\) with the matching target \(Y_{i,e}\).

### 6.2 Training-data construction

The training pipeline must build records in this order:

1. **Enumerate source images and expert TIFFs.** Read the utility-managed split records and file paths. Use the DNG basename and the expert-specific TIFF path; do not infer paths by fragile string substitutions if the utility already provides them.
2. **Resolve expert identity in the catalog.** For each source photo, use A–E collection membership to locate the corresponding Lightroom image record.
3. **Extract the active Develop settings.** Parse the selected XMP settings block containing `HasSettings=True`, preserving the full raw settings and extraction provenance.
4. **Construct the control vector.** Select the approved fields, apply categorical encoding and missing-value rules, and store the schema version. Do not normalize using validation or test data.
5. **Render the DNG once.** Apply the fixed rawpy configuration to create \(X_i\). The same rendered \(X_i\) is reused for all expert edits of that source image.
6. **Load and convert the expert TIFF.** Read its embedded ICC profile and convert it into the same common color representation used for \(X_i\) and the model target.
7. **Apply the validated geometric mapping.** Align/crop/resize the input and target consistently under the documented pair-preprocessing rule.
8. **Write or expose a manifest record.** Store the source basename, split, expert, DNG path, TIFF path, catalog image ID, XMP/settings identifier, preprocessing version, and control-schema version.
9. **Create the training sample.** Return the input image tensor, condition vector, target tensor, and optional identifiers/diagnostic metadata.

Do not regard a record as trainable merely because a DNG and TIFF share a basename. The matching catalog settings record is also required for a preference-conditioned sample.

### 6.3 Dataset and split behavior

The full FiveK dataset has five expert renditions per source image. All five records from one source photograph must remain in the same partition:

- if source image \(i\) is in training, all its expert variants are training records;
- if source image \(i\) is in validation, all its expert variants are validation records;
- if source image \(i\) is in test, all its expert variants are test records.

Never split individual expert renditions independently. Otherwise, the same source photograph could appear in training and test with a different expert target, causing source-image leakage and an overly optimistic evaluation.

The utility's split definitions should be the starting point. The observed split counts were 3,500 training, 500 validation, and 1,000 testing photographs, with a nine-image debug subset. Verify the actual downloaded JSON files before relying on those counts.

The debug/pilot split is for pipeline validation, not credible model evaluation. Do not use the nine pilot images as a final held-out test set if they are part of the utility's debug/sample workflow and do not assume they are independent of the standard split files.

### 6.4 Input and target tensors

After the preprocessing contract is finalized:

- image input \(X\): floating-point tensor with three color channels, in the documented channel order, color representation, and numeric range;
- condition \(P\): fixed-length floating-point/categorical-encoded feature vector, using the saved schema and training-fitted normalization;
- target \(Y\): floating-point tensor with three color channels in the exact same color representation, spatial dimensions, channel order, and numeric range as \(X\).

The training pipeline must fail loudly or quarantine a sample when it encounters an invalid channel count, incompatible dimensions, invalid profile, missing required settings, NaN/Inf values, or a manifest mismatch. Do not silently skip data-quality problems without recording them.

### 6.5 Initial conditional U-Net concept

The initial architecture is a compact U-Net suitable for the available hardware.

A candidate architecture has these conceptual parts:

1. **Image encoder:** extracts visual features from \(X\) at multiple spatial resolutions.
2. **Condition MLP:** maps \(P\) into a learned embedding.
3. **Condition injection:** injects the embedding into selected encoder/bottleneck/decoder feature maps. One candidate is FiLM-style modulation:

   \[
   F' = \gamma(P) \odot F + \beta(P)
   \]

   where \(F\) is an image feature map and the MLP predicts channel-wise scale and offset values from the condition.

4. **Image decoder:** reconstructs a three-channel edited image \(\hat{Y}\) at the required spatial resolution.

FiLM is a design candidate, not a mandatory implementation choice. Concatenation, multi-scale modulation, or other simple conditioning mechanisms may be compared if there is a clear experimental reason. Keep the initial model small enough to train on an RTX 4060 with 8 GB VRAM and 32 GB system RAM.

The model must receive the condition vector during both training and inference. Do not accidentally implement an image-only network and merely store the settings beside the samples.

### 6.6 Initial objective and optimization

Start with a straightforward supervised pixel reconstruction objective, such as mean absolute error (L1):

\[
\mathcal{L}_{L1} = \frac{1}{N}\sum_{p=1}^{N} |\hat{Y}\_p-Y_p|
\]

where the sum is over valid output pixels/channels in a batch.

L1 is an initial baseline, not a claim that pixel loss fully measures photographic quality. Later experiments may add a perceptual, structural, or color-related term, but additions must be motivated and evaluated rather than accumulated without justification. If a combined loss is used, document its terms and weights.

Compute reconstruction loss only over spatially corresponding valid pixels. Do not train across unverified crop offsets. Log training and validation losses separately. Use the validation set for model selection and hyperparameter decisions; reserve the test set for final evaluation.

### 6.7 Image-only baseline and conditioning ablation

Train/evaluate an image-only U-Net baseline:

\[
\hat{Y}=g\_\phi(X)
\]

It receives the same image data and targets but does not receive \(P\). Compare it with the preference-conditioned network under equivalent data splits and a fair training/evaluation setup.

This comparison asks whether explicit editing controls improve the generated result beyond what the network can learn from image content and the distribution of expert targets alone. If the conditional model does not outperform the image-only baseline on relevant measures or preference-following checks, do not claim that conditioning adds value.

Ablations may compare:

- compact versus broader Develop-control vectors;
- alternative condition-injection locations/mechanisms;
- image-only versus preference-conditioned models;
- optionally, different loss formulations.

Change one major factor at a time where practical so that results remain interpretable.

### 6.8 Practical training on the available hardware

Hardware context: RTX 4060 with 8 GB VRAM and 32 GB system RAM.

- Do not begin with full-resolution, large-batch training.
- Start with controlled resizing or paired patches/crops and a small batch size.
- Measure GPU memory and throughput before increasing patch size, batch size, or channel width.
- Mixed-precision training may be used if numerically stable.
- Gradient accumulation may be used when a larger effective batch is useful but the VRAM limit prevents a larger physical batch.
- Cache deterministic DNG renders and target color conversions after their configuration is finalized; record the preprocessing version so stale caches are not mistaken for current data.
- Use the same geometric augmentation for the input and target. Do not independently transform them.
- Do not apply arbitrary color augmentation to the input or target without considering that it changes the relationship to the conditioning vector and expert edit. Color augmentation can invalidate the supervised condition-target relationship.
- Do not use patches from the same source image across different partitions.
- Save checkpoints, configuration, control schema, normalization values, dataset-manifest version, and random seeds needed to reproduce an experiment.

The first training run should be a small pipeline smoke test on a few validated records, not a claim of model quality. The nine-image pilot can verify that the Dataset, DataLoader, forward pass, loss, and checkpointing work; it cannot establish robust generalization.

### 6.9 Evaluation

Evaluate on held-out source photographs. Report quantitative metrics such as L1/MAE, PSNR, or SSIM when appropriate, but do not treat any one metric as a complete measure of aesthetic quality or preference satisfaction. Include visual comparisons and structured checks that changing \(P\) changes the output in a plausible direction.

At minimum, examine:

1. input rendering \(X\);
2. target expert TIFF \(Y\);
3. generated output \(\hat{Y}\);
4. condition values \(P\);
5. image-only baseline output;
6. preference-conditioned output.

When testing preference sensitivity, change one or more control values while holding the input image fixed. Check whether the output responds in a stable and understandable way. Do not assume that every slider will have a monotonic or visually isolated effect unless it has been tested.

The held-out test results must be produced only after the model and settings have been selected using training/validation data.

---

## 7. Inference design and user-facing behavior

Inference is the deployment-time use of the trained model. It is not the same process as training: no expert TIFF or catalog lookup should be required for an ordinary user photograph once the model and its control schema are packaged.

### 7.1 Inference contract

The initial inference contract is:

```text
Input photograph (initially a DNG)
        │
        ▼
Fixed RAW-to-RGB rendering
        │
        ├────────────────────────────┐
        │                            │
        ▼                            ▼
RGB image X                 User-selected Develop controls
                                     │
                                     ▼
                            Encode/normalize as P
                                     │
        └──────────────┬─────────────┘
                       ▼
              Conditional U-Net
                 fθ(X, P)
                       │
                       ▼
             Generated edited image Ŷ
                       │
                       ▼
        Output conversion / export / display
```

The model takes **both** the rendered image and the numerical preference vector. It returns an edited image. It does not return a text explanation, a predicted expert identity, or a list of suggested sliders.

### 7.2 Inference steps

1. **Load a compatible model package.** Load model weights, architecture configuration, control-schema version, feature order, categorical encoders, normalization statistics, color/preprocessing configuration, and expected input range.
2. **Read the input photograph.** For the initial scope, use the same supported DNG input path as training. A JPEG or other already-rendered RGB image must not be treated as equivalent without a defined conversion path and domain-generalization evaluation.
3. **Render the input consistently.** Apply the same RAW-to-RGB settings used to create training inputs. A change in camera white balance, gamma, output color space, or rawpy rendering options changes the model input distribution.
4. **Collect the user's editing controls.** The controls must map to the same semantic fields and units used in the training schema.
5. **Encode the condition.** Apply the saved feature order, categorical encoding, missing-value rules, and training-fitted normalization. Do not calculate new normalization statistics from the current user's input.
6. **Check condition validity.** Detect missing required controls, invalid values, and values outside the supported training distribution. Report or handle them using an explicit policy; do not silently reinterpret them.
7. **Run the conditional model.** Compute \(\hat{Y}=f\_\theta(X,P)\).
8. **Convert and export the output.** Convert the model output to the intended display/export color space, preserve appropriate bit depth where supported, and write an accurate color profile. Display conversion must not be confused with the model's internal working representation.

### 7.3 How user preferences connect to training labels

During training, \(P*{i,e}\) comes from the expert's Lightroom/Camera Raw Develop record. During inference, \(P*{user}\) comes from the user's chosen controls or from a separately defined mapping from a higher-level preference to those controls.

For the model to interpret the two consistently:

- The same control must mean the same thing at training and inference.
- Units and numeric ranges must match.
- The feature order and missing-value conventions must match.
- The same categorical encodings and normalization must be used.
- The model must be tested on combinations and ranges representative of the intended user inputs.

The initial implementation should expose direct numerical settings internally. High-level labels such as “warm,” “brighter,” “cinematic,” “soft,” or “vibrant” may later be translated into a numerical Develop vector, but that mapping is not automatically learned from this dataset. It must be designed, documented, and tested separately. Do not pass arbitrary text strings to the U-Net as though they were already valid numerical controls.

### 7.4 Output resolution and large images

The model's training resolution and inference resolution must be compatible. If training uses resized images or patches but the application should process full-resolution photographs, design and validate a full-resolution inference strategy.

Possible strategies include resizing the complete image or tiled/overlapping patch inference. Tiling requires careful handling of borders and blending to avoid seams. Do not promise full-resolution preservation until the strategy is implemented and evaluated.

### 7.5 What inference cannot promise

The model is an approximation learned from FiveK examples. It cannot guarantee:

- an exact reproduction of Lightroom's rendering engine;
- identical results for arbitrary slider combinations never represented in training;
- reliable extrapolation far outside the training settings distribution;
- that a small control vector captures every creative decision in an expert TIFF;
- that a named style such as “cinematic” has a unique, objectively correct numerical representation;
- that it will generalize equally well to all camera models, file formats, lighting conditions, or image genres.

The initial system should be presented as a learned photo-enhancement model guided by numerical editing preferences—not as a drop-in Lightroom replacement.

---

## 8. Core limitations and interpretation of results

### 8.1 Incomplete conditioning creates ambiguous targets

The expert TIFF may reflect many settings that are not included in the selected model vector. If the model receives only Exposure, Contrast, Temperature, Tint, Highlights, Shadows, Whites, Blacks, Vibrance, and Saturation, but the target also reflects an unrepresented tone curve, HSL adjustment, local mask, crop, or other setting, then the input pair \((X,P)\) does not fully specify the target.

The same or very similar \((X,P)\) can be associated with different expert TIFFs because of omitted settings or subjective choices. A model trained with a pixel loss may learn a compromise/average across these targets. This is a data/conditioning limitation, not necessarily an architecture bug.

Mitigations:

- audit which settings vary across expert records;
- expand the control vector only when fields can be represented and validated reliably;
- compare compact and broader control schemas;
- report ambiguity honestly;
- do not claim the model can control an adjustment that is not represented in its input.

### 8.2 FiveK expert edits are not controlled interventions

The five experts independently edited photographs. The dataset is not a one-slider-at-a-time experiment in which every control was varied while all other controls were held constant.

Therefore, the model learns statistical relationships among image content, the recorded settings, and expert outputs. It does not establish causal effects of individual Lightroom sliders. A correlation between a setting and an output characteristic does not prove that the slider alone caused that characteristic.

### 8.3 Generalization and out-of-distribution settings

The model is trained on a finite distribution of expert settings. Arbitrary combinations of slider values may be rare or absent. Interpolation between familiar combinations may work, but it must be tested; extrapolation beyond observed ranges is especially uncertain.

Track the training distribution of each parameter and important combinations. Mark or warn about unsupported inputs where appropriate. Do not silently imply that every possible slider combination is reliable.

### 8.4 Content-aware behavior must be demonstrated

A convolutional U-Net can use spatial context, but its architecture alone does not prove that edits are meaningfully content-aware. The project must demonstrate this with fair baselines and qualitative/quantitative tests. Avoid unsupported claims such as “the model understands the scene” or “the model edits each object semantically.”

The more defensible claim is that the model learns a spatially varying image transformation conditioned on image features and requested Develop controls, subject to experimental evidence.

### 8.5 Scene metadata is separate from Develop settings

FiveK scene categories (such as subject, light, location, and time) describe the photograph. They are not the expert's requested editing controls.

The photograph itself already contains visual information about its content. Do not add scene metadata to the first model by default. Keep it available for dataset analysis or a later ablation such as \(f(X,P,M)\), where \(M\) is scene metadata. If metadata is used at inference, the system must have a way to obtain it (user input or a separate predictor). Camera metadata may be useful for preprocessing diagnostics, but it is not a substitute for Develop settings.

---

## 9. Implementation workflow and non-negotiable rules

1. **Read `PROJECT_PROGRESS.md` before starting work.** It records completed work and current blockers.
2. **Do not repeat completed work.** Check whether an existing script, artifact, or report already answers the question before creating another one.
3. **Preserve originals.** Never overwrite downloaded DNGs, TIFFs, the original archive, or `fivek.lrcat`. Derived files belong under clearly named project-owned metadata, interim, processed, or output directories.
4. **Use the utility-managed dataset for working DNG/TIFF files.** The original archive is retained for the Lightroom catalog (and any required catalog companion data), not as a second working copy of every DNG.
5. **Keep data provenance explicit.** Record whether a file came from the pilot/full utility download, the catalog, or a project preprocessing step.
6. **Use the utility's basename and file-path records where possible.** Avoid rebuilding its download/pairing functionality.
7. **Do not infer expert identity from virtual-copy names.** Use A–E collection membership.
8. **Do not treat a dimension mismatch as proof of spatial misalignment.** Verify actual correspondence.
9. **Do not apply a crop, warp, resize, or color conversion to training data until its rule is documented and tested.** Diagnostic transformations must not silently become training preprocessing.
10. **Use one explicit preprocessing configuration for all samples.** Log options and output properties; version the configuration.
11. **Keep source-image splits intact.** All five expert renditions for one source must stay in the same train/validation/test partition.
12. **Do not start full model training before the pilot manifest, paired preprocessing, and settings correspondence are validated.**
13. **Condition the actual model on the parameter vector.** Merely storing the settings beside an image-only model does not satisfy the project direction.
14. **Save the control schema with the checkpoint.** A model checkpoint without its feature order, encoders, normalization, and preprocessing configuration is not a complete inference artifact.
15. **Do not claim causal slider effects.** FiveK edits are independently authored examples, not controlled interventions.
16. **Do not change the project into a chatbot, preset collection, expert-style-only application, or a different dataset/model direction without discussing the change first.** Expert-style conditioning is only a fallback if numeric Lightroom settings cannot be mapped reliably.
17. **State evidence levels honestly.** Distinguish `verified`, `strongly indicated`, `not yet tested`, and `assumed`. Never promote a diagnostic heuristic into a guarantee.
18. **Explain new code before asking the user to run it.** The user wants to understand the purpose of each stage, not blindly execute scripts.
19. **Do not assume the model can process arbitrary input formats.** Keep initial inference to the validated DNG-to-RGB path unless additional formats are explicitly supported and tested.
20. **Keep experiments reproducible.** Record code/config versions, data-manifest version, split, control-schema version, random seed, model settings, and evaluation artifacts.

---

## 10. Current status and next priorities

### 10.1 Current evidence status

| Area                      | Current status                                                                                                             |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Project direction         | GO; preference-conditioned image enhancement with FiveK                                                                    |
| Utility download          | Nine-image `debug` pilot downloaded; includes DNGs and five expert TIFFs per image                                         |
| Original archive          | Contains the Lightroom catalog; catalog extraction is the remaining reason to access the archive                           |
| Catalog structure         | 60,000 image/version records, 60,000 XMP records, 5,000 source-file records observed; A–E expert collections identified    |
| One expert mapping sample | Verified for `a0067-kme_213.dng`; not yet a complete pilot export                                                          |
| XMP settings extraction   | Selected active `HasSettings=True` blocks inspected for one five-expert sample; all 45 pilot records still need validation |
| DNG/TIFF filename pairing | Established for the 45 pilot pairs                                                                                         |
| Geometry                  | Strong SIFT/RANSAC correspondence for all 45 pairs; exact crop mapping still needs validation                              |
| Color pipeline            | TIFF ICC profiles inspected; final common color space/transfer encoding and rawpy configuration not locked                 |
| Model architecture        | Conditional U-Net with MLP conditioning is the working proposal; not implemented/validated as a final architecture         |
| Training                  | Not ready for full training; pilot pipeline gates remain                                                                   |
| Inference                 | Contract defined here; not implemented/validated                                                                           |

### 10.2 Immediate next priorities

Work in this order. Do not skip ahead to full training:

1. **Catalog access:** Extract `fivek.lrcat` (and any actual catalog companion data if present) from the original archive. Do not unpack the duplicate DNG collection just for this purpose. Keep the archive until extraction is verified.
2. **Pilot catalog mapping:** Map the nine pilot originals to their A–E Lightroom catalog records using collection membership. Export the mapping and verify each expert association.
3. **Pilot Develop settings:** Extract and validate the active Develop settings for all 45 expert records. Preserve complete raw dictionaries and create the candidate model-control schema separately.
4. **Geometry:** Verify crop origin and exact coordinate mapping for representative pairs, then validate the rule across all 45 pairs.
5. **Color pipeline:** Finalize a fixed RAW-to-RGB and TIFF-to-common-color-space pipeline, including bit depth and transfer encoding.
6. **Manifest:** Build a manifest of up to 45 complete `(input, preferences, target)` records and report missing/ambiguous matches explicitly.
7. **DataLoader:** Implement and test the PyTorch Dataset/DataLoader on validated pilot records. Verify paired transformations and tensor shapes/ranges.
8. **Model smoke test:** Implement the smallest conditional U-Net experiment, including the parameter encoder and actual condition injection. Confirm forward pass, loss computation, backpropagation, and checkpoint save/load.
9. **Baseline:** Implement the image-only U-Net comparison under the same data conditions.
10. **Scale data:** Only after the pilot gates pass, download the full required utility splits and extract the corresponding expert settings for the 25,000 expert collection members.
11. **Train and evaluate:** Train using source-image-level partitions, select with validation data, and report held-out test metrics and preference-sensitivity tests.
12. **Inference validation:** Verify that a saved model package can process a new supported DNG and a valid user-supplied numerical control vector without access to the Lightroom catalog or expert TIFFs.

The current decision remains **GO on the project direction; continue validating the numeric preference-conditioned data pipeline.** If the image pairs are valid but numeric settings cannot be reliably mapped to their TIFFs, explicitly reassess a fallback such as expert/style conditioning rather than silently changing the project's meaning.
