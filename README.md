# AlloViewer

AlloViewer is a web-based software platform for standardized and traceable interpretation of physical HLA antibody diagnostics.

It supports automated analysis of:

- CDC-based HLA antibody specificity testing using commercial test-cell panels, also referred to as CDC-PRA
- complement-dependent cytotoxicity crossmatch assays, also referred to as CDC-XM
- flow cytometry crossmatch data from `.fcs` files, also referred to as FC-XM

The project contains a Python/FastAPI backend and a TypeScript/React frontend.

> **Research use only.** AlloViewer is an experimental software tool. It is not certified or approved for clinical diagnostics, treatment decisions, transplant allocation, donor-recipient compatibility decisions, or patient management.

---

## Website

Public website:

[https://alloviewer.org](https://alloviewer.org)

Backend API:

[https://alloviewer.onrender.com](https://alloviewer.onrender.com)

Documentation:

[https://alloviewer.readthedocs.io](https://alloviewer.readthedocs.io)

Video tutorials:

[AlloViewer video tutorials](https://www.youtube.com/@AlloViewer)

---

## Purpose

AlloViewer was built to provide a standardized and traceable way to analyze physical HLA antibody diagnostics.

Manual interpretation of CDC microscopy and FC-XM data can vary between operators, runs, local protocols, and software settings. AlloViewer aims to reduce this variability by applying fixed analysis steps, preserving quantitative intermediate outputs, and making assay-specific workflows accessible through a web interface and API.

AlloViewer is not intended to replace expert laboratory judgment. Results require independent review, local validation, and compliance with applicable institutional and regulatory rules before any operational or clinical use.

---

## Supported workflows

### CDC-PRA

The CDC-PRA workflow supports CDC-based HLA antibody specificity analysis using commercial test-cell panels.

Users upload:

- an Excel-based panel layout
- a folder of microscopy images

AlloViewer maps images to wells, segments lymphocytes, classifies cells using positive and negative controls, calculates well-level cytotoxicity, and maps the observed reactivity pattern to the uploaded panel layout.

The goal is to support candidate HLA antibody specificity inference from CDC panel reactivity patterns.

### CDC-XM

The CDC-XM workflow supports image-based complement-dependent cytotoxicity crossmatch analysis.

Users upload microscopy images, define well roles, review the plate layout and scan order, and run automated well-level analysis.

Supported well roles include:

- sample
- positive control
- negative control
- IgM control
- empty

The IgM control can be used to check whether Dithiothreitol, or DTT, treatment effectively reduces IgM-mediated reactivity.

### FC-XM

The FC-XM workflow supports flow cytometry crossmatch analysis from `.fcs` files.

Users upload FCS files, assign them to negative control, positive control, or sample cards, review the detected marker panel, and run automated analysis.

The FC-XM workflow includes:

- FCS upload and sample assignment
- marker panel review
- quality control
- lymphocyte selection
- marker-informed population detection
- population-specific IgG readout extraction
- summary report generation

---

## Technology stack

### Backend

- Python
- FastAPI
- Uvicorn
- NumPy
- PyTorch
- scikit-image / OpenCV-style image processing
- flow cytometry processing tools
- ReportLab for PDF output
- Render deployment

### Frontend

- TypeScript
- React
- Vite
- Tailwind CSS
- i18next
- Vercel deployment

---

## Installation

### Requirements

- Git
- Python 3.10, 3.11, or 3.12 and pip
- Node.js and npm for the frontend

### Clone the repository

```bash
git clone https://github.com/TarikExner/alloviewer.git
cd alloviewer
```

### Install the Python backend

From the repository root, create a virtual environment and install the package in editable mode:

```bash
python -m venv .venv
```

Activate the virtual environment on Linux/macOS:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then install the Python package:

```bash
python -m pip install --editable .
```

### Install the frontend

From the repository root:

```bash
cd ui
npm install
cd ..
```

The backend and frontend are installed separately. See the development commands below for running the application locally.

---

## Data handling

AlloViewer processes uploaded microscopy images, Excel layouts, and FCS files. Uploaded files should be treated as temporary data.

Recommended backend behavior:

- Store uploaded files in job-specific temporary folders.
- Delete raw uploaded files after analysis when no longer needed.
- Keep only required outputs for a limited time.
- Run periodic cleanup for old job folders.
- Do not store identifiable patient data unless the deployment has the required legal, institutional, and ethical basis.

Recommended temporary storage pattern:

```text
/tmp/alloviewer_jobs/{job_id}/
```

Do not store uploaded user files inside the Git repository.

---

## Data availability

The following datasets and figure source data associated with the AlloViewer study are publicly available on Zenodo:

- **Subset of simulated microscopy image data:** [![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20855843.svg)](https://doi.org/10.5281/zenodo.20855843)
- **Acquired microscopy data used for analysis (including Figure 4) or referenced by the figures:** [![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20963451.svg)](https://doi.org/10.5281/zenodo.20963451)
- **Flow cytometry raw data:** [![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21396263.svg)](https://doi.org/10.5281/zenodo.21396263)
- **Source data used to generate the figures:** [![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20963490.svg)](https://doi.org/10.5281/zenodo.20963490)

These Zenodo records provide research datasets and figure source data; they are not an archived release of this source-code repository.

---

## Use policy

AlloViewer is provided for research use, method development, teaching, and workflow evaluation.

AlloViewer is not certified, approved, or validated as a stand-alone clinical diagnostic system.

Outputs generated by AlloViewer must not be used as the sole basis for:

- clinical diagnosis
- donor-recipient compatibility assessment
- transplant eligibility assessment
- organ allocation
- treatment decisions
- patient management

All results require independent review by qualified laboratory or clinical experts.

Users are responsible for validating AlloViewer in their own laboratory setting and for complying with applicable institutional, regulatory, quality-management, and data-protection requirements.

The authors and developers do not accept responsibility for clinical, regulatory, operational, or financial decisions made on the basis of unvalidated software output.

---

## Known limitations

- The current version is intended for research and workflow evaluation.
- The software has not been established as a stand-alone clinical decision system.
- External and prospective multi-center validation is required before routine clinical decision support.
- FC-XM analysis may depend on marker panel design, compensation, instrument settings, sample quality, and local interpretation rules.
- CDC image analysis may be affected by staining failures, poor focus, debris, rare artifacts, unusual lymphocyte morphology, or local imaging conditions.
- Free hosting tiers may sleep or restart services.
- Large uploads may hit hosting memory, time, or storage limits.

---

## Development commands

### Frontend

```bash
cd ui
npm install
npm run dev
npm run build
```

### Backend

From the repository root, with the Python environment activated:

```bash
python -m uvicorn app.main:app --reload --port 8000
```

---

## Authors and affiliations

AlloViewer was developed by:

- Dr. med. Dr. rer. nat. Cassian Afting
- Dr. med. Tarik Exner

with collaborators from:

- Institute for Transfusion Medicine and Immunohematology, German Red Cross Blood Donation Service Baden-Württemberg-Hessen, Frankfurt, Germany
- Division of Rheumatology, Department of Medicine V, Heidelberg University Hospital, Heidelberg, Germany
- Institute for Clinical Transfusion Medicine and Immunogenetics Ulm, German Red Cross Blood Transfusion Service Baden-Württemberg-Hessen and University Hospital Ulm, Ulm, Germany
- Institute of Transfusion Medicine, University of Ulm, Ulm, Germany
- Goethe University Hospital Medical School, Frankfurt, Germany

---

## Contact

Corresponding contacts:

**Dr. med. Dr. rer. nat. Cassian Afting**  
Institute for Transfusion Medicine and Immunohematology  
German Red Cross Blood Donation Service Baden-Württemberg-Hessen  
Frankfurt, Germany  
Email: c.afting@blutspende.de

**Dr. med. Tarik Exner**  
Division of Rheumatology, Department of Medicine V  
Heidelberg University Hospital  
Heidelberg, Germany  
Email: Tarik.Exner@med.uni-heidelberg.de

Website contact page:

[https://alloviewer.org/contact](https://alloviewer.org/contact)

---

## Citation

If you use AlloViewer in your work, please cite the associated preprint:

Afting C, Semmler A-L, Oulghazi S, Ries JI, Lichtenberg AE, Jaeger JF, Merk C, Fuerst D, Lorenz H-M, Tonn T, Seidl C, Exner T. **Simulation-Trained Deep Learning for Automated Cell-Based HLA Antibody Assay Interpretation in Pre-Transplant Diagnostics.** *medRxiv*. 2026. [https://doi.org/10.64898/2026.07.23.26358785](https://doi.org/10.64898/2026.07.23.26358785) ([version 1](https://www.medrxiv.org/content/10.64898/2026.07.23.26358785v1)).

---

## License

AlloViewer is intended to be made available under the Creative Commons Attribution 4.0 International License, or CC BY 4.0, unless stated otherwise.

Please verify the final license against the manuscript, preprint server, journal, and repository license file before public release.

# Reproducing the AlloViewer paper analyses

These scripts were used for simulated CDC image creation, UNet training, segmentation validation, CDC scoring and review exports, and FCXM validation. Execute them **from the analysis working directory**, not from this `scripts/` directory. Slurm output paths, data paths, and model paths are relative to the directory from which the job is submitted.

This README identifies the reproducible stages and the remaining manual or legacy steps. The scripts included here were copied from the supplied working versions; they have **not** been modified to resolve those gaps. They assume the AlloViewer Python package and its dependencies are installed and that a Slurm cluster with `cpu-single` and `gpu-single` partitions is available.

## Working directories

Keep the code in its repository and input/output files in a separate analysis directory:

```text
workspace/
├── <repository>/
│   └── alloviewer/dev/
│       ├── scripts/                 # the scripts in this directory
│       ├── figures/                 # Python figure modules
│       ├── segmentation/            # simulator and UNet training
│       └── validation/              # validation and supplementary tables
├── analysis/                         # run Slurm commands from here
│   ├── logs/
│   ├── ext_images/
│   ├── region_annotations/
│   ├── image_datasets/
│   ├── models/
│   ├── results/
│   ├── experiment_readout_images/   # Frankfurt CDC source images
│   ├── berlin_validation/           # Berlin CDC images
│   ├── expert_scoring_tile_exports/ # real-image segmentation benchmark tiles/manifest
│   ├── manual_segmentations/csv/    # manually annotated real-image cell regions
│   ├── flow_data/                   # Ulm FCXM data/manual references
│   ├── flow_data_ffm/               # Frankfurt FCXM data/manual references
│   └── unet_median_disagreement_review/  # completed ImageJ macro reviews
└── figures/                          # final PDF/PNG outputs
```

In the shell, set the paths explicitly (replace the placeholder with your actual repository path):

```bash
cd /absolute/path/to/workspace/analysis
export ALLOVIEWER_REPO=/absolute/path/to/workspace/<repository>
export PYTHONPATH="${ALLOVIEWER_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
SCRIPTS="${ALLOVIEWER_REPO}/alloviewer/dev/scripts"
mkdir -p logs image_datasets models results ../figures
```

Install the same Python environment and record the software versions, checkpoint hashes, seeds, and CellPose-SAM version/settings used for the reported results. Do not mix intermediate CSVs from different runs.

## 0. Prepare real-image camera-style references

Generate the image intensity quantile cache and both raw and normalized camera-style feature caches **before** generating the synthetic datasets. The real reference image folders are defined by `EXT_IMAGES_FOLDERS` in `histogram_capture.py`. `./region_annotations` must contain the reviewed region masks. Reference images used here are development material, not independent test data.

Run the following from the `analysis` directory (preferably in an allocated compute session):

```python
from alloviewer.dev.segmentation.image_simulation.histogram_capture import (
    EXT_IMAGES_FOLDERS,
    STYLE_QUANTILE_CACHE_PATH,
    STYLE_CACHE_PATH,
    load_or_build_quantile_band_cache,
)
from alloviewer.dev.figures.camera_style_utils import (
    rebuild_style_feature_cache,
    get_feature_cache_path,
)

load_or_build_quantile_band_cache(
    folders=EXT_IMAGES_FOLDERS,
    annotation_dir="./region_annotations",
    cache_path=STYLE_QUANTILE_CACHE_PATH,
    force_recompute=False,
    sample_pixels_per_image=100_000,
    n_quantiles=1024,
    min_region_pixels=2048,
    min_local_background_pixels=512,
)

for normalized in (False, True):
    rebuild_style_feature_cache(
        folders=EXT_IMAGES_FOLDERS,
        cache_path=STYLE_CACHE_PATH,
        annotation_dir="./region_annotations",
        normalize_imgs=normalized,
        use_reviewed_regions=True,
        require_annotations=True,
    )
    print(get_feature_cache_path(STYLE_CACHE_PATH, normalized=normalized))
```

Record the exact reference-image and annotation lists to document independence from the final evaluation cohorts.

## 1. Generate synthetic image datasets

```bash
bash "$SCRIPTS/dataset_generation.sh"
```

This submits **eight CPU Slurm jobs** (not a single sequential job):

| Mode | Train | Separately generated `val` | Test |
| --- | ---: | ---: | ---: |
| `crop_well_resize` | 50,000 | 5,000 | — |
| `pad_resize` | 50,000 | 5,000 | — |
| `tiles` | 50,000 (one tile/record) | 5,000 | 5,000 (`n_tiles=-1`) |
| `fullres` | — | — | 1,000 |

The outputs are written to `./image_datasets/<mode>_<split>.h5`, such as `tiles_train.h5` and `fullres_test.h5`. The **internal 700-image training/validation split** is implemented by the UNet trainer within each `*_train.h5`; it is not the separately generated `*_val.h5` file. Check that the eight jobs finish successfully before proceeding.

## 2. Train the UNet models

```bash
bash "$SCRIPTS/unet_training.sh"
```

This submits **nine GPU jobs**: small/medium/large UNet models for each of `tiles`, `crop_well_resize`, and `pad_resize`. Inputs are `./image_datasets/<mode>_train.h5`; trained model files are expected under `./models`. Review training logs and record the specific checkpoint used in the published comparisons. The final small tiles model is referenced by later scripts as `best_small_tiles_S512_seed187.pth`.

**Important:** `unet_training.sh` trains models only. It does **not** export full-resolution images as TIFF. If TIFF files are needed for an external annotation workflow, export them separately with `alloviewer.dev.segmentation.export_h5_to_tiff` and document the source HDF5 file. TIFF export is not required for the automated UNet training step.

## 3. Figure 3 — segmentation validation

### Figure 3C: UNet performance on simulated evaluation data

```bash
sbatch "$SCRIPTS/training_validation.sh"
```

This is a GPU array of **nine** combinations (three UNet sizes by three dataset modes). It invokes `alloviewer.dev.validation.training_sim_validator.run_single_training_validation` and saves per-configuration CSVs in `./results`. Use the selected small tiles configuration for the main Figure 3 analysis.

### Figure 3D and Supplementary Figure S7: manual real-image annotations

Input files must already exist in `expert_scoring_tile_exports/images`, `expert_scoring_tile_exports/manifests/tile_manifest.csv`, and `manual_segmentations/csv`. These include the completed human annotations from Frankfurt and Berlin.

```bash
JOB_ID=$(sbatch --parsable "$SCRIPTS/manual_Cellpose_validation_v2.sh")
sbatch --dependency="afterok:${JOB_ID}" "$SCRIPTS/merge_manual_Cellpose_validation_v2.sh"
```

Eight GPU shards compare the small UNet with CellPose-SAM, then merge to `./results/manual_segmentation_comparison_v2.csv`. The job uses a fixed CellPose diameter of 10 pixels unless overridden. The per-image real-image comparison is consumed by Figure 3D and Supplementary Figure S7. Keep annotator identities and source-image identities when reporting counts.

### Figure 3E and Supplementary Figure S8: simulated UNet–CellPose-SAM comparison

The historical runner is:

```bash
sbatch "$SCRIPTS/simulated_CPIJ_validation.sh"
```

It invokes `alloviewer.dev.validation.simulated_segmentation_comparison` and writes `./results/testing_val_CPIJ_<unet_mode>_inst_seg.csv`. For the main figure use the `small` UNet output. **Legacy dependency:** this version still evaluates an ImageJ-derived baseline and requires both `./image_datasets/fullres_ground_truth.h5` and `./image_datasets/fullres_imageJ.h5`. The dataset-generation script above creates `fullres_test.h5` instead. A separate data-preparation step, or a revision of the validation module and runner to use only UNet/CellPose-SAM on the generated test HDF5, is needed for complete reruns. Do not rename an HDF5 file without checking its internal layout or state that the ImageJ code has been removed. The final paper may omit the ImageJ result rows.

## 4. Figure 4 — CDC well scoring and targeted manual correction

First ensure the three human scoring records per image have been merged into the Frankfurt and Berlin scoring input CSVs. The runners assume the source image folders and corresponding `expert_scoring_long.csv` files are present.

```bash
sbatch "$SCRIPTS/readout_scoring_validation.sh"
```

This runs `alloviewer.dev.validation.readout_scoring` and generates `./results/readout_scores_with_unet.csv` and `./results/readout_unet_only.csv`. The runner refuses to overwrite existing CSV files unless `FORCE=1` is set.

Export the images for **all AlloViewer-versus-three-human-median ordinal disagreements**:

```bash
sbatch "$SCRIPTS/run_segmentation_annotation_large.sh"
```

The output under `./unet_median_disagreement_review` is reviewed manually using `AlloViewer_FP_FN_FSG_FSO_Annotator_v1_0_0.ijm`. The reviewer supplies the resulting `combined_image_summary.csv` and `combined_fp_fn_fsg_fso_errors.csv` for each center/review batch. This human step cannot be reproduced from the Slurm scripts alone.

Then prepare the corrected Figure 4 tables from the completed reviews:

```python
from alloviewer.dev.figures.figure_data_generation import prepare_figure4_review_data

scoring, reviewed = prepare_figure4_review_data(
    scores_csv="./results/readout_scores_with_unet.csv",
    review_root="./unet_median_disagreement_review",
    output_dir="./results",
)
```

Inspect `figure4_scoring_issues.csv`, `figure4_unreviewed_disagreements.csv`, `figure4_unmatched_macro_reviews.csv`, `figure4_invalid_corrections.csv`, and the review summary before using the scores in Figure 4. The figure reads `figure4_all_scoring_images.csv`, `figure4_review_image_scores.csv`, and a separate `calibration_data.dict` (the calibration example must be generated using the project's existing figure-data preparation code).

## 5. Figure 5 — flow cytometry validation

Place Ulm input FCS/manual-gate data in `./flow_data` and Frankfurt data in `./flow_data_ffm`. Run:

```bash
sbatch "$SCRIPTS/flow_validation_updated.sbatch"
```

The CPU Slurm array uses 71 tasks: 21 Ulm experiments (4 development plus 17 additional experiments) and 50 Frankfurt experiments. Each task runs the configured algorithm settings. The runner automatically merges all successful tasks after it detects 71 completion markers. Final files in `./results` are:

- `flow_validation_metrics_long.csv`
- `flow_validation_summary.csv`
- `flow_validation_runs.csv`
- `flow_validation_igg_median_ratios.csv`

Check every task for success and verify the merge marker and final CSVs. In the main paper Figure 5 the production PARC configuration is selected from these results. The manual-gate reference data and input FCS files must be provided separately.

## 6. Render figures and supplementary tables

Run figure-generation functions from `alloviewer.dev.figures` **after** the validation CSVs have been prepared. Use the repository's final figure driver/configuration for Figures 1–3 and all supplementary figures; a complete driver script was not supplied with this shell-script collection.

The available Figure 4 and Figure 5 modules expose the following calls (using the paths from the `analysis` working directory):

```python
from alloviewer.dev.figures import DIRECTORIES, generate_all_figures

generate_all_figures(DIRECTORIES)

```

Figure 4 additionally requires `./results/calibration_data.dict`. Figure 5 panel B needs its reference Ulm sample in `flow_data`; panel A needs the corresponding sketch image. Figures 3/S7/S8 use the validation CSV files generated above. Save figures to `../figures` and keep original scripts, input IDs, and software versions with the release.

Generate Supplementary Table S1 (dataset inventory) and S3 (statistics) after all final outputs exist:

```python
from alloviewer.dev.validation.dataset_stats import Settings as DatasetSettings, run as run_s1
from alloviewer.dev.validation.stats_calculation import Settings as StatsSettings, run as run_s3

s1_rows, s1_qa = run_s1(DatasetSettings(results_dir="./results", h5_dir="./image_datasets"))
s3_table, s3_audit, s3_qa = run_s3(StatsSettings(results_dir="./results", bootstraps=5000, permutations=19999))
```

Supplementary Table S2 (FCXM acquisition panels) is maintained separately from center-specific panel metadata. It is not created by a script in this collection.


