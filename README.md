# CADVision – CAD-Based Visual Inspection System

CADVision is an automated, CPU-only computer vision tool that compares 3D CAD reference images and component segmentation masks against real assembly photographs. It aligns the CAD reference to each photograph, checks whether expected components appear present or absent, and generates annotated visual overlays alongside structured inspection reports.

---

## What Does This Project Do?

When inspecting manufactured assemblies visually, manually checking every bolt, nut, washer, or cover against a CAD model is slow and error-prone. CADVision automates the initial visual screening process:

- It loads a real photograph of a physical assembly together with its CAD reference image, component mask, and JSON part list.
- It aligns the CAD reference to the real photograph so components line up at the same pixel locations.
- It inspects each visible CAD component and determines whether it appears **present**, **absent**, or **uncertain**.
- It saves color-coded annotated images and machine-readable CSV, JSON, and HTML inspection reports.

---

## How It Works

CADVision runs a sequential, CPU-only inspection pipeline implemented in `src/cadvision/`:

1. **Load Inputs:** Automatically discovers inspection case folders, identifies the CAD image, real photograph(s), segmentation mask, and JSON component mapping from image properties rather than fixed filenames, and logs warnings for metadata mismatches.
2. **Decode Component Masks:** Reads integer stencil IDs (numeric component identifiers) from the segmentation mask, separates solid visible parts from thin 1-pixel edge slivers caused by CAD occlusion (`NOT_VISIBLE_IN_CAD_VIEW`), and removes isolated boundary speckles.
3. **Preprocess Images:** Preserves image dimensions, safely composites semi-transparent RGBA pixels onto neutral gray so alpha masks do not distort brightness statistics, and computes contrast-normalized grayscale (CLAHE), gradient magnitude (Sobel), Difference-of-Gaussians (DoG), and edge maps (Canny).
4. **Align CAD to Real:** Estimates the geometric mapping from CAD image coordinates to the real photograph using feature matching and gradient-based Enhanced Correlation Coefficient (`ECC`) optimization, checking determinant, scale, and alignment quality before accepting the transform.
5. **Inspect Each Component:** Within each aligned component region (allowing small local shifts for 3D depth parallax), measures boundary edges, interior core edge density, brightness contrast, and nearby shifted matches against the CAD reference.
6. **Classify and Score:** Assigns `PRESENT`, `ABSENT`, or `UNCERTAIN` with a normalized heuristic evidence score (`0.0` to `1.0`) and a clear reason code explaining the decision.
7. **Export Visuals and Reports:** Draws color-coded boxes, contours, and non-overlapping labels onto full-resolution images and generates per-image and batch summary CSV, JSON, and HTML files.

---

## Classification Results

Each component listed in the case JSON receives one primary status (`PRESENT`, `ABSENT`, or `UNCERTAIN`), while `RELOCATION` is a visual overlay annotation (`RelocationCandidate`) attached when a feature matching an absent component is detected nearby:

| Label | Meaning | Display Colour |
| :--- | :--- | :--- |
| `PRESENT` | Visual edges, texture contrast, and gradient structure support the component at its expected position | Green |
| `ABSENT` | Evidence indicates the component is missing at its expected location (flat surface, empty bolt hole, or shifted away) | Red |
| `UNCERTAIN` | Available evidence is insufficient for a reliable decision (occluded in CAD view, surface occlusion, or failed alignment) | Yellow |
| `RELOCATION` | Overlay annotation highlighting where a displaced feature matching an `ABSENT` part was found nearby (bounding box + arrow, not a separate status) | Orange |

---

## System Architecture

```mermaid
flowchart LR
    A["Input Files<br/>Real Photo, CAD Image, Mask, JSON"] --> B["Data Loader<br/>Case Discovery & Schema Check"]
    B --> C["Mask Decoder<br/>Stencil Decode & Visibility Filter"]
    C --> D["Preprocessing<br/>Alpha Composite, CLAHE & Gradients"]
    D --> E["Image Registration<br/>Gradient-ECC + Quality Gate"]
    E --> F{"Visible in CAD &<br/>Alignment Valid?"}
    F -- "No" --> G["UNCERTAIN<br/>Safety Gate Applied"]
    F -- "Yes" --> H["Component Inspection<br/>Edges, Core, Contrast & Relocation"]
    H --> I["Classification<br/>PRESENT / ABSENT / UNCERTAIN"]
    G --> J["Visualization & Reporting<br/>Annotated PNGs, CSV, JSON, HTML"]
    I --> J
```

### Package Modules (`src/cadvision/`)

| Module | Responsibility |
| :--- | :--- |
| `config.py` | Locates project folders, configures non-destructive output directories, and stores detection thresholds |
| `environment.py` | Verifies Python version, OS, and required CPU scientific libraries |
| `data_loader.py` | Discovers case directories structurally without hardcoded filenames and loads images/JSON safely |
| `mask_decoder.py` | Validates stencil channels, filters anti-aliasing speckles, audits CAD visibility, and exports mask crops |
| `preprocessing.py` | Handles alpha compositing cleanly and builds normalized gray, gradient, and edge representations |
| `registration.py` | Aligns CAD renders to real photos across differing resolutions/colors and writes alignment diagnostics |
| `inspection.py` | Evaluates each component using local parallax search, empty-hole vs. occlusion checks, and relocation matching |
| `visualization.py` | Renders annotated real/CAD images, status-filtered overlays, and the multi-image comparison grid |
| `reporting.py` | Writes per-image JSON/CSV reports and combined batch CSV, JSON, and HTML summaries |
| `pipeline.py` | Runs the complete end-to-end batch workflow from discovery to summary export |

---

## Project Structure

```text
CADVision/
├── src/
│   └── cadvision/        # Core Python inspection package (loading, registration, detection, reporting)
├── tests/                # Automated pytest unit and end-to-end pipeline tests
├── docs/                 # Architecture, methodology, dataset audit, and validation documentation
├── examples/             # Compact example outputs and sample JSON/CSV reports referenced below
├── outputs/              # Placeholder folder where full-resolution runtime results are generated locally
├── pyproject.toml        # Project metadata, Python version, dependencies, and pytest settings
├── requirements.txt      # Pinned CPU library versions
└── README.md             # Project overview and usage guide
```

*Note: Local virtual environment files (`.venv/`), caches, raw input images (`AI_sample_CAD/`), and large runtime PNG exports under `outputs/` are excluded from Git via `.gitignore`.*

---

## Dataset and Inputs

Each inspection case directory is expected to contain four input artifacts:

- **Real image (`.png` / `.jpg` / `.bmp`):** Physical photograph(s) of the assembled object under test.
- **CAD image (`.png` / `.jpg`):** Synthetic CAD reference render of the assembly on a clean backdrop.
- **Component mask (`.bmp` / `.png`):** Pixel-aligned segmentation image encoding integer component `StencilValue` IDs.
- **JSON component definitions (`.json`):** Component inventory listing each part's `NodeId`, `Name`, and `StencilValue`.

The original raw dataset is not included in the GitHub repository. To run the pipeline locally, place case directories under `AI_sample_CAD/` in the project root (kept strictly read-only during execution) or pass a custom `dataset_dir` in `CADVisionConfig`.

---

## Installation and Setup

Tested on **Windows 11** with **Python 3.14.0** (`requires-python >= 3.11` in `pyproject.toml`; CPU-only, no GPU required).

```powershell
git clone https://github.com/Yanshuptl18/CADVision.git
cd CADVision

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pytest
```

To verify that all required CPU libraries load cleanly (`OpenCV`, `NumPy`, `SciPy`, `scikit-image`, `scikit-learn`, `pandas`, `Matplotlib`, and `Pillow`):

```powershell
$env:PYTHONPATH = ".\src"
python -m cadvision.environment
```

*(Optionally, run `pip install -e . --no-build-isolation` if `setuptools` is installed and you prefer not setting `PYTHONPATH`.)*

---

## How to Run

Make sure `.venv` is activated in PowerShell (`.\.venv\Scripts\Activate.ps1`). If running directly from a clone without `pip install -e .`, set `$env:PYTHONPATH = ".\src"`.

### Run the Inspection Pipeline

```powershell
python -m cadvision.pipeline
```

- **Default Input Path:** `CADVisionConfig` automatically looks for cases under `.\AI_sample_CAD\` and writes all outputs strictly outside the dataset to `.\outputs\`.
- **Custom Input/Output Paths:** Call `get_default_config(project_root=..., dataset_dir=...)` or construct `CADVisionConfig` with custom `dataset_dir` and `OutputPaths` before passing it to `run_batch_pipeline(config)`.

### Run Automated Tests

```powershell
python -m pytest tests/ -v
```

*(Settings in `pyproject.toml` automatically configure `testpaths = ["tests"]` and `pythonpath = ["src"]`.)*

---

## Output Files

Running `python -m cadvision.pipeline` generates deliverables under `outputs/`:

- **Per-Image Outputs (`outputs/cases/<case_id>/<image_stem>/`):**
  - `annotated_real.png` — Real photo annotated with status boxes, contours, labels, and orange relocation arrows
  - `annotated_cad.png` — CAD reference annotated with per-part inspection verdicts
  - `registered_cad_overlay.png` — Blended CAD-to-real alignment overlay
  - `present_parts.png`, `absent_parts.png`, `uncertain_parts.png` — Status-filtered views isolating each class
  - `registration_diagnostics.png` — Four-panel initial overlap, final alignment, gradient difference heatmap, and feature match view
  - `original_real.png`, `original_cad.png` — Saved input reference copies
  - `components_report.csv`, `components_report.json` — Detailed component statuses, scores, bounding boxes, and reason codes
- **Component Masks (`outputs/component_masks/<case_id>/`):** Sanitized binary PNG masks for each CAD-visible component.
- **Combined Batch Summary (`outputs/summary/`):**
  - `CAD_Real_Inspection_Report.html` — Interactive HTML summary report linking all case visuals and component records
  - `combined_comparison_sheet.png` — Side-by-side grid comparing all processed photographs
  - `combined_components.csv`, `combined_images_summary.csv`, `combined_summary.json` — Consolidated machine-readable batch tables

---

## Results and Validation

From the latest verified batch execution (`outputs/summary/combined_summary.json`) and test run:

- **Automated Tests (`pytest`):** `12` automated tests passed (`0` failed) covering file discovery, mask decoding, alpha handling, synthetic registration, inspection state rules, occlusion/hole handling, and end-to-end deliverable generation.
- **Batch Pipeline Run (`5` real-image inputs processed across `2` assemblies):**
  - **Total component records:** `160` (`64` visible in CAD view, `96` occluded/edge-only in CAD view)
  - **`PRESENT`:** `57`
  - **`ABSENT`:** `6`
  - **`UNCERTAIN`:** `97` (`96` `NOT_VISIBLE_IN_CAD_VIEW` + `1` surface occlusion in `Case1/BG_00_TestImage3.png`)

| Case / Image | Visible / Occluded | Alignment Method (Score) | PRESENT | ABSENT | UNCERTAIN | Notable Flagged Components |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `Case1/BG_00.png` | `14 / 18` | `gradient_ecc_homography` (`0.704`) | `14` | `0` | `18` | All CAD-visible parts `PRESENT` |
| `Case1/BG_00_TestImage.png` | `14 / 18` | `gradient_ecc_homography` (`0.688`) | `12` | `2` | `18` | `SV=10`, `SV=24` missing on smooth metal |
| `Case1/BG_00_TestImage2.png` | `14 / 18` | `gradient_ecc_homography` (`0.701`) | `12` | `2` | `18` | `SV=10`, `SV=24` missing at nominal + relocated nearby |
| `Case1/BG_00_TestImage3.png` | `14 / 18` | `gradient_ecc_homography` (`0.706`) | `13` | `0` | `19` | `SV=25` surface occlusion (`UNCERTAIN`) |
| `TestCase2/BG_00.png` | `8 / 24` | `gradient_ecc_affine` (`0.609`) | `6` | `2` | `24` | `SV=30`, `SV=31` empty bolt holes (`ABSENT`) |

**Important Validation Notice:**
- These numbers are **system execution results** on the supplied sample images, **not** independently measured accuracy scores.
- **No independent human-labelled ground-truth dataset** is included, so precision, recall, F1, and statistical accuracy cannot be calculated or claimed.
- `UNCERTAIN` is intentionally returned whenever visual evidence or CAD visibility is insufficient rather than forcing a guess.
- These counts should not be interpreted as proof of generalization accuracy on unseen industrial assemblies.

---

## Limitations

- **Lighting and Image Quality Sensitivity:** Shadows, reflections, blur, or low contrast can weaken gradient and edge signals.
- **CAD Occlusion:** Components hidden behind foreground plates in the CAD render (`NOT_VISIBLE_IN_CAD_VIEW`) cannot be inspected from a single view and remain `UNCERTAIN`.
- **Alignment and Parallax Limits:** Inspection relies on successful CAD-to-real registration; large viewpoint distortions or significant 3D depth relief outside the `±16 px` local search window can reduce score reliability.
- **No Physical Scale Calibration:** Without camera intrinsics or fiducial markers, pixel displacements cannot be converted into millimeter tolerances.
- **Small Sample Size:** Five test images across two physical assemblies are insufficient to establish broad generalization performance.

---

## Future Improvements

- Evaluate detection quality against an independently annotated multi-assembly benchmark dataset using Precision, Recall, F1, and confidence calibration.
- Support multi-angle CAD renders and multiple camera views to inspect components occluded from a single viewpoint.
- Add camera calibration and 3D CAD geometry alignment (`STEP`/depth) for physical millimeter tolerance checks.

---

## Documentation and Repository

- Repository URL: https://github.com/Yanshuptl18/CADVision
- Detailed technical documentation:
  - [System Architecture](docs/ARCHITECTURE.md)
  - [Technical Methodology](docs/TECHNICAL_METHODOLOGY.md)
  - [Dataset Inspection Report](docs/DATASET_INSPECTION_REPORT.md)
  - [Validation Strategy](docs/VALIDATION_STRATEGY.md)

### Representative Output Examples (`examples/`)

- Batch overview sheet: [combined_comparison_sheet.jpg](examples/combined_comparison_sheet.jpg) | [combined_summary.json](examples/combined_summary.json) | [combined_images_summary.csv](examples/combined_images_summary.csv)
- Shifted fasteners (`Case1/BG_00_TestImage2`): [Annotated Real](examples/Case1_BG_00_TestImage2_annotated_real.jpg) | [CAD Overlay](examples/Case1_BG_00_TestImage2_registered_cad_overlay.jpg) | [JSON Report](examples/Case1_BG_00_TestImage2_components_report.json)
- Surface occlusion (`Case1/BG_00_TestImage3`): [Annotated Real](examples/Case1_BG_00_TestImage3_annotated_real.jpg)
- Empty bolt holes (`TestCase2/BG_00`): [Annotated Real](examples/TestCase2_BG_00_annotated_real.jpg) | [Absent Parts View](examples/TestCase2_BG_00_absent_parts.jpg) | [JSON Report](examples/TestCase2_BG_00_components_report.json)

![CADVision Batch Inspection Comparison](examples/combined_comparison_sheet.jpg)
