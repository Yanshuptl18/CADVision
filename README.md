# CADVision — Automated CAD-to-Real Assembly Image Inspection System

An automated, CPU-only computer vision inspection system that aligns 3D CAD reference renders and 32-bit component stencil masks against physical assembly photographs to classify every CAD-listed part as `PRESENT`, `ABSENT`, or `UNCERTAIN` with interpretable geometric evidence.

---

## 1. Problem Statement

Given a CAD reference render (`FG_00.png`), a multi-label component segmentation mask (`Mask_00_00.bmp`), a component-to-stencil JSON mapping (`0000.json`), and one or more physical assembly photographs (`BG_00*.png`), the system must:

1. **Automated CAD-to-Real Part Presence Inspection (Implemented):**
   - Discover input cases without hardcoded filename assumptions and decode per-component stencil masks while filtering 1-px anti-aliasing artifacts.
   - Align CAD reference coordinates to physical assembly photographs across differing resolutions, lighting conditions, false-color CAD palettes, rotation, translation, scale, and perspective.
   - Determine whether every CAD-listed part is `PRESENT`, `ABSENT` (missing or shifted away from its nominal position), or `UNCERTAIN` (occluded in CAD view, surface-occluded in real view, or unverified due to registration failure).
   - Export annotated inspection visuals and dynamic per-image + consolidated JSON, CSV, and HTML reports.

2. **Geometric Tolerance & 3D Metrology Boundary (Not Implemented):**
   - Supplied inputs are single uncalibrated 2D images without camera intrinsics, scale fiducials, or 3D CAD geometry (`STEP`/`IGES`). Pixel displacements and `[0, 1]` evidence scores are heuristic geometric metrics, not millimeter tolerances or statistical probabilities.

---

## 2. Key Features

- **Filename-Agnostic Structural Discovery (`cadvision.data_loader`):** Infers `Mask`, `CAD`, and `Real` roles from channel distributions and scene statistics across arbitrary directory structures and resolves JSON-to-BMP key mismatches (`TestCase2/0000.json` references `"0000_00.bmp"`, resolved structurally to `Mask_00_00.bmp`).
- **Audited Mask Decoding & Visibility Filtering (`cadvision.mask_decoder`):** Verifies sparse stencil encoding (`BGR_RED_CHANNEL`, `B=0, G=0`), strips 1-px perimeter speckles cleanly, and flags CAD-occluded/edge-only items (`eroded_3x3 == 0 px`) as `NOT_VISIBLE_IN_CAD_VIEW` (`UNCERTAIN`, never mistaken for physical absence).
- **Alpha-Safe Preprocessing (`cadvision.preprocessing`):** Composites semi-transparent BGRA pixels (`BG_00_TestImage2.png`: 304 non-opaque alpha pixels) onto neutral gray `(128, 128, 128)` without mutating caller arrays and computes LAB-L\* CLAHE, Sobel gradients, Difference-of-Gaussians (DoG), and adaptive Canny edges.
- **Multi-Resolution Cross-Domain Registration (`cadvision.registration`):** Uses ORB/SIFT RANSAC + phase-correlation seeding followed by masked gradient-ECC (`translation` → `euclidean` → `affine` / `homography`) with determinant/scale/correlation safety gates and `cv2.INTER_NEAREST` discrete mask warping.
- **Relocation-Aware & Hole-Aware Component Inspection (`cadvision.inspection`):** Fuses bounded `±16 px` parallax boundary recall, outer `15%` & inner `25%` eroded core texture, metallic contrast statistics (`std`, `p95 - p05`), and disjoint-sibling (`bbox overlap == 0`) relocation search combining Sobel magnitude with component-masked `DoG + signed Sobel (gx, gy)` vector correlation.
- **Annotated Visuals & Dynamic Reporting (`cadvision.visualization`, `cadvision.reporting`, `cadvision.pipeline`):** Produces 11 deliverables per photograph (`9` PNG renders + JSON + CSV) with consistent color encoding (`Green=PRESENT`, `Red=ABSENT`, `Yellow=UNCERTAIN`, `Orange=RELOCATION`) plus consolidated CSV, JSON, PNG comparison grids, and filterable HTML reports.

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Input Case Discovery<br/>Structural Role & JSON Validation"] --> B["Mask Decoder & Sanitizer<br/>Red-Channel Decode + 3x3 Erosion Filter"]
    B --> C["Preprocessing<br/>Alpha Composite + LAB CLAHE + Gradients"]
    C --> D["CAD-to-Real Registration<br/>RANSAC Seed + Masked Gradient-ECC"]
    D --> E{"CAD-Visible &<br/>Reg Conf >= 0.35?"}
    E -- "No" --> F["UNCERTAIN<br/>(NOT_VISIBLE_IN_CAD_VIEW / REG_FAILED)"]
    E -- "Yes" --> G["Local Parallax & Multi-Cue Analysis<br/>Boundary + Inner Core + Contrast + Relocation"]
    G --> H["Three-State Verdict<br/>PRESENT / ABSENT / UNCERTAIN"]
    F --> I["Annotated Visuals & JSON/CSV/HTML Reports"]
    H --> I
```

| Module | Responsibility |
| :--- | :--- |
| `src/cadvision/config.py` | Project root discovery, non-destructive output paths, registration & inspection thresholds |
| `src/cadvision/environment.py` | Runtime verification for Python version, OS, and required CPU libraries |
| `src/cadvision/data_loader.py` | Recursive case discovery, structural role classification, JSON schema & mismatch recovery |
| `src/cadvision/mask_decoder.py` | Channel-audited BMP decoding, `3x3` erosion visibility audit, mask crop export |
| `src/cadvision/preprocessing.py` | Non-mutating BGRA compositing, CLAHE normalization, Sobel, DoG & adaptive Canny maps |
| `src/cadvision/registration.py` | Multi-resolution gradient-ECC registration, geometric sanity gates & diagnostic plots |
| `src/cadvision/inspection.py` | Multi-cue presence classifier, coaxial-safe relocation matcher & inner-core hole discriminator |
| `src/cadvision/visualization.py` | High-res annotated PNGs, status-filtered overlays & combined comparison sheet |
| `src/cadvision/reporting.py` | Dynamic per-image and batch JSON, CSV, and filterable HTML summary reporting |
| `src/cadvision/pipeline.py` | Streaming single-command batch execution (`python -m cadvision.pipeline`) |

---

## 4. Technologies Used

- **Runtime:** Python `3.14.0` (CPU-only; tested on Windows 11, no CUDA/GPU required)
- **Computer Vision & Image Processing:** `opencv-python` (`5.1.0`), `scikit-image` (`0.26.0`), `Pillow` (`13.0.0`)
- **Scientific & Tabular Computing:** `numpy` (`2.5.5`), `scipy` (`1.18.1`), `scikit-learn` (`1.9.1`), `pandas` (`3.1.2`), `matplotlib` (`3.11.2`)
- **Testing & Packaging:** `pytest` (`9.2.0`), `setuptools` (`pyproject.toml`, `requirements.txt`)

---

## 5. Project Directory Structure

```text
CADVision/
├── AI_sample_CAD/                            # Read-only input cases (excluded from Git)
├── docs/
│   ├── ARCHITECTURE.md                       # System architecture & module boundaries
│   ├── DATASET_INSPECTION_REPORT.md          # Dataset integrity hashes & mask channel audit
│   ├── PROJECT_STRUCTURE.md                  # Repository file inventory
│   ├── TECHNICAL_METHODOLOGY.md              # CPU vision algorithms & classification cues
│   └── VALIDATION_STRATEGY.md                # Tier-1 pytest & Tier-2 ground-truth benchmark plan
├── examples/                                 # Lightweight showcase outputs & JSON/CSV samples
├── src/cadvision/                            # Production Python package (11 modules)
├── tests/                                    # Automated unit & end-to-end test suite
├── outputs/                                  # Full-resolution local runtime outputs (excluded from Git)
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 6. Windows Installation Instructions

Clone the repository and create a clean CPU virtual environment in PowerShell:

```powershell
git clone https://github.com/Yanshuptl18/CADVision.git
cd CADVision

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pytest
pip install -e .
```

Place supplied test cases under `.\AI_sample_CAD\` (read-only) before running the batch pipeline.

---

## 7. Execution & Automated Testing Commands

Set the source path (if not installed editable) and activate `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = ".\src"
```

### Verify Environment
```powershell
python -m cadvision.environment
```

### Run Automated Test Suite (`pytest`)
```powershell
python -m pytest tests/ -v
```
- **Latest Verified Result:** `12 passed in 18.59s` across [`tests/test_data_loader.py`](tests/test_data_loader.py), [`tests/test_mask_decoder.py`](tests/test_mask_decoder.py), [`tests/test_registration_and_preprocessing.py`](tests/test_registration_and_preprocessing.py), [`tests/test_inspection.py`](tests/test_inspection.py), and [`tests/test_batch_e2e.py`](tests/test_batch_e2e.py).

### Run End-to-End Batch Inspection
```powershell
python -m cadvision.pipeline
```
- Streams all discovered cases sequentially into `outputs/`, generating `55` per-image deliverables (`11` per image across `5` test images), `22` sanitized binary component masks, and `5` consolidated summary artifacts (`outputs/summary/CAD_Real_Inspection_Report.html`, `combined_comparison_sheet.png`, CSVs, and JSON) in `172.52s` with `AI_sample_CAD/` untouched.

---

## 8. Detection Methodology

1. **Conservative CAD Visibility Gate:** Any component whose raw stencil mask disappears under a single `3x3` morphological erosion (`eroded_3x3_pixel_count == 0`) or lacks a `>= 50 px` core is isolated as `NOT_VISIBLE_IN_CAD_VIEW` (`UNCERTAIN`), preventing occluded parts from being falsely reported missing.
2. **Registration Safety Gate:** Masked Sobel-gradient ECC estimates global alignment across differing CAD/real resolutions and false CAD colors. Transforms failing determinant, scale `[0.70, 1.35]`, or post-alignment correlation (`conf < 0.35`) force all components to `UNCERTAIN` (`REGISTRATION_FAILED`).
3. **Multi-Cue Presence Scoring (`±16 px` Local Parallax Search):** Evaluates CAD boundary edge recall, interior edge density, gradient alignment, and raw grayscale contrast (`std`, `p95 - p05`) so small 3D height offsets do not mask large defects.
4. **Disjoint-Sibling Relocation Detection:** Searches `±90 px` at `0.5x` scale using variance-masked Sobel magnitude correlation combined with component-masked `DoG + signed Sobel (gx, gy)` vector correlation. Spatially overlapping coaxial parts (such as concentric washer+nut pairs) are excluded from mutual suppression (`bbox overlap == 0` siblings only), allowing shifted fastener clusters to be detected without misclassifying intact overlapping parts.
5. **Recessed Empty-Hole vs. Occlusion Discrimination:** Components with suppressed contrast (`std < 16.5`, `dyn < 45.0`) evaluate both a `15%`-eroded core (`core_ed < 0.05`) and a tighter `25%`-eroded inner core (`inner_ed < 0.045`). Recessed bolt holes with chamfered rims have smooth inner centers and classify `ABSENT`, whereas central surface occlusions retain high inner-core edge density and route to `UNCERTAIN`.

---

## 9. Sample Results Across the Five Supplied Test Images

*No independent human ground-truth label set exists in the supplied data; metrics below summarize dynamic pipeline outputs rather than precision, recall, or F1 scores.*

| Case / Image | Visible / Occluded | Registration Method (Conf) | PRESENT | ABSENT | UNCERTAIN | Key Dynamic Findings |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `Case1/BG_00.png` | `14 / 18` | `gradient_ecc_homography` (`0.704`) | `14` | `0` | `18` | All 14 CAD-visible components verified `PRESENT` |
| `Case1/BG_00_TestImage.png` | `14 / 18` | `gradient_ecc_homography` (`0.688`) | `12` | `2` | `18` | `SV=10`, `SV=24`: `ABSENT_SMOOTH_UNIFORM_SURFACE` |
| `Case1/BG_00_TestImage2.png` | `14 / 18` | `gradient_ecc_homography` (`0.701`) | `12` | `2` | `18` | `SV=10` (`-42,+24 px`), `SV=24` (`-36,+52 px`): `ABSENT_AT_NOMINAL_POTENTIAL_RELOCATION` |
| `Case1/BG_00_TestImage3.png` | `14 / 18` | `gradient_ecc_homography` (`0.706`) | `13` | `0` | `19` | `SV=25`: `UNCERTAIN_POSSIBLE_OCCLUSION` (`1` visible + `18` CAD-occluded) |
| `TestCase2/BG_00.png` | `8 / 24` | `gradient_ecc_affine` (`0.609`) | `6` | `2` | `24` | `SV=30`, `SV=31`: `ABSENT_EMPTY_HOLE_OR_LOW_DETAIL` |
| **Total (`5` images, `160` records)** | **`64 / 96`** | **`5 / 5 SUCCESS`** | **`57`** | **`6`** | **`97`** | **Consistent three-state separation across all 5 inputs** |

---

## 10. Known Limitations

- **CAD-Occluded Geometry (`96 / 160` records):** All `96` `NOT_VISIBLE_IN_CAD_VIEW` components (`18 × 4` in `Case1` + `24` in `TestCase2`) were empirically confirmed to have `eroded_3x3_pixel_count == 0` (at most thin 1–2 px slivers behind occluding plates). Evaluating rear/internal hardware requires multi-view CAD renders and multi-angle photos.
- **Uncalibrated 2D Views:** Supplied photos lack camera calibration, depth sensors, or physical scale fiducials; confidence values (`[0, 1]`) are normalized heuristic evidence scores rather than calibrated statistical probabilities, and millimeter tolerances cannot be measured.
- **Unseen-Assembly Generalization Benchmark Pending:** `Case1` contains four localized variants of one base photograph alongside `TestCase2`, with no independent ground-truth CSV. Formal accuracy/precision/recall/F1 benchmarking requires an independently labelled multi-assembly test suite (see [`docs/VALIDATION_STRATEGY.md`](docs/VALIDATION_STRATEGY.md)).

---

## 11. Output Examples

Compact visual and JSON/CSV deliverables exported from the batch run are included under [`examples/`](examples/):

- **Combined Batch Comparison Sheet:** [`examples/combined_comparison_sheet.jpg`](examples/combined_comparison_sheet.jpg)
- **Shifted Coaxial Relocation (`Case1/BG_00_TestImage2`):** [`examples/Case1_BG_00_TestImage2_annotated_real.jpg`](examples/Case1_BG_00_TestImage2_annotated_real.jpg) | [`Registration Overlay`](examples/Case1_BG_00_TestImage2_registered_cad_overlay.jpg) | [`JSON Report`](examples/Case1_BG_00_TestImage2_components_report.json)
- **Central Occlusion Guard (`Case1/BG_00_TestImage3`):** [`examples/Case1_BG_00_TestImage3_annotated_real.jpg`](examples/Case1_BG_00_TestImage3_annotated_real.jpg)
- **Empty Bolt Holes (`TestCase2/BG_00`):** [`examples/TestCase2_BG_00_annotated_real.jpg`](examples/TestCase2_BG_00_annotated_real.jpg) | [`Absent Parts View`](examples/TestCase2_BG_00_absent_parts.jpg) | [`JSON Report`](examples/TestCase2_BG_00_components_report.json)
- **Consolidated Batch Summaries:** [`examples/combined_summary.json`](examples/combined_summary.json) | [`examples/combined_images_summary.csv`](examples/combined_images_summary.csv)

![CADVision Batch Inspection Comparison](examples/combined_comparison_sheet.jpg)
