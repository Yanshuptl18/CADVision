# System Architecture — Automated CAD-to-Real Image Part Inspection

## 1. Design Principles

1. **Zero Hardcoded Filename Assumptions:** Case discovery and role assignment inspect directory contents, JSON schemas, channel statistics, and foreground/background separation (`FG` black render backdrop vs textured `BG` scene) instead of hardcoding `Mask_00_00.bmp`, `FG_00.png`, or `BG_00.png`.
2. **CPU-Only Memory-Safe Execution:** Streams 12 MP (`4032x3024`) images one test image at a time, using working-scale downsampling (`max_dim <= 800–1200 px`) for global registration and explicit memory release for full-resolution ROI evidence extraction.
3. **Conservative Occlusion & Alignment Safety:** Components absent or 1-px edge-only in the CAD mask (`NOT_VISIBLE_IN_CAD_VIEW`) or failing registration quality gates (`REGISTRATION_FAILED`) route strictly to **`UNCERTAIN`**, never fabricated as `PRESENT` or `ABSENT`.
4. **Clear Problem Boundary:** Fully implements automated 2D part presence inspection while documenting calibrated 2D/3D geometric metrology (Problem 2) as a strictly separate future module requiring camera calibration and 3D CAD assets.

---

## 2. End-to-End Batch Architecture

```mermaid
flowchart LR
    A["Case Discovery Engine<br/>Arbitrary Directories & File Naming"] --> B["Role & Schema Resolver<br/>JSON Key-Mismatch Recovery + Red-Channel BMP Decode"]
    B --> C["CAD Visibility Filter<br/>3x3 Erosion + CC Area Gate (Strip 1-px Speckles)"]
    C --> D["Preprocessing Pipeline<br/>Alpha Composite + Gray/LAB CLAHE + Sobel/Canny"]
    D --> E["CAD-to-Real Registration<br/>Cross-Domain Gradient-ECC + Sanity Gate"]
    E --> F{"Visible in CAD<br/>& Reg Conf >= tau?"}
    F -- "No" --> G["UNCERTAIN<br/>(Explicit Gate Reason)"]
    F -- "Yes" --> H["Bounded Parallax Search & Multi-Cue Detector<br/>Boundary + Core Edges + Contrast + Relocation Match"]
    H --> I["Three-State Decision<br/>PRESENT / ABSENT / UNCERTAIN + Conf [0,1]"]
    G --> J["Overlay Renderer & Batch Reporting<br/>PNG Visuals, JSON, CSV & HTML Report"]
    I --> J
```

---

## 3. Core Subsystem Responsibilities

1. **Automated Case Discovery & Ingestion (`data_loader.py`):**
   - Recursively identifies candidate case folders containing a JSON mapping, multi-label mask image, CAD render, and >=1 physical test image using content heuristics (`ch_max` integer distribution for masks, black border/background ratio for CAD renders, RGBA texture vs mask for real photographs) paired with filename fallbacks.
   - Emits explicit non-fatal warnings for JSON key mismatches (e.g., `TestCase2` `"0000_00.bmp"`), dimension discrepancies, and non-opaque alpha pixels.
2. **Mask Decoder & Sanitizer (`mask_decoder.py`):**
   - Validates `uint8` arrays, dynamically identifies which color channel holds sparse integer stencil IDs (verifying Red vs Gray vs unexpected dual-channel pollution), builds component inventory (`PRESENT_IN_CAD_MASK`, `FRAGMENTED_OR_EDGE_ONLY`, `UNCERTAIN_SMALL_REGION`, `ABSENT_IN_CAD_MASK`), and produces speckle-sanitized masks before warping.
3. **Preprocessing Engine (`preprocessing.py`):**
   - Composites transparent BGRA regions onto neutral gray `(128, 128, 128)` without mutating source buffers; extracts denoised gray, LAB CLAHE luminance, Sobel gradient magnitude, and adaptive median-bounded Canny edge maps.
4. **CAD-to-Real Registration (`registration.py`):**
   - Evaluates feature matching (`ORB` + `SIFT` + Lowe ratio + RANSAC) and masked multi-model gradient-ECC (`translation`, `euclidean`, `affine`, `homography`) inside the dilated CAD foreground mask; computes a calibrated-bounds heuristic `registration_confidence` and enforces determinant/scale/aspect sanity checks (`cv2.INTER_NEAREST` strictly for discrete masks).
5. **Component Inspection Engine (`inspection.py`):**
   - Evaluates every component using `±16 px` bounded local alignment (tolerating depth parallax without absorbing large component shifts), boundary recall, `15%` core & `25%` inner-core Canny density (separating chamfered empty holes from central surface occlusions), metallic contrast (`raw_std`, `5th–95th` dynamic range), and disjoint-sibling relocation search (`DoG + signed Sobel vector + Sobel magnitude`).
6. **Visualization, Reporting & Batch Execution (`visualization.py`, `reporting.py`, `pipeline.py`):**
   - Generates full-resolution annotated assembly images, CAD references, registration overlays, diagnostics, batch CSV/JSON/HTML reports across all real images, and a combined comparison sheet.
