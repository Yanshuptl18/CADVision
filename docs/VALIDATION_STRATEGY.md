# Automated Validation Strategy

## 1. Two-Tier Validation Philosophy

We strictly separate **software & algorithmic correctness (`pytest` checks)** from **detection accuracy evaluation (independent human ground truth)**: passing `pytest` proves invariant behavior and synthetic failure handling, **never** real-world Precision/Recall/F1 on unlabelled data.

---

## 2. Tier 1 — Automated Pytest & Synthetic Stress Suite

1. **Ingestion & Schema Resilience (`test_data_loader.py`):**
   - Arbitrary filenames (no `BG_00`/`FG_00`/`Mask_00_00` hardcoding; resolve via structure + fallback rules).
   - Corrupt/non-image files, malformed JSON, duplicate stencil IDs, mismatched JSON-to-BMP keys (like `TestCase2`), and CAD/mask dimension mismatches.
2. **Mask Encoding & Anti-Aliasing Invariants (`test_mask_decoder.py`):**
   - Validate Blue/Green zero-channel checks, Red-channel extraction, BGR vs RGB convention, unknown/missing stencil reporting, and `3x3` erosion rejection of 1-px speckles without breaking tiny valid synthetic features cleanly above threshold.
3. **Alpha & Preprocessing Stability (`test_preprocessing.py`):**
   - 1ch/3ch/4ch preservation, non-opaque `alpha < 255` neutral compositing (`BG_00_TestImage2.png` pattern), non-mutation of input arrays, and deterministic outputs.
4. **Registration Correctness & Failure Safety (`test_registration.py`):**
   - Synthetic shifted/rotated/scaled CAD-Real pairs recover known transforms within tolerance (`abs <= 2.5 px`); blank images, noise images, and degenerate determinants trigger `FAILED` / `LOW_CONFIDENCE` instead of silent bad warps; discrete masks strictly use `cv2.INTER_NEAREST`.
5. **Inspection Decision & Gate Behavior (`test_inspection.py`):**
   - `PRESENT`, `MISSING` (smooth painted & empty hole), `UNCERTAIN` (occluded & `NOT_VISIBLE_IN_CAD_VIEW`), relocation candidates (`displacement >= 24 px`), `FAILED` registration forcing 100% `UNCERTAIN`, and confidence `[0, 1]` bounds.
6. **Visualization, Dynamic Reporting & Repeatability (`test_visualization.py`, `test_reporting.py`, `test_batch_e2e.py`):**
   - Verify no hardcoded summary prose or stale cached registration reuse, verified relative asset links in HTML/JSON, graceful missing-visual fallbacks, idempotent repeat batch execution, and read-only immutability (SHA-256 unchanged on `AI_sample_CAD/`).

---

## 3. Tier 2 — Unbiased Ground-Truth & Generalization Protocol

- **Human Annotation Template:** Export component-level annotation sheets with `assembly_id`, `image_id`, `component_name`, `stencil_value`, `cad_visibility`, and 6-class human ground truth (`PRESENT`, `MISSING`, `RELOCATED`, `OCCLUDED`, `NOT_VISIBLE_IN_CAD_VIEW`, `UNDECIDABLE`).
- **Anti-Leakage Split Discipline:** Group splits strictly by `assembly_id` (Case 1's 4 images are edits of one photo and must stay together). Benchmark macro Precision, macro Recall, Macro F1, Missing Recall, Relocation Recall, False-Positive Rate, and confidence calibration (ECE) only once human ground truth and unseen test assemblies exist.
