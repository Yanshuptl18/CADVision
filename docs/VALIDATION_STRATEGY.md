# Automated Validation Strategy

## 1. Two-Tier Validation Philosophy

We strictly separate **software & algorithmic correctness (`pytest` checks)** from **detection accuracy evaluation (independent human ground truth)**: passing `pytest` verifies code invariants and synthetic failure handling, **not** real-world precision, recall, or F1 on unlabelled data.

---

## 2. Tier 1 — Automated Pytest & Synthetic Stress Suite

1. **Ingestion & Schema Resilience (`tests/test_data_loader.py`):**
   - Arbitrary filenames (no `BG_00`/`FG_00`/`Mask_00_00` hardcoding; resolve via structure + fallback rules).
   - Corrupt/non-image files, malformed JSON, duplicate stencil IDs, mismatched JSON-to-BMP keys (like `TestCase2`), and CAD/mask dimension mismatches.
2. **Mask Encoding & Anti-Aliasing Invariants (`tests/test_mask_decoder.py`):**
   - Validate Blue/Green zero-channel checks, Red-channel extraction, BGR vs RGB convention, unknown/missing stencil reporting, and `3x3` erosion rejection of 1-px speckles while preserving valid interior regions cleanly.
3. **Alpha Compositing & Registration Correctness (`tests/test_registration_and_preprocessing.py`):**
   - 1ch/3ch/4ch preservation, non-opaque `alpha < 255` neutral compositing (`BG_00_TestImage2.png` pattern), non-mutation of input arrays, multi-resolution shifted/rotated registration recovery, strict `cv2.INTER_NEAREST` discrete mask warping, and blank-image `FAILED` gating.
4. **Inspection Decision & Gate Behavior (`tests/test_inspection.py`):**
   - `PRESENT`, `ABSENT` (smooth painted surface, recessed empty chamfered hole, and coaxial cluster relocation), `UNCERTAIN` (central occlusion & `NOT_VISIBLE_IN_CAD_VIEW`), `RelocationCandidate` displacement checks (`>= 24 px`), `FAILED` registration forcing `100%` `UNCERTAIN`, and input validation errors.
5. **Visualization, Dynamic Reporting & Repeatability (`tests/test_batch_e2e.py`):**
   - End-to-end batch execution verifying all 11 per-image deliverables, Green/Red/Yellow overlay colors, combined CSV outputs, and dynamic HTML summary generation from computed records.

---

## 3. Tier 2 — Unbiased Ground-Truth & Generalization Protocol

- **Human Annotation Template:** Future evaluation should label each component record with `assembly_id`, `image_id`, `component_name`, `stencil_value`, `cad_visibility`, and ground-truth labels (`PRESENT`, `ABSENT`, `RELOCATED`, `OCCLUDED`, `NOT_VISIBLE_IN_CAD_VIEW`, `UNDECIDABLE`).
- **Anti-Leakage Split Discipline:** Group splits strictly by `assembly_id` (`Case1` variants are localized edits of one photograph and belong in one group). Compute precision, recall, F1, false-positive rate, and confidence calibration only once independent human ground truth and unseen assemblies are available.
