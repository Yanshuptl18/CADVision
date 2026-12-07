# Technical Methodology — CPU Computer Vision Pipeline

## 1. Algorithmic Selection Rationale (CPU-Only)

| Pipeline Problem | Candidate Approaches | Selected CPU Strategy & Justification |
| :--- | :--- | :--- |
| **Multi-channel Mask Decoding** | Hardcoded RGB slice vs Channel auto-audit | **Audited Red-channel decoder** confirming non-stencil channels (`B, G`) are zero before slicing; falls back/alerts cleanly on malformed encodings. |
| **1-px Boundary & Rim Artifacts** | Raw pixel presence vs Morphological core gating | **3x3 erosion + 8-CC area gate (`>= 50 px`) + masked dilation (`dilate & raw`)**, separating true visible surfaces from occluded back-face rim slivers and speckle-inflated boxes. |
| **CAD-to-Real Alignment** | ORB/SIFT keypoints vs Masked Gradient-ECC | **Cross-domain Masked Gradient-ECC (`translation` -> `euclidean` -> `affine` -> optional `homography`)** seeded by RANSAC ORB/SIFT when inliers are valid (`>= 8`, ratio `>= 0.15`), else `identity`/coarse phase-correlation seed. Gradient magnitudes are invariant to false-color CAD palettes (`TestCase2` pink plate/yellow bolts) and specular lighting shifts where ORB/SIFT produce few matches. |
| **3D Non-Planar Parallax** | Global 8-DoF homography vs Bounded Local Shift | **Affine global + `±16 px` local ROI shift search (`step=4 px`)**, absorbing mild depth offsets between inner/side nuts and front face without projective distortion or hiding large relocations. |
| **Component Presence Scoring** | Color histogram matching vs Multi-Cue Structure + Contrast | **Fused boundary edge recall + core Canny density + raw luminance variance (`std`, `p95-p05`) + gradient alignment**, completely color-agnostic between gray real steel and false-colored CAD renders. |

---

## 2. Registration & Detection Confidence Formulations

### Registration Quality & Confidence
Computed from working-scale aligned smoothed Sobel magnitudes (`g_fg`, `g_bg`) masked to the warped foreground (`m_warped > 0`) and CAD silhouette boundary edge recall (`edge_recall`):
- `registration_confidence = clip(0.45 * post_grad_corr + 0.35 * ecc_cc + 0.20 * edge_recall, 0.0, 1.0)`
- **Safety Gate:** If geometric sanity checks fail (`det <= 0`, scale `< 0.70` or `> 1.35`, rotation `> 25 deg`), or `post_grad_corr < 0.25` / `ecc_cc < 0.30`, registration status becomes `FAILED` and **all** downstream components route to `UNCERTAIN` (`REGISTRATION_FAILED`).

### Component Presence, Absence, Occlusion & Relocation Logic
For each visible component (`PRESENT_IN_CAD_MASK`), extract normalized `[0, 1]` evidence signals over the best `±16 px` local shift:
1. **Smooth Painted Absence (`ABSENT_SMOOTH_UNIFORM_SURFACE`):** `raw_std <= 6.0` and `raw_dynamic_range <= 15.0` -> `ABSENT`.
2. **Disjoint-Sibling Relocation Detection (`ABSENT_AT_NOMINAL_POTENTIAL_RELOCATION` / `UNCERTAIN_POSITION_SHIFT_SUSPECTED`):** Search `±90 px` at `0.5x` scale using variance-masked `TM_CCOEFF_NORMED` (Sobel magnitude) paired with component-masked DoG + signed Sobel `(gx, gy)` vector correlation (`score_vec`), excluding spatially disjoint sibling components (`_bbox_overlap_area == 0`) so empty bolt holes do not jump onto adjacent intact bolts while coaxial nut+washer clusters shifting together remain detectable without muting each other.
3. **Recessed Empty Hole vs. Central Occlusion (`ABSENT_EMPTY_HOLE_OR_LOW_DETAIL` vs. `UNCERTAIN_POSSIBLE_OCCLUSION`):** Suppressed contrast (`std < 16.5`, `dyn < 45.0`) checks both `15%`-eroded `core_ed` (`< 0.05`) and a tighter `25%`-eroded inner hole core (`inner_ed < 0.045`, avoiding hole-rim chamfer edge spillover): smooth inner cores classify `ABSENT`, whereas high inner-core edge density (`>= 0.045` & `occ_ev >= 0.45`) routes conservatively to `UNCERTAIN`.
4. **Verified Hardware (`PRESENT`):** Sufficient contrast (`std >= 16.5`, `dyn >= 45.0`), structural support (`bnd >= 0.08` or `core_ed >= 0.02`), zero nominal gradient collapse or shift trigger, and fused score `>= 0.60` (large plates verified via boundary recall `>= 0.25` + gradient score).

**Interpretability Note:** Outputs are transparent heuristic confidence scores (`[0, 1]`), explicitly distinguished from calibrated statistical probabilities until benchmarked against an independently annotated multi-assembly test set.
