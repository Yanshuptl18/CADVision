"""Component-level presence, absence, occlusion, and relocation detector (CPU-only)."""

from __future__ import annotations

import gc
import logging
from dataclasses import asdict, dataclass
from typing import Any, Literal

import cv2
import numpy as np

from cadvision.config import CADVisionConfig, get_default_config
from cadvision.data_loader import ComponentSpec
from cadvision.mask_decoder import (
    ComponentInventoryEntry,
    build_component_inventory,
    decode_mask,
    sanitize_stencil_map,
)
from cadvision.preprocessing import handle_alpha_channel
from cadvision.registration import RegistrationResult, register_cad_to_real, warp_image_to_real, warp_mask_to_real

logger = logging.getLogger(__name__)

InspectionStatus = Literal["PRESENT", "ABSENT", "UNCERTAIN"]

STATUS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "PRESENT": (60, 200, 60),     # Green
    "ABSENT": (50, 50, 230),      # Red
    "UNCERTAIN": (0, 215, 255),   # Yellow
    "RELOCATION": (0, 140, 255),  # Orange
}


class InspectionError(Exception):
    """Raised when inspection receives invalid or empty inputs."""


@dataclass(frozen=True)
class EvidenceSignals:
    """Normalized [0, 1] per-component evidence cues plus raw ROI contrast statistics."""

    boundary_edge_score: float
    interior_edge_score: float
    gradient_corr_score: float
    appearance_contrast_score: float
    structural_match_score: float
    occlusion_evidence: float
    relocation_evidence: float
    registration_confidence: float
    raw_std: float
    raw_dynamic_range: float


@dataclass(frozen=True)
class RelocationCandidate:
    """Displaced match candidate detected outside nominal bounded alignment window."""

    component_name: str
    expected_centroid_xy: tuple[float, float]
    observed_centroid_xy: tuple[float, float]
    displacement_dx_px: float
    displacement_dy_px: float
    displacement_px: float
    detection_confidence: float
    observed_bbox_xywh: tuple[int, int, int, int]


@dataclass
class ComponentInspectionResult:
    """Complete decision record for a single CAD-listed component."""

    case_id: str
    input_image: str
    component_name: str
    node_id: int
    stencil_value: int
    cad_visibility: str
    cad_bbox_xywh: tuple[int, int, int, int] | None
    expected_bbox_xywh: tuple[int, int, int, int] | None
    expected_centroid_xy: tuple[float, float] | None
    observed_bbox_xywh: tuple[int, int, int, int] | None
    observed_centroid_xy: tuple[float, float] | None
    status: InspectionStatus
    confidence_score: float
    evidence_scores: EvidenceSignals
    reason_code: str
    reason_detail: str
    registration_status: str
    registration_confidence: float
    potential_relocation: RelocationCandidate | None = None


@dataclass
class ImageInspectionReport:
    """Inspection report for one physical photograph."""

    case_id: str
    input_image: str
    cad_image: str
    registration_status: str
    registration_confidence: float
    counts: dict[str, int]
    components: list[ComponentInspectionResult]
    registration_failure_reason: str | None = None


def _smoothed_mag(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 16 or b.size < 16:
        return 0.0
    sa, sb = float(a.std()), float(b.std())
    if sa < 1e-5 or sb < 1e-5:
        return 0.0
    return float(np.corrcoef(a.astype(np.float64), b.astype(np.float64))[0, 1])


def _bbox_overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return max(0, ix1 - ix0) * max(0, iy1 - iy0)


def _detect_relocation_candidate(
    comp_mask_roi: np.ndarray,
    cad_mag: np.ndarray,
    real_mag: np.ndarray,
    cad_gx: np.ndarray,
    cad_gy: np.ndarray,
    real_gx: np.ndarray,
    real_gy: np.ndarray,
    cad_dog: np.ndarray,
    real_dog: np.ndarray,
    real_gray: np.ndarray,
    sibling_mask: np.ndarray,
    component_name: str,
    expected_bbox: tuple[int, int, int, int],
    expected_centroid: tuple[float, float],
    nom_std: float,
    cfg: CADVisionConfig,
) -> tuple[RelocationCandidate | None, float, float]:
    """Search outside local parallax zone using signed-gradient + DoG + magnitude cues."""
    h, w = real_mag.shape
    x0, y0, bw, bh = expected_bbox
    if bw * bh >= cfg.large_structural_area_px or bw >= 600 or bh >= 600:
        return None, 1.0, 1.0

    pad = cfg.relocation_search_pad_px
    sy0, sy1 = max(0, y0 - pad), min(h, y0 + bh + pad)
    sx0, sx1 = max(0, x0 - pad), min(w, x0 + bw + pad)

    tmpl = cad_mag[y0 : y0 + bh, x0 : x0 + bw]
    srch = real_mag[sy0:sy1, sx0:sx1]
    if tmpl.shape[0] < 16 or tmpl.shape[1] < 16:
        return None, 1.0, 1.0

    tw, th = max(12, bw // 2), max(12, bh // 2)
    sw, sh = max(tw + 2, srch.shape[1] // 2), max(th + 2, srch.shape[0] // 2)
    t_s = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
    s_s = cv2.resize(srch, (sw, sh), interpolation=cv2.INTER_AREA)
    if float(t_s.std()) < 1e-4 or float(s_s.std()) < 1e-4:
        return None, 0.0, 0.0

    m_pad = cv2.dilate(comp_mask_roi.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    m_s = (cv2.resize(m_pad, (tw, th), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
    has_mask = int(m_s.sum()) >= 16

    res_unm = cv2.matchTemplate(s_s, t_s, cv2.TM_CCOEFF_NORMED)
    res_unm = np.nan_to_num(res_unm, nan=0.0, posinf=0.0, neginf=0.0)
    mean_s = cv2.boxFilter(s_s, cv2.CV_32F, (tw, th), normalize=True, borderType=cv2.BORDER_REPLICATE)
    mean_s2 = cv2.boxFilter(s_s * s_s, cv2.CV_32F, (tw, th), normalize=True, borderType=cv2.BORDER_REPLICATE)
    var_s = mean_s2 - mean_s * mean_s
    hy, hx = th // 2, tw // 2
    valid_var = var_s[hy : hy + res_unm.shape[0], hx : hx + res_unm.shape[1]]
    res_unm = np.where(valid_var > 5.0, res_unm, 0.0)

    if has_mask:
        res_m = np.nan_to_num(cv2.matchTemplate(s_s, t_s, cv2.TM_CCOEFF_NORMED, mask=m_s), nan=0.0, posinf=0.0, neginf=0.0)
        tdog = cv2.resize(cad_dog[y0 : y0 + bh, x0 : x0 + bw], (tw, th), interpolation=cv2.INTER_AREA)
        sdog = cv2.resize(real_dog[sy0:sy1, sx0:sx1], (sw, sh), interpolation=cv2.INTER_AREA)
        rdog = np.nan_to_num(cv2.matchTemplate(sdog, tdog, cv2.TM_CCOEFF_NORMED, mask=m_s), nan=0.0, posinf=0.0, neginf=0.0)
        tgx = cv2.resize(cad_gx[y0 : y0 + bh, x0 : x0 + bw], (tw, th), interpolation=cv2.INTER_AREA)
        sgx = cv2.resize(real_gx[sy0:sy1, sx0:sx1], (sw, sh), interpolation=cv2.INTER_AREA)
        rgx = np.nan_to_num(cv2.matchTemplate(sgx, tgx, cv2.TM_CCORR_NORMED, mask=m_s), nan=0.0, posinf=0.0, neginf=0.0)
        tgy = cv2.resize(cad_gy[y0 : y0 + bh, x0 : x0 + bw], (tw, th), interpolation=cv2.INTER_AREA)
        sgy = cv2.resize(real_gy[sy0:sy1, sx0:sx1], (sw, sh), interpolation=cv2.INTER_AREA)
        rgy = np.nan_to_num(cv2.matchTemplate(sgy, tgy, cv2.TM_CCORR_NORMED, mask=m_s), nan=0.0, posinf=0.0, neginf=0.0)
        score_vec = np.nan_to_num(0.50 * rdog + 0.25 * rgx + 0.25 * rgy, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        res_m = res_unm
        score_vec = res_unm

    # Sibling-mask exclusion: only exclude non-overlapping separate siblings
    if int((sibling_mask > 0).sum()) > 0:
        sib_s = cv2.resize(sibling_mask[sy0:sy1, sx0:sx1], (sw, sh), interpolation=cv2.INTER_NEAREST)
        cy_grid = np.clip(np.arange(res_unm.shape[0]) + th // 2, 0, sh - 1)
        cx_grid = np.clip(np.arange(res_unm.shape[1]) + tw // 2, 0, sw - 1)
        sib_center = sib_s[np.ix_(cy_grid, cx_grid)] > 0
    else:
        sib_center = np.zeros(res_unm.shape, dtype=bool)

    ex, ey = (x0 - sx0) // 2, (y0 - sy0) // 2
    yy, xx = np.ogrid[: res_unm.shape[0], : res_unm.shape[1]]
    dist_grid = np.hypot((xx - ex) * 2.0, (yy - ey) * 2.0)

    r0x, r1x = max(0, ex - 8), min(res_unm.shape[1], ex + 9)
    r0y, r1y = max(0, ey - 8), min(res_unm.shape[0], ey + 9)
    nom_cc = float(res_unm[r0y:r1y, r0x:r1x].max()) if (r1y > r0y and r1x > r0x) else float(res_unm.max())
    mag_near = float(np.where(dist_grid <= 20.0, res_m, -1.0).max())
    vec_near = float(np.where(dist_grid <= 22.0, score_vec, -1.0).max())

    far_mask = (dist_grid >= cfg.relocation_min_dist_px) & (~sib_center)
    _, max_cc, _, max_loc_unm = cv2.minMaxLoc(np.where(far_mask, res_unm, -1.0))
    _, mag_far, _, max_loc_mag = cv2.minMaxLoc(np.where(far_mask, res_m, -1.0))
    _, vec_far, _, max_loc_vec = cv2.minMaxLoc(np.where(far_mask, score_vec, -1.0))

    # Select best triggered relocation criterion without false-flagging intact overlapped parts
    chosen_loc: tuple[int, int] | None = None
    conf = 0.0
    if (max_cc >= 0.35 and (max_cc - nom_cc) >= 0.12 and nom_cc < 0.12) or (
        max_cc >= 0.55 and (max_cc - nom_cc) >= 0.35 and nom_cc < 0.25
    ):
        chosen_loc = max_loc_unm
        conf = min(0.95, max(0.35, max_cc * 1.15 + (max_cc - nom_cc) * 0.85))
    elif (
        has_mask
        and nom_std > cfg.flat_missing_std_max
        and vec_near < 0.11
        and vec_far >= cfg.relocation_vec_far_min
        and (vec_far - vec_near) >= cfg.relocation_vec_diff_min
        and vec_far >= cfg.relocation_vec_ratio_min * max(vec_near, 0.01)
    ):
        chosen_loc = max_loc_vec
        conf = min(0.88, max(0.58, 0.45 + 1.8 * (vec_far - vec_near) + 0.6 * vec_far))
    elif (
        has_mask
        and nom_std > cfg.flat_missing_std_max
        and nom_cc < 0.020
        and mag_near < 0.020
        and ((vec_far >= 0.10 and (vec_far - vec_near) >= 0.05) or (mag_far >= 0.11 and (mag_far - mag_near) >= 0.09))
    ):
        chosen_loc = max_loc_vec if (vec_far >= 0.10 and (vec_far - vec_near) >= 0.05) else max_loc_mag
        conf = min(0.85, max(0.55, 0.50 + 1.5 * max(vec_far - vec_near, mag_far - mag_near)))

    if chosen_loc is None:
        return None, float(nom_cc), float(max_cc)

    cx0 = sx0 + int(chosen_loc[0] * 2)
    cy0 = sy0 + int(chosen_loc[1] * 2)
    cx1, cy1 = min(w, cx0 + bw), min(h, cy0 + bh)
    dx, dy = float(cx0 - x0), float(cy0 - y0)
    dist = float(np.hypot(dx, dy))

    cand_gray = real_gray[cy0:cy1, cx0:cx1]
    if dist < cfg.relocation_min_dist_px or cand_gray.size == 0 or float(cand_gray.std()) < 14.0:
        return None, float(nom_cc), float(max_cc)

    return (
        RelocationCandidate(
            component_name=component_name,
            expected_centroid_xy=expected_centroid,
            observed_centroid_xy=(round(float(cx0 + (cx1 - cx0) / 2.0), 2), round(float(cy0 + (cy1 - cy0) / 2.0), 2)),
            displacement_dx_px=round(dx, 1),
            displacement_dy_px=round(dy, 1),
            displacement_px=round(dist, 1),
            detection_confidence=round(float(conf), 4),
            observed_bbox_xywh=(int(cx0), int(cy0), int(cx1 - cx0), int(cy1 - cy0)),
        ),
        float(nom_cc),
        float(max(max_cc, vec_far)),
    )


def _evaluate_visible_component(
    item: ComponentInventoryEntry,
    mask_w: np.ndarray,
    small_bboxes: dict[int, tuple[int, int, int, int]],
    cad_mag: np.ndarray,
    real_mag: np.ndarray,
    cad_gx: np.ndarray,
    cad_gy: np.ndarray,
    real_gx: np.ndarray,
    real_gy: np.ndarray,
    cad_dog: np.ndarray,
    real_dog: np.ndarray,
    real_gray: np.ndarray,
    real_edges: np.ndarray,
    real_edges_dil: np.ndarray,
    reg_result: RegistrationResult,
    cfg: CADVisionConfig,
) -> ComponentInspectionResult:
    """Inspect a visible CAD component in real-image space."""
    h, w = real_gray.shape
    sv = item.stencil_value
    comp_m = (mask_w == sv).astype(np.uint8)
    area = int(comp_m.sum())

    if area < cfg.min_interior_cc_area_px:
        sig = EvidenceSignals(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, reg_result.confidence_score, 0.0, 0.0)
        return ComponentInspectionResult(
            reg_result.case_id, reg_result.real_filename, item.component_name, item.node_id, sv,
            item.visibility_assessment, item.bounding_box_xywh, None, None, None, None,
            "UNCERTAIN", 0.25, sig, "INSUFFICIENT_WARPED_ROI_AREA",
            f"Warped mask area ({area} px) below threshold ({cfg.min_interior_cc_area_px} px).",
            reg_result.status, reg_result.confidence_score,
        )

    ys, xs = np.where(comp_m > 0)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    exp_bbox = (x0, y0, bw, bh)
    exp_centroid = (round(float(xs.mean()), 2), round(float(ys.mean()), 2))

    if reg_result.status == "FAILED" or reg_result.confidence_score < cfg.reg_min_confidence_for_decision:
        sig = EvidenceSignals(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, reg_result.confidence_score, 0.0, 0.0)
        return ComponentInspectionResult(
            reg_result.case_id, reg_result.real_filename, item.component_name, item.node_id, sv,
            item.visibility_assessment, item.bounding_box_xywh, exp_bbox, exp_centroid, None, None,
            "UNCERTAIN", round(reg_result.confidence_score, 4), sig, "REGISTRATION_QUALITY_INSUFFICIENT",
            f"Registration status={reg_result.status} (conf={reg_result.confidence_score:.3f}); cannot verify presence.",
            reg_result.status, reg_result.confidence_score,
        )

    roi_m = comp_m[y0:y1, x0:x1] > 0
    bnd = cv2.morphologyEx(comp_m[y0:y1, x0:x1], cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
    ek = max(5, min(25, int(0.15 * min(bw, bh)) | 1))
    core = cv2.erode(comp_m[y0:y1, x0:x1], np.ones((ek, ek), np.uint8)) > 0
    core_min_px = max(80, int(0.15 * int(roi_m.sum())))
    core_sel = core if int(core.sum()) >= core_min_px else roi_m

    iek = max(5, min(41, int(0.25 * min(bw, bh)) | 1))
    inner_core = cv2.erode(comp_m[y0:y1, x0:x1], np.ones((iek, iek), np.uint8)) > 0
    has_inner_core = int(inner_core.sum()) >= 25

    cad_patch_mag = cad_mag[y0:y1, x0:x1]
    cad_vals = cad_patch_mag[roi_m]

    best_probe = -1.0
    best_metrics = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
    ms = cfg.max_local_roi_search_px
    for dy in range(-ms, ms + 1, 4):
        for dx in range(-ms, ms + 1, 4):
            ny0, ny1, nx0, nx1 = y0 + dy, y1 + dy, x0 + dx, x1 + dx
            if ny0 < 0 or ny1 > h or nx0 < 0 or nx1 > w:
                continue
            bnd_rec = float((bnd & real_edges_dil[ny0:ny1, nx0:nx1]).sum()) / max(1, int(bnd.sum()))
            core_ed = float(real_edges[ny0:ny1, nx0:nx1][core_sel].mean() / 255.0)
            inner_ed = float(real_edges[ny0:ny1, nx0:nx1][inner_core].mean() / 255.0) if has_inner_core else core_ed
            g_corr = _safe_corr(cad_vals, real_mag[ny0:ny1, nx0:nx1][roi_m])
            int_vals = real_gray[ny0:ny1, nx0:nx1][roi_m]
            r_std = float(int_vals.std())
            r_dyn = float(np.percentile(int_vals, 95) - np.percentile(int_vals, 5))
            probe = 0.45 * bnd_rec + 0.30 * min(1.0, core_ed / 0.06) + 0.25 * max(0.0, g_corr)
            if probe > best_probe:
                best_probe = probe
                best_metrics = (bnd_rec, core_ed, inner_ed, g_corr, r_std, r_dyn, dx, dy)

    bnd_rec, core_ed, inner_ed, g_corr, r_std, r_dyn, best_dx, best_dy = best_metrics

    t_mask = cv2.dilate(comp_m[y0:y1, x0:x1], np.ones((5, 5), np.uint8)) > 0
    nom_corr = _safe_corr(cad_patch_mag[t_mask], real_mag[y0:y1, x0:x1][t_mask])

    bnd_score = round(float(min(1.0, bnd_rec / 0.35)), 4)
    int_score = round(float(min(1.0, core_ed / 0.05)), 4)
    grad_score = round(float(min(1.0, max(0.0, (max(g_corr, nom_corr) + 0.05) / 0.35))), 4)
    app_score = round(float(0.5 * min(1.0, r_std / cfg.min_fastener_std_present) + 0.5 * min(1.0, r_dyn / cfg.min_fastener_dyn_range_present)), 4)
    struct_score = round(float(0.55 * bnd_score + 0.45 * grad_score), 4)

    is_large = area >= cfg.large_structural_area_px or (area / float(h * w)) >= 0.15

    reloc_cand: RelocationCandidate | None = None
    nom_cc, max_cc = 1.0, 1.0
    if not is_large:
        other_disjoint = [s for s, sb in small_bboxes.items() if s != sv and _bbox_overlap_area(exp_bbox, sb) == 0]
        sib_mask = np.isin(mask_w, other_disjoint).astype(np.float32) if other_disjoint else np.zeros_like(mask_w, dtype=np.float32)
        reloc_cand, nom_cc, max_cc = _detect_relocation_candidate(
            comp_m[y0:y1, x0:x1], cad_mag, real_mag, cad_gx, cad_gy, real_gx, real_gy,
            cad_dog, real_dog, real_gray, sib_mask, item.component_name, exp_bbox, exp_centroid, r_std, cfg,
        )
    reloc_ev = reloc_cand.detection_confidence if reloc_cand is not None else 0.0

    # Discriminate recessed chamfered holes (smooth inner core) from surface occlusions (textured core)
    inner_hole_like = (core_ed < 0.05) or (has_inner_core and inner_ed < cfg.inner_core_edge_hole_max)
    if not is_large and not inner_hole_like and (bnd_rec >= 0.14 or core_ed >= 0.03) and (r_std < cfg.min_fastener_std_present and r_dyn < cfg.min_fastener_dyn_range_present) and r_std > cfg.flat_missing_std_max:
        occ_ev = round(float(min(1.0, 1.0 - (r_std / cfg.min_fastener_std_present) + 0.35)), 4)
    else:
        occ_ev = 0.0

    if is_large:
        combined = 0.50 * bnd_score + 0.30 * grad_score + 0.20 * reg_result.confidence_score
        if bnd_rec >= 0.25 and combined >= cfg.tau_present:
            status: InspectionStatus = "PRESENT"
            reason_code = "STRUCTURAL_BOUNDARY_AND_GRADIENT_MATCH"
            reason_detail = f"Structural body verified via boundary recall ({bnd_rec:.3f}) and gradient match ({g_corr:.3f})."
            obs_bbox: tuple[int, int, int, int] | None = (x0 + best_dx, y0 + best_dy, bw, bh)
            obs_centroid: tuple[float, float] | None = (round(exp_centroid[0] + best_dx, 2), round(exp_centroid[1] + best_dy, 2))
        elif combined <= cfg.tau_absent:
            status = "ABSENT"
            reason_code = "ABSENT_STRUCTURAL_BOUNDARY"
            reason_detail = f"Low boundary recall ({bnd_rec:.3f}) and weak structural score ({combined:.3f})."
            obs_bbox, obs_centroid = None, None
        else:
            status = "UNCERTAIN"
            reason_code = "UNCERTAIN_STRUCTURAL_EVIDENCE"
            reason_detail = f"Borderline structural score ({combined:.3f}); manual review advised."
            obs_bbox, obs_centroid = None, None
    else:
        combined = 0.30 * bnd_score + 0.25 * int_score + 0.25 * app_score + 0.10 * grad_score + 0.10 * reg_result.confidence_score
        if r_std <= cfg.flat_missing_std_max and r_dyn <= cfg.flat_missing_dyn_range_max:
            status = "ABSENT"
            reason_code = "ABSENT_SMOOTH_UNIFORM_SURFACE"
            reason_detail = f"Expected ROI is uniform smooth surface (std={r_std:.1f}, dyn={r_dyn:.1f}; bnd={bnd_rec:.3f})."
            obs_bbox, obs_centroid = None, None
            combined = max(0.65, 1.0 - max(bnd_score, app_score))
        elif reloc_cand is not None:
            status = "ABSENT"
            reason_code = "ABSENT_AT_NOMINAL_POTENTIAL_RELOCATION"
            reason_detail = (
                f"Degraded nominal match (nom_cc={nom_cc:.3f}); matching feature detected "
                f"{reloc_cand.displacement_px:.1f} px away (dx={reloc_cand.displacement_dx_px:+.0f}, dy={reloc_cand.displacement_dy_px:+.0f})."
            )
            obs_bbox, obs_centroid = reloc_cand.observed_bbox_xywh, reloc_cand.observed_centroid_xy
            combined = round(max(0.55, reloc_cand.detection_confidence), 4)
        elif r_std < cfg.min_fastener_std_present and r_dyn < cfg.min_fastener_dyn_range_present and inner_hole_like:
            status = "ABSENT"
            reason_code = "ABSENT_EMPTY_HOLE_OR_LOW_DETAIL"
            reason_detail = (
                f"Suppressed contrast (std={r_std:.1f}, dyn={r_dyn:.1f}) and smooth inner hole core "
                f"(coreEd={core_ed:.3f}, innerEd={inner_ed:.3f})."
            )
            obs_bbox, obs_centroid = None, None
            combined = max(0.60, 1.0 - (0.5 * app_score + 0.5 * int_score))
        elif occ_ev >= 0.45:
            status = "UNCERTAIN"
            reason_code = "UNCERTAIN_POSSIBLE_OCCLUSION"
            reason_detail = f"Edges present (bnd={bnd_rec:.3f}, coreEd={core_ed:.3f}) but contrast suppressed (std={r_std:.1f}, dyn={r_dyn:.1f})."
            obs_bbox = (x0 + best_dx, y0 + best_dy, bw, bh)
            obs_centroid = (round(exp_centroid[0] + best_dx, 2), round(exp_centroid[1] + best_dy, 2))
            combined = 0.50
        elif r_std >= cfg.min_fastener_std_present and r_dyn >= cfg.min_fastener_dyn_range_present and combined >= cfg.tau_present and (bnd_rec >= 0.08 or core_ed >= 0.02):
            if nom_cc < 0.020 and (max_cc - nom_cc) >= 0.12:
                status = "UNCERTAIN"
                reason_code = "UNCERTAIN_POSITION_SHIFT_SUSPECTED"
                reason_detail = f"High ROI contrast (std={r_std:.1f}) but nominal gradient template collapsed (nom_cc={nom_cc:.3f}, max_cc={max_cc:.3f})."
                obs_bbox = (x0 + best_dx, y0 + best_dy, bw, bh)
                obs_centroid = (round(exp_centroid[0] + best_dx, 2), round(exp_centroid[1] + best_dy, 2))
                combined = 0.48
            else:
                status = "PRESENT"
                reason_code = "FASTENER_STRUCTURE_AND_CONTRAST_VERIFIED"
                reason_detail = f"Verified structure (bnd={bnd_rec:.3f}, coreEd={core_ed:.3f}) and metallic contrast (std={r_std:.1f}, dyn={r_dyn:.1f})."
                obs_bbox = (x0 + best_dx, y0 + best_dy, bw, bh)
                obs_centroid = (round(exp_centroid[0] + best_dx, 2), round(exp_centroid[1] + best_dy, 2))
        elif combined <= cfg.tau_absent:
            status = "ABSENT"
            reason_code = "ABSENT_INSUFFICIENT_EVIDENCE"
            reason_detail = f"Fused evidence score ({combined:.3f}) below absence threshold ({cfg.tau_absent})."
            obs_bbox, obs_centroid = None, None
        else:
            status = "UNCERTAIN"
            reason_code = "UNCERTAIN_BORDERLINE_EVIDENCE"
            reason_detail = f"Fused score ({combined:.3f}) lies within uncertain band ({cfg.tau_absent}..{cfg.tau_present})."
            obs_bbox = (x0 + best_dx, y0 + best_dy, bw, bh)
            obs_centroid = (round(exp_centroid[0] + best_dx, 2), round(exp_centroid[1] + best_dy, 2))

    conf = round(float(max(0.0, min(1.0, combined))), 4)
    signals = EvidenceSignals(
        bnd_score, int_score, grad_score, app_score, struct_score, occ_ev, reloc_ev,
        reg_result.confidence_score, round(r_std, 2), round(r_dyn, 2),
    )
    return ComponentInspectionResult(
        reg_result.case_id, reg_result.real_filename, item.component_name, item.node_id, sv,
        item.visibility_assessment, item.bounding_box_xywh, exp_bbox, exp_centroid, obs_bbox, obs_centroid,
        status, conf, signals, reason_code, reason_detail, reg_result.status, reg_result.confidence_score, reloc_cand,
    )


def inspect_image(
    case_id: str,
    cad_bgr_or_bgra: np.ndarray,
    real_bgr_or_bgra: np.ndarray,
    cad_stencil_mask: np.ndarray,
    components: list[ComponentSpec],
    inventory: list[ComponentInventoryEntry] | None = None,
    reg_result: RegistrationResult | None = None,
    cad_filename: str = "cad.png",
    real_filename: str = "real.png",
    config: CADVisionConfig | None = None,
) -> tuple[ImageInspectionReport, RegistrationResult, np.ndarray | None, np.ndarray | None]:
    """Run full CAD-to-Real component inspection dynamically and return warped visuals."""
    cfg = config or get_default_config()
    if cad_bgr_or_bgra is None or cad_bgr_or_bgra.size == 0 or real_bgr_or_bgra is None or real_bgr_or_bgra.size == 0 or cad_stencil_mask is None or cad_stencil_mask.size == 0:
        raise InspectionError("CAD, real image, and mask must be non-empty.")

    if inventory is None:
        dec = decode_mask(cad_stencil_mask, components, channel_order="AUTO")
        inventory = build_component_inventory(case_id, dec, components, config=cfg)
        stencil_2d = dec.stencil_map
    else:
        if cad_stencil_mask.ndim == 2:
            stencil_2d = cad_stencil_mask
        else:
            dec = decode_mask(cad_stencil_mask, components, channel_order="AUTO")
            stencil_2d = dec.stencil_map

    cad_bgr, _ = handle_alpha_channel(cad_bgr_or_bgra)
    real_bgr, _ = handle_alpha_channel(real_bgr_or_bgra)
    hr, wr = real_bgr.shape[:2]

    if reg_result is None:
        reg_result = register_cad_to_real(
            cad_bgr, real_bgr, stencil_2d, case_id=case_id, cad_filename=cad_filename, real_filename=real_filename, config=cfg
        )

    results: list[ComponentInspectionResult] = []
    if reg_result.matrix_cad_to_real_3x3 is None or reg_result.status == "FAILED":
        for item in inventory:
            sig = EvidenceSignals(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, reg_result.confidence_score, 0.0, 0.0)
            results.append(
                ComponentInspectionResult(
                    case_id, real_filename, item.component_name, item.node_id, item.stencil_value,
                    item.visibility_assessment, item.bounding_box_xywh, None, None, None, None,
                    "UNCERTAIN", 0.0, sig, "REGISTRATION_FAILED",
                    reg_result.failure_reason or "CAD-to-Real registration failed; presence unverified.",
                    reg_result.status, reg_result.confidence_score,
                )
            )
        counts = {"total": len(results), "PRESENT": 0, "ABSENT": 0, "UNCERTAIN": len(results), "relocations_flagged": 0}
        return (
            ImageInspectionReport(
                case_id, real_filename, cad_filename, reg_result.status, reg_result.confidence_score,
                counts, results, reg_result.failure_reason,
            ),
            reg_result,
            None,
            None,
        )

    clean_stencil = sanitize_stencil_map(stencil_2d, inventory, config=cfg)
    cad_warped = warp_image_to_real(cad_bgr, reg_result.matrix_cad_to_real_3x3, (hr, wr))
    mask_warped = warp_mask_to_real(clean_stencil, reg_result.matrix_cad_to_real_3x3, (hr, wr))

    cad_gray = cv2.cvtColor(cad_warped, cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY)
    real_enh = cv2.createCLAHE(2.0, (8, 8)).apply(real_gray)
    cad_blur = cv2.GaussianBlur(cad_gray.astype(np.float32), (5, 5), sigmaX=1.0)
    real_blur = cv2.GaussianBlur(real_enh.astype(np.float32), (5, 5), sigmaX=1.0)
    cad_gx = cv2.Sobel(cad_blur, cv2.CV_32F, 1, 0, ksize=3)
    cad_gy = cv2.Sobel(cad_blur, cv2.CV_32F, 0, 1, ksize=3)
    real_gx = cv2.Sobel(real_blur, cv2.CV_32F, 1, 0, ksize=3)
    real_gy = cv2.Sobel(real_blur, cv2.CV_32F, 0, 1, ksize=3)
    cad_mag = cv2.magnitude(cad_gx, cad_gy)
    real_mag = cv2.magnitude(real_gx, real_gy)
    cad_dog = cad_blur - cv2.GaussianBlur(cad_gray.astype(np.float32), (31, 31), sigmaX=6.0)
    real_dog = real_blur - cv2.GaussianBlur(real_enh.astype(np.float32), (31, 31), sigmaX=6.0)
    med = float(np.median(real_enh))
    real_edges = cv2.Canny(real_enh, int(max(25, min(100, 0.66 * med))), int(min(180, max(50, 1.33 * med))))
    real_edges_dil = cv2.dilate(real_edges, np.ones((7, 7), np.uint8)) > 0

    small_bboxes: dict[int, tuple[int, int, int, int]] = {}
    img_area = float(hr * wr)
    for it in inventory:
        if it.visibility_assessment != "PRESENT_IN_CAD_MASK":
            continue
        ym, xm = np.where(mask_warped == it.stencil_value)
        m_cnt = int(ym.size)
        if 0 < m_cnt < cfg.large_structural_area_px and (m_cnt / max(1.0, img_area)) < 0.15:
            x0_s, x1_s = int(xm.min()), int(xm.max()) + 1
            y0_s, y1_s = int(ym.min()), int(ym.max()) + 1
            small_bboxes[it.stencil_value] = (x0_s, y0_s, x1_s - x0_s, y1_s - y0_s)

    for item in inventory:
        if item.visibility_assessment != "PRESENT_IN_CAD_MASK":
            sig = EvidenceSignals(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, reg_result.confidence_score, 0.0, 0.0)
            results.append(
                ComponentInspectionResult(
                    case_id, real_filename, item.component_name, item.node_id, item.stencil_value,
                    item.visibility_assessment, item.bounding_box_xywh, None, None, None, None,
                    "UNCERTAIN", 0.0, sig, "NOT_VISIBLE_IN_CAD_VIEW",
                    f"CAD mask visibility={item.visibility_assessment}; occluded/edge-only in CAD view (not assumed physically absent).",
                    reg_result.status, reg_result.confidence_score,
                )
            )
            continue
        results.append(
            _evaluate_visible_component(
                item, mask_warped, small_bboxes, cad_mag, real_mag, cad_gx, cad_gy,
                real_gx, real_gy, cad_dog, real_dog, real_gray, real_edges, real_edges_dil, reg_result, cfg,
            )
        )

    counts = {
        "total": len(results),
        "PRESENT": sum(1 for r in results if r.status == "PRESENT"),
        "ABSENT": sum(1 for r in results if r.status == "ABSENT"),
        "UNCERTAIN": sum(1 for r in results if r.status == "UNCERTAIN"),
        "relocations_flagged": sum(1 for r in results if r.potential_relocation is not None),
    }

    del cad_gray, real_gray, real_enh, cad_blur, real_blur, cad_gx, cad_gy, real_gx, real_gy, cad_mag, real_mag, cad_dog, real_dog, real_edges, real_edges_dil
    gc.collect()
    return (
        ImageInspectionReport(
            case_id, real_filename, cad_filename, reg_result.status, reg_result.confidence_score, counts, results
        ),
        reg_result,
        cad_warped,
        mask_warped,
    )
