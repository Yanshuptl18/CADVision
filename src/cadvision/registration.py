"""CPU-only multi-resolution CAD-to-Real image registration (translation/rotation/scale/perspective)."""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np

from cadvision.config import CADVisionConfig, get_default_config
from cadvision.preprocessing import PreprocessParams, preprocess_image

logger = logging.getLogger(__name__)

RegistrationStatus = Literal["SUCCESS", "LOW_CONFIDENCE", "FAILED"]


class RegistrationError(Exception):
    """Raised on malformed registration inputs."""


@dataclass(frozen=True)
class FeatureMatchSummary:
    detector: str
    keypoints_cad: int
    keypoints_real: int
    good_matches: int
    inliers: int
    inlier_ratio: float
    reprojection_error_px: float | None
    runtime_sec: float


@dataclass(frozen=True)
class TransformCandidate:
    transform_type: str
    matrix_working_3x3: list[list[float]]
    ecc_cc: float | None
    post_grad_corr: float
    edge_recall: float
    scale_x: float
    scale_y: float
    rotation_deg: float
    determinant: float
    sane: bool
    runtime_sec: float


@dataclass
class RegistrationResult:
    """Complete CAD-to-Real geometric transformation and quality diagnostics."""

    case_id: str
    cad_filename: str
    real_filename: str
    cad_size_wh: tuple[int, int]
    real_size_wh: tuple[int, int]
    working_size_wh: tuple[int, int]
    status: RegistrationStatus
    selected_method: str
    transform_type: str
    matrix_cad_to_real_3x3: np.ndarray | None
    baseline_grad_corr: float
    post_grad_corr: float
    ecc_score: float | None
    edge_alignment_score: float
    confidence_score: float
    feature_matches: list[FeatureMatchSummary]
    candidates_evaluated: list[TransformCandidate]
    init_source: str
    runtime_sec: float
    failure_reason: str | None = None
    notes: list[str] = field(default_factory=list)
    diagnostics_canvas_bgr: np.ndarray | None = field(default=None, repr=False)


def _smoothed_gradient(gray: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), sigmaX=sigma)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _masked_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    sel = mask > 0
    if int(sel.sum()) < 50:
        return 0.0
    va = a[sel].astype(np.float64)
    vb = b[sel].astype(np.float64)
    if float(va.std()) < 1e-6 or float(vb.std()) < 1e-6:
        return 0.0
    return float(np.corrcoef(va, vb)[0, 1])


def _decompose_2x3(mat_2x3: np.ndarray) -> tuple[float, float, float, float]:
    a, b, c, d = float(mat_2x3[0, 0]), float(mat_2x3[0, 1]), float(mat_2x3[1, 0]), float(mat_2x3[1, 1])
    sx = float(np.hypot(a, c))
    sy = float(np.hypot(b, d))
    rot = float(np.degrees(np.arctan2(c, a)))
    det = a * d - b * c
    return sx, sy, rot, det


def _is_transform_sane_3x3(
    mat_3x3: np.ndarray,
    working_hw: tuple[int, int],
    max_rot_deg: float = 35.0,
) -> bool:
    """Reject inverted, collapsed, excessively skewed, or wildly off-frame 3x3 warps."""
    if not np.all(np.isfinite(mat_3x3)):
        return False
    h, w = working_hw
    if abs(float(mat_3x3[2, 2])) < 1e-6:
        return False
    m = mat_3x3 / float(mat_3x3[2, 2])
    sx, sy, rot_deg, det = _decompose_2x3(m[:2, :])
    if det <= 0.15 or det > 4.0:
        return False
    if sx < 0.45 or sx > 2.2 or sy < 0.45 or sy > 2.2:
        return False
    if abs(rot_deg) > max_rot_deg:
        return False
    if max(sx, sy) / max(1e-6, min(sx, sy)) > 1.5:
        return False

    # Check transformed frame corners remain convex & reasonably bounded (valid perspective)
    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float64)
    hom = np.hstack([corners, np.ones((4, 1), dtype=np.float64)])
    proj = (m @ hom.T).T
    if np.any(proj[:, 2] <= 0.2) or np.any(proj[:, 2] >= 5.0):
        return False
    pts = proj[:, :2] / proj[:, 2:3]
    if np.any(pts[:, 0] < -w * 0.65) or np.any(pts[:, 0] > w * 1.65):
        return False
    if np.any(pts[:, 1] < -h * 0.65) or np.any(pts[:, 1] > h * 1.65):
        return False
    # Check polygon orientation (convexity via consecutive cross products > 0)
    edges = np.roll(pts, -1, axis=0) - pts
    crosses = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    if not np.all(crosses > 0):
        return False
    return True


def _edge_alignment_recall(cad_mask_w: np.ndarray, real_gray_w: np.ndarray, mat_3x3: np.ndarray) -> float:
    h, w = real_gray_w.shape
    warped_mask = cv2.warpPerspective(cad_mask_w, mat_3x3.astype(np.float64), (w, h), flags=cv2.INTER_NEAREST)
    bnd = cv2.morphologyEx(warped_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    tot = int(bnd.sum())
    if tot == 0:
        return 0.0
    med = float(np.median(real_gray_w))
    low = int(max(25, min(90, 0.66 * med)))
    high = int(min(180, max(low * 2, 1.33 * med)))
    redges = cv2.Canny(real_gray_w, low, high)
    rdil = cv2.dilate(redges, np.ones((5, 5), np.uint8)) > 0
    return float((bnd & rdil).sum() / tot)


def _evaluate_feature_matcher(
    w_fg: np.ndarray,
    w_bg: np.ndarray,
    m_dil: np.ndarray,
    detector_name: Literal["ORB", "SIFT"],
) -> tuple[FeatureMatchSummary, np.ndarray | None, Any, Any, list[Any]]:
    t0 = time.perf_counter()
    det = cv2.ORB_create(nfeatures=2000) if detector_name == "ORB" else cv2.SIFT_create(nfeatures=2000)
    norm = cv2.NORM_HAMMING if detector_name == "ORB" else cv2.NORM_L2

    kp1, des1 = det.detectAndCompute(w_fg, m_dil)
    kp2, des2 = det.detectAndCompute(w_bg, None)
    good: list[Any] = []
    if des1 is not None and des2 is not None and len(des1) >= 2 and len(des2) >= 2:
        matcher = cv2.BFMatcher(norm)
        for pair in matcher.knnMatch(des1, des2, k=2):
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])

    inliers = 0
    reproj: float | None = None
    mat_3x3: np.ndarray | None = None
    if len(good) >= 6:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        h_mat, inl_mask = cv2.findHomography(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if h_mat is not None and inl_mask is not None:
            inl_b = inl_mask.ravel().astype(bool)
            inliers = int(inl_b.sum())
            if inliers > 0:
                proj = cv2.perspectiveTransform(pts1[inl_b], h_mat).reshape(-1, 2)
                reproj = round(float(np.linalg.norm(proj - pts2[inl_b].reshape(-1, 2), axis=1).mean()), 3)
                mat_3x3 = h_mat.astype(np.float64)

    ratio = round(float(inliers / len(good)), 4) if good else 0.0
    return (
        FeatureMatchSummary(
            detector=detector_name,
            keypoints_cad=len(kp1),
            keypoints_real=len(kp2),
            good_matches=len(good),
            inliers=inliers,
            inlier_ratio=ratio,
            reprojection_error_px=reproj,
            runtime_sec=round(time.perf_counter() - t0, 4),
        ),
        mat_3x3,
        kp1,
        kp2,
        good,
    )


def warp_image_to_real(
    cad_image: np.ndarray,
    matrix_3x3: np.ndarray,
    target_shape_hw: tuple[int, int],
) -> np.ndarray:
    """Warp CAD color/gray image into real coordinates (handles affine & perspective)."""
    h, w = target_shape_hw
    return cv2.warpPerspective(
        cad_image,
        matrix_3x3.astype(np.float64),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def warp_mask_to_real(
    stencil_mask: np.ndarray,
    matrix_3x3: np.ndarray,
    target_shape_hw: tuple[int, int],
) -> np.ndarray:
    """Warp discrete stencil mask strictly with nearest-neighbor interpolation."""
    h, w = target_shape_hw
    return cv2.warpPerspective(
        stencil_mask,
        matrix_3x3.astype(np.float64),
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def register_cad_to_real(
    cad_bgr_or_bgra: np.ndarray,
    real_bgr_or_bgra: np.ndarray,
    cad_stencil_mask: np.ndarray,
    case_id: str = "Case",
    cad_filename: str = "cad.png",
    real_filename: str = "real.png",
    config: CADVisionConfig | None = None,
) -> RegistrationResult:
    """Register a CAD image (any resolution) onto a physical assembly photograph."""
    t0 = time.perf_counter()
    cfg = config or get_default_config()

    if cad_bgr_or_bgra is None or cad_bgr_or_bgra.size == 0 or real_bgr_or_bgra is None or real_bgr_or_bgra.size == 0:
        raise RegistrationError("CAD and real images must be non-empty.")
    if cad_stencil_mask is None or cad_stencil_mask.shape[:2] != cad_bgr_or_bgra.shape[:2]:
        raise RegistrationError("CAD mask dimensions must match CAD image.")

    hc, wc = cad_bgr_or_bgra.shape[:2]
    hr, wr = real_bgr_or_bgra.shape[:2]

    cad_prep = preprocess_image(cad_bgr_or_bgra, cad_filename, "cad", PreprocessParams(working_max_dim=cfg.reg_working_max_dim))
    real_prep = preprocess_image(real_bgr_or_bgra, real_filename, "real", PreprocessParams(working_max_dim=cfg.reg_working_max_dim))

    # Common working dimensions derived from real image aspect ratio so both CAD & Real rescale cleanly
    w_scale = cfg.reg_working_max_dim / float(max(hr, wr)) if max(hr, wr) > cfg.reg_working_max_dim else 1.0
    w_w = max(32, int(round(wr * w_scale)))
    h_w = max(32, int(round(hr * w_scale)))

    w_fg = cv2.resize(cad_prep.enhanced_gray, (w_w, h_w), interpolation=cv2.INTER_AREA)
    w_bg = cv2.resize(real_prep.enhanced_gray, (w_w, h_w), interpolation=cv2.INTER_AREA)
    fg_mask_full = (cad_stencil_mask > 0).astype(np.uint8) * 255
    if int((fg_mask_full > 0).sum()) == 0:
        return RegistrationResult(
            case_id, cad_filename, real_filename, (wc, hc), (wr, hr), (w_w, h_w),
            "FAILED", "none", "none", None, 0.0, 0.0, None, 0.0, 0.0, [], [], "none",
            round(time.perf_counter() - t0, 4), "CAD segmentation mask contains zero foreground pixels.",
        )

    m_fg_w = cv2.resize(fg_mask_full, (w_w, h_w), interpolation=cv2.INTER_NEAREST)
    m_dil_w = cv2.dilate(m_fg_w, np.ones((15, 15), np.uint8))
    g_fg = _smoothed_gradient(w_fg)
    g_bg = _smoothed_gradient(w_bg)
    baseline_corr = _masked_corr(g_fg, g_bg, m_fg_w)

    if float(g_bg.std()) < 1e-3 or float(w_bg.std()) < 1.0:
        return RegistrationResult(
            case_id, cad_filename, real_filename, (wc, hc), (wr, hr), (w_w, h_w),
            "FAILED", "none", "none", None, round(baseline_corr, 4), 0.0, None, 0.0, 0.0, [], [], "none",
            round(time.perf_counter() - t0, 4), "Real image has insufficient contrast/texture for registration.",
        )

    # 1. Cross-domain ORB + SIFT RANSAC Homography
    orb_sum, orb_mat, kp1_orb, kp2_orb, good_orb = _evaluate_feature_matcher(w_fg, w_bg, m_dil_w, "ORB")
    sift_sum, sift_mat, kp1_sift, kp2_sift, good_sift = _evaluate_feature_matcher(w_fg, w_bg, m_dil_w, "SIFT")
    feat_sums = [orb_sum, sift_sum]

    # 2. Seed selection: RANSAC feature seed -> phase correlation translation check -> identity
    init_3x3 = np.eye(3, dtype=np.float64)
    init_source = "identity"
    for fsum, fmat in ((sift_sum, sift_mat), (orb_sum, orb_mat)):
        if fmat is not None and fsum.inliers >= 8 and fsum.inlier_ratio >= 0.15 and _is_transform_sane_3x3(fmat, (h_w, w_w)):
            init_3x3 = fmat
            init_source = fsum.detector
            break

    if init_source == "identity":
        try:
            g_fg_m = g_fg * (m_dil_w > 0).astype(np.float32)
            (dx_pc, dy_pc), resp_pc = cv2.phaseCorrelate(np.float32(g_fg_m), np.float32(g_bg))
            if resp_pc > 0.08 and np.hypot(dx_pc, dy_pc) >= 8.0 and abs(dx_pc) < w_w * 0.45 and abs(dy_pc) < h_w * 0.45:
                pc_mat = np.array([[1.0, 0.0, dx_pc], [0.0, 1.0, dy_pc], [0.0, 0.0, 1.0]], dtype=np.float64)
                gw_pc = cv2.warpPerspective(g_fg, pc_mat, (w_w, h_w))
                mw_pc = cv2.warpPerspective(m_fg_w, pc_mat, (w_w, h_w), flags=cv2.INTER_NEAREST)
                if _masked_corr(gw_pc, g_bg, mw_pc) > baseline_corr + 0.03:
                    init_3x3 = pc_mat
                    init_source = "phase_correlation"
        except cv2.error:
            pass

    # 3. Masked Gradient-ECC across identity, translation, euclidean, affine, homography
    candidates: list[TransformCandidate] = []
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_max_iterations, cfg.ecc_eps)

    id_mat = np.eye(3, dtype=np.float64)
    candidates.append(
        TransformCandidate(
            "identity", np.round(id_mat, 6).tolist(), None, round(baseline_corr, 4),
            round(_edge_alignment_recall(m_fg_w, w_bg, id_mat), 4), 1.0, 1.0, 0.0, 1.0, True, 0.0,
        )
    )

    ecc_modes = [
        (cv2.MOTION_TRANSLATION, "translation"),
        (cv2.MOTION_EUCLIDEAN, "euclidean"),
        (cv2.MOTION_AFFINE, "affine"),
        (cv2.MOTION_HOMOGRAPHY, "homography"),
    ]
    inv_init_3x3 = np.linalg.inv(init_3x3)

    for flag, mode_name in ecc_modes:
        tc0 = time.perf_counter()
        if flag == cv2.MOTION_HOMOGRAPHY:
            warp_inv = inv_init_3x3.astype(np.float32)
        elif flag == cv2.MOTION_TRANSLATION:
            warp_inv = np.eye(2, 3, dtype=np.float32)
            warp_inv[0, 2] = float(inv_init_3x3[0, 2])
            warp_inv[1, 2] = float(inv_init_3x3[1, 2])
        else:
            warp_inv = inv_init_3x3[:2, :].astype(np.float32)

        try:
            cc, warp_inv_opt = cv2.findTransformECC(g_bg, g_fg, warp_inv, flag, crit, inputMask=m_fg_w)
            if flag == cv2.MOTION_HOMOGRAPHY:
                fwd_3x3 = np.linalg.inv(warp_inv_opt.astype(np.float64))
                fwd_3x3 /= fwd_3x3[2, 2]
            else:
                fwd_2x3 = cv2.invertAffineTransform(warp_inv_opt).astype(np.float64)
                fwd_3x3 = np.vstack([fwd_2x3, [0.0, 0.0, 1.0]])

            sane = _is_transform_sane_3x3(fwd_3x3, (h_w, w_w))
            g_warped = cv2.warpPerspective(g_fg, fwd_3x3, (w_w, h_w), flags=cv2.INTER_LINEAR)
            m_warped = cv2.warpPerspective(m_fg_w, fwd_3x3, (w_w, h_w), flags=cv2.INTER_NEAREST)
            post_corr = _masked_corr(g_warped, g_bg, m_warped)
            edge_rec = _edge_alignment_recall(m_fg_w, w_bg, fwd_3x3)
            sx, sy, rot_deg, det = _decompose_2x3(fwd_3x3[:2, :])
            candidates.append(
                TransformCandidate(
                    mode_name, np.round(fwd_3x3, 6).tolist(), round(float(cc), 4),
                    round(post_corr, 4), round(edge_rec, 4), round(sx, 4), round(sy, 4),
                    round(rot_deg, 3), round(det, 4), sane, round(time.perf_counter() - tc0, 4),
                )
            )
        except cv2.error as exc:
            logger.warning("ECC-%s failed on %s/%s: %s", mode_name, case_id, real_filename, exc)

    sane_cands = [c for c in candidates if c.sane]
    if not sane_cands:
        return RegistrationResult(
            case_id, cad_filename, real_filename, (wc, hc), (wr, hr), (w_w, h_w),
            "FAILED", "none", "none", None, round(baseline_corr, 4), 0.0, None, 0.0, 0.0,
            feat_sums, candidates, init_source, round(time.perf_counter() - t0, 4),
            "All transformation candidates failed geometric sanity checks.",
        )

    def _score(c: TransformCandidate) -> float:
        return c.post_grad_corr + 0.35 * c.edge_recall

    best_cand = max(sane_cands, key=_score)
    best_sc = _score(best_cand)
    simplicity = {"identity": 0, "translation": 1, "euclidean": 2, "affine": 3, "homography": 4}
    for cand in sorted(sane_cands, key=lambda x: simplicity.get(x.transform_type, 99)):
        if _score(cand) >= best_sc - 0.012 and cand.transform_type != "identity":
            best_cand = cand
            break

    h_work = np.array(best_cand.matrix_working_3x3, dtype=np.float64)
    # Rescale matrix from working space cleanly across potentially different CAD & Real resolutions
    s_cad = np.diag([w_w / float(wc), h_w / float(hc), 1.0])
    s_real_inv = np.diag([float(wr) / w_w, float(hr) / h_w, 1.0])
    full_3x3 = s_real_inv @ h_work @ s_cad
    full_3x3 /= full_3x3[2, 2]

    ecc_val = best_cand.ecc_cc if best_cand.ecc_cc is not None else best_cand.post_grad_corr
    conf = max(0.0, min(1.0, 0.45 * max(0.0, best_cand.post_grad_corr) + 0.35 * max(0.0, ecc_val) + 0.20 * best_cand.edge_recall))

    if best_cand.post_grad_corr < 0.25 or ecc_val < 0.30:
        status: RegistrationStatus = "FAILED"
        fail_reason: str | None = f"Low alignment quality (post_grad_corr={best_cand.post_grad_corr:.3f}, ecc={ecc_val:.3f})."
        full_out: np.ndarray | None = None
    elif best_cand.post_grad_corr < 0.45 or best_cand.edge_recall < 0.25:
        status = "LOW_CONFIDENCE"
        fail_reason = None
        full_out = full_3x3
    else:
        status = "SUCCESS"
        fail_reason = None
        full_out = full_3x3

    # Build compact working-scale diagnostics canvas for downstream reporting
    diag_canvas = _build_registration_diagnostics_canvas(
        w_fg_bgr=cv2.resize(cad_prep.bgr, (w_w, h_w), interpolation=cv2.INTER_AREA),
        w_bg_bgr=cv2.resize(real_prep.bgr, (w_w, h_w), interpolation=cv2.INTER_AREA),
        g_fg=g_fg,
        g_bg=g_bg,
        h_work=h_work,
        kp1_orb=kp1_orb,
        kp2_orb=kp2_orb,
        good_orb=good_orb,
        kp1_sift=kp1_sift,
        kp2_sift=kp2_sift,
        good_sift=good_sift,
        status=status,
        method=f"gradient_ecc_{best_cand.transform_type}",
        conf=conf,
        post_corr=best_cand.post_grad_corr,
        edge_rec=best_cand.edge_recall,
    )

    notes = [
        f"Init seed: {init_source} (ORB inliers={orb_sum.inliers}/{orb_sum.good_matches}, SIFT inliers={sift_sum.inliers}/{sift_sum.good_matches}).",
        f"Resolution mapping: CAD {wc}x{hc} -> Real {wr}x{hr} via working {w_w}x{h_w}.",
    ]
    del cad_prep, real_prep, fg_mask_full
    gc.collect()

    return RegistrationResult(
        case_id=case_id,
        cad_filename=cad_filename,
        real_filename=real_filename,
        cad_size_wh=(wc, hc),
        real_size_wh=(wr, hr),
        working_size_wh=(w_w, h_w),
        status=status,
        selected_method=f"gradient_ecc_{best_cand.transform_type}",
        transform_type=best_cand.transform_type,
        matrix_cad_to_real_3x3=full_out,
        baseline_grad_corr=round(baseline_corr, 4),
        post_grad_corr=best_cand.post_grad_corr,
        ecc_score=best_cand.ecc_cc,
        edge_alignment_score=best_cand.edge_recall,
        confidence_score=round(conf, 4),
        feature_matches=feat_sums,
        candidates_evaluated=candidates,
        init_source=init_source,
        runtime_sec=round(time.perf_counter() - t0, 4),
        failure_reason=fail_reason,
        notes=notes,
        diagnostics_canvas_bgr=diag_canvas,
    )


def _build_registration_diagnostics_canvas(
    w_fg_bgr: np.ndarray,
    w_bg_bgr: np.ndarray,
    g_fg: np.ndarray,
    g_bg: np.ndarray,
    h_work: np.ndarray,
    kp1_orb: Any,
    kp2_orb: Any,
    good_orb: list[Any],
    kp1_sift: Any,
    kp2_sift: Any,
    good_sift: list[Any],
    status: str,
    method: str,
    conf: float,
    post_corr: float,
    edge_rec: float,
) -> np.ndarray:
    """Render a crisp 2x2 registration diagnostics canvas (BGR)."""
    hw, ww = w_bg_bgr.shape[:2]
    pw, ph = 560, 420

    def _fit(im: np.ndarray, title: str) -> np.ndarray:
        sc = min(pw / im.shape[1], (ph - 30) / im.shape[0])
        rz = cv2.resize(im, (max(1, int(round(im.shape[1] * sc))), max(1, int(round(im.shape[0] * sc)))), interpolation=cv2.INTER_AREA)
        card = np.full((ph, pw, 3), 245, dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (pw, 28), (42, 48, 58), -1)
        cv2.putText(card, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
        oy = 28 + (ph - 28 - rz.shape[0]) // 2
        ox = (pw - rz.shape[1]) // 2
        card[oy : oy + rz.shape[0], ox : ox + rz.shape[1]] = rz
        return card

    warped_fg = cv2.warpPerspective(w_fg_bgr, h_work, (ww, hw), flags=cv2.INTER_LINEAR)
    overlay = cv2.addWeighted(w_bg_bgr, 0.58, warped_fg, 0.42, 0.0)
    init_overlay = cv2.addWeighted(w_bg_bgr, 0.58, w_fg_bgr, 0.42, 0.0)

    g_warped = cv2.warpPerspective(g_fg, h_work, (ww, hw), flags=cv2.INTER_LINEAR)
    diff = np.abs(g_warped - g_bg)
    dmax = float(diff.max())
    diff_u8 = np.clip(diff / dmax * 255.0, 0, 255).astype(np.uint8) if dmax > 0 else np.zeros((hw, ww), dtype=np.uint8)
    diff_heat = cv2.applyColorMap(diff_u8, cv2.COLORMAP_INFERNO)

    if len(good_sift) >= len(good_orb) and good_sift:
        m_img = cv2.drawMatches(w_fg_bgr, kp1_sift, w_bg_bgr, kp2_sift, good_sift[:25], None, flags=2)
        m_title = f"SIFT Matches (good={len(good_sift)})"
    else:
        m_img = cv2.drawMatches(w_fg_bgr, kp1_orb, w_bg_bgr, kp2_orb, good_orb[:25], None, flags=2)
        m_title = f"ORB Matches (good={len(good_orb)})"

    c1 = _fit(init_overlay, "Initial Overlap (Identity Seed)")
    c2 = _fit(overlay, f"Final Alignment: {method} ({status}, conf={conf:.3f})")
    c3 = _fit(diff_heat, f"Gradient Diff Heatmap (corr={post_corr:.3f}, edge={edge_rec:.3f})")
    c4 = _fit(m_img, m_title)
    return np.vstack([np.hstack([c1, c2]), np.hstack([c3, c4])])
