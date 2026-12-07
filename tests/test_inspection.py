"""Unit tests for component inspection (PRESENT / ABSENT / UNCERTAIN) and safety gates."""

from __future__ import annotations

import numpy as np
import pytest

from cadvision.data_loader import ComponentSpec
from cadvision.inspection import InspectionError, inspect_image
from cadvision.registration import RegistrationResult


def _build_synthetic_case(
    bolt_state: str = "present",  # present | absent_flat | occlude | reloc
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[ComponentSpec], RegistrationResult]:
    h, w = 260, 320
    cad = np.full((h, w, 3), 25, dtype=np.uint8)
    real = np.full((h, w, 3), 120, dtype=np.uint8)
    mask = np.zeros((h, w, 3), dtype=np.uint8)

    cad[30:230, 40:280] = (120, 95, 75)
    real[30:230, 40:280] = (120, 120, 120)
    mask[30:230, 40:280, 2] = 1

    bx, by, bw, bh = 100, 90, 40, 40
    mask[by : by + bh, bx : bx + bw, 2] = 2

    def _draw_bolt(img: np.ndarray, ox: int, oy: int) -> None:
        yy, xx = np.ogrid[:bh, :bw]
        dist = np.sqrt((xx - bw / 2.0) ** 2 + (yy - bh / 2.0) ** 2)
        patch = img[oy : oy + bh, ox : ox + bw].copy()
        patch[(dist >= 12) & (dist <= 18)] = (210, 210, 210)
        hi = (dist < 12) & (((xx + yy) % 6) < 3)
        lo = (dist < 12) & (~hi)
        patch[hi] = (230, 230, 230)
        patch[lo] = (65, 65, 65)
        img[oy : oy + bh, ox : ox + bw] = patch

    _draw_bolt(cad, bx, by)
    if bolt_state == "present":
        _draw_bolt(real, bx, by)
    elif bolt_state == "occlude":
        patch = np.full((bh, bw, 3), 115, dtype=np.uint8)
        patch[::4, :, :] = 142
        patch[:, ::5, :] = 102
        real[by : by + bh, bx : bx + bw] = patch
    elif bolt_state == "reloc":
        _draw_bolt(real, bx + 55, by + 40)

    specs = [
        ComponentSpec(0, "plate", 1),
        ComponentSpec(1, "fastener", 2),
        ComponentSpec(2, "missing_mask_occluded", 3),
    ]
    reg = RegistrationResult(
        "Syn", "cad.png", "real.png", (w, h), (w, h), (w, h),
        "SUCCESS", "identity", "identity", np.eye(3, dtype=np.float64),
        0.9, 0.9, 0.9, 0.9, 0.9, [], [], "identity", 0.01,
    )
    return cad, real, mask, specs, reg


def test_present_absent_and_missing_mask_semantics() -> None:
    cad, real, mask, specs, reg = _build_synthetic_case("present")
    rep, _, _, _ = inspect_image("Syn", cad, real, mask, specs, reg_result=reg)
    by_name = {c.component_name: c for c in rep.components}
    assert by_name["plate"].status == "PRESENT"
    assert by_name["fastener"].status == "PRESENT"
    # Missing mask label MUST stay UNCERTAIN, NEVER ABSENT
    assert by_name["missing_mask_occluded"].status == "UNCERTAIN"
    assert by_name["missing_mask_occluded"].reason_code == "NOT_VISIBLE_IN_CAD_VIEW"

    cad2, real2, mask2, specs2, reg2 = _build_synthetic_case("absent_flat")
    rep2, _, _, _ = inspect_image("SynAbs", cad2, real2, mask2, specs2, reg_result=reg2)
    assert next(c for c in rep2.components if c.component_name == "fastener").status == "ABSENT"


def test_occlusion_relocation_and_failed_registration_gates() -> None:
    cad, real_occ, mask, specs, reg = _build_synthetic_case("occlude")
    rep_occ, _, _, _ = inspect_image("SynOcc", cad, real_occ, mask, specs, reg_result=reg)
    assert next(c for c in rep_occ.components if c.component_name == "fastener").status in ("UNCERTAIN", "ABSENT")
    assert next(c for c in rep_occ.components if c.component_name == "fastener").status != "PRESENT"

    cad_r, real_rel, mask_r, specs_r, reg_r = _build_synthetic_case("reloc")
    rep_rel, _, _, _ = inspect_image("SynRel", cad_r, real_rel, mask_r, specs_r, reg_result=reg_r)
    f_rel = next(c for c in rep_rel.components if c.component_name == "fastener")
    assert f_rel.status == "ABSENT"
    assert f_rel.potential_relocation is not None
    assert f_rel.potential_relocation.displacement_px >= 24.0

    failed_reg = RegistrationResult(
        "Fail", "cad.png", "real.png", (320, 260), (320, 260), (320, 260),
        "FAILED", "none", "none", None, 0.0, 0.0, None, 0.0, 0.0, [], [], "none", 0.01, "Simulated failure",
    )
    rep_fail, _, _, _ = inspect_image("Fail", cad, real_occ, mask, specs, reg_result=failed_reg)
    assert all(c.status == "UNCERTAIN" and c.reason_code == "REGISTRATION_FAILED" for c in rep_fail.components)

    with pytest.raises(InspectionError):
        inspect_image("Bad", np.empty((0, 0, 3), dtype=np.uint8), real_occ, mask, specs)


def test_recessed_empty_hole_and_overlapping_cluster_relocation() -> None:
    """Verify recessed empty chamfered holes -> ABSENT and overlapping washer+nut shifts do not mask each other."""
    h, w = 280, 340
    cad = np.full((h, w, 3), 25, dtype=np.uint8)
    real_hole = np.full((h, w, 3), 118, dtype=np.uint8)
    mask = np.zeros((h, w, 3), dtype=np.uint8)

    cad[25:255, 30:310] = (120, 95, 75)
    real_hole[25:255, 30:310] = (118, 118, 118)
    mask[25:255, 30:310, 2] = 1

    # Bolt hole region (SV=2): dark rim annulus (chamfer), smooth inner center
    hx, hy, hr = 110, 110, 28
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - hx) ** 2 + (yy - hy) ** 2)
    mask[dist <= hr, 2] = 2
    # CAD has textured hex head inside SV=2
    hi = (dist <= hr) & (((xx + yy) % 6) < 3)
    cad[dist <= hr] = (70, 70, 70)
    cad[hi] = (230, 230, 230)
    # Real image has an empty chamfered hole: subtle rim shading at r in [18..27], smooth hole core (r < 17)
    real_hole[(dist >= 18) & (dist <= 27)] = (88, 88, 88)
    real_hole[(dist >= 23) & (dist <= 26)] = (118, 118, 118)
    real_hole[dist < 18] = (104, 104, 104)

    specs = [ComponentSpec(0, "plate", 1), ComponentSpec(1, "empty_hole_bolt", 2)]
    reg = RegistrationResult(
        "HoleSyn", "cad.png", "real.png", (w, h), (w, h), (w, h),
        "SUCCESS", "identity", "identity", np.eye(3, dtype=np.float64),
        0.9, 0.9, 0.9, 0.9, 0.9, [], [], "identity", 0.01,
    )
    rep_hole, _, _, _ = inspect_image("HoleSyn", cad, real_hole, mask, specs, reg_result=reg)
    hole_res = next(c for c in rep_hole.components if c.component_name == "empty_hole_bolt")
    assert hole_res.status == "ABSENT"
    assert hole_res.reason_code == "ABSENT_EMPTY_HOLE_OR_LOW_DETAIL"

    # Now test concentric washer (SV=2) + nut (SV=3) intact -> both PRESENT
    cad2 = np.full((h, w, 3), 25, dtype=np.uint8)
    real2 = np.full((h, w, 3), 118, dtype=np.uint8)
    mask2 = np.zeros((h, w, 3), dtype=np.uint8)
    cad2[25:255, 30:310] = (120, 95, 75)
    real2[25:255, 30:310] = (118, 118, 118)
    mask2[25:255, 30:310, 2] = 1

    def _draw_cluster(img: np.ndarray, cx: int, cy: int) -> None:
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        img[(d >= 20) & (d <= 34)] = (208, 208, 208)
        img[(d >= 31) & (d <= 35)] = (50, 50, 50)
        # Non-periodic hex-like shaded nut head with directional keyway
        img[d < 20] = (92, 92, 92)
        img[(d >= 16) & (d <= 20)] = (45, 45, 45)
        img[(d < 14) & (yy < cy)] = (175, 175, 175)
        img[(d < 10) & (np.abs(xx - cx) <= 2)] = (42, 42, 42)
        img[(d < 10) & (np.abs(yy - cy) <= 2)] = (225, 225, 225)

    mask2[(dist >= 20) & (dist <= 34), 2] = 2  # washer
    mask2[dist < 20, 2] = 3                    # concentric nut
    _draw_cluster(cad2, hx, hy)
    _draw_cluster(real2, hx, hy)
    specs2 = [ComponentSpec(0, "plate", 1), ComponentSpec(1, "washer", 2), ComponentSpec(2, "nut", 3)]
    rep_ok, _, _, _ = inspect_image("ConcOK", cad2, real2, mask2, specs2, reg_result=reg)
    by_ok = {c.component_name: c for c in rep_ok.components}
    assert by_ok["washer"].status == "PRESENT"
    assert by_ok["nut"].status == "PRESENT"

    # Now shift concentric washer+nut together by (+36, +30) -> neither blacks out the other
    real_sh = np.full((h, w, 3), 118, dtype=np.uint8)
    real_sh[25:255, 30:310] = (118, 118, 118)
    _draw_cluster(real_sh, hx + 36, hy + 30)
    rep_sh, _, _, _ = inspect_image("ConcShift", cad2, real_sh, mask2, specs2, reg_result=reg)
    by_sh = {c.component_name: c for c in rep_sh.components}
    assert by_sh["nut"].status == "ABSENT"
    assert by_sh["washer"].status == "ABSENT"
