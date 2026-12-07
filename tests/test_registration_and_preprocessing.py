"""Tests for preprocessing, alpha compositing, and multi-resolution registration."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from cadvision.preprocessing import PreprocessingError, handle_alpha_channel, preprocess_image
from cadvision.registration import (
    RegistrationError,
    register_cad_to_real,
    warp_mask_to_real,
)


def test_alpha_compositing_and_non_mutation() -> None:
    bgra = np.full((60, 80, 4), 255, dtype=np.uint8)
    bgra[:, :, :3] = (0, 255, 0)
    bgra[0:10, 0:10, 3] = 0
    snapshot = bgra.copy()

    bgr, diag = handle_alpha_channel(bgra, bg_fill_bgr=(128, 128, 128))
    assert np.array_equal(bgra, snapshot)
    assert diag.composited_to_bgr is True
    assert diag.non_opaque_pixel_count == 100
    assert tuple(bgr[2, 2]) == (128, 128, 128)
    assert tuple(bgr[30, 30]) == (0, 255, 0)

    prep = preprocess_image(bgra)
    assert prep.enhanced_gray.shape == (60, 80)

    with pytest.raises(PreprocessingError):
        handle_alpha_channel(np.empty((0, 0, 3), dtype=np.uint8))


def test_multi_resolution_and_rotated_registration_and_mask_nearest() -> None:
    # Build CAD at 200x260 and Real at DIFFERENT resolution 400x520 with slight shift + rotation
    hc, wc = 200, 260
    hr, wr = 400, 520
    cad = np.zeros((hc, wc, 3), dtype=np.uint8)
    mask = np.zeros((hc, wc), dtype=np.uint8)
    cad[40:160, 50:210] = (140, 100, 70)
    mask[40:160, 50:210] = 2
    for cx, cy in [(80, 70), (180, 70), (80, 130), (180, 130), (130, 100)]:
        cv2.circle(cad, (cx, cy), 10, (220, 220, 220), -1)
        cv2.circle(mask, (cx, cy), 10, 10, -1)

    m_true = cv2.getRotationMatrix2D((wc / 2.0, hc / 2.0), -4.0, 2.0)
    m_true[0, 2] += 140.0
    m_true[1, 2] += 95.0
    real = cv2.warpAffine(cad, m_true, (wr, hr), borderValue=(45, 50, 55))

    res = register_cad_to_real(cad, real, mask, case_id="ResTest")
    assert res.status in ("SUCCESS", "LOW_CONFIDENCE")
    assert res.matrix_cad_to_real_3x3 is not None
    assert res.cad_size_wh == (wc, hc)
    assert res.real_size_wh == (wr, hr)

    warped_m = warp_mask_to_real(mask, res.matrix_cad_to_real_3x3, (hr, wr))
    assert warped_m.shape == (hr, wr)
    assert set(int(v) for v in np.unique(warped_m)).issubset({0, 2, 10})


def test_blank_real_image_triggers_registration_failed() -> None:
    cad = np.zeros((100, 120, 3), dtype=np.uint8)
    cad[20:80, 20:100] = 180
    mask = np.zeros((100, 120), dtype=np.uint8)
    mask[20:80, 20:100] = 1
    blank_real = np.full((100, 120, 3), 120, dtype=np.uint8)

    res = register_cad_to_real(cad, blank_real, mask)
    assert res.status == "FAILED"
    assert res.matrix_cad_to_real_3x3 is None

    with pytest.raises(RegistrationError):
        register_cad_to_real(cad, blank_real, np.zeros((50, 50), dtype=np.uint8))
