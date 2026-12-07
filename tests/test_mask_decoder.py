"""Tests for segmentation mask decoding, channel validation, and speckle sanitization."""

from __future__ import annotations

import numpy as np
import pytest

from cadvision.config import get_default_config
from cadvision.data_loader import ComponentSpec, discover_case_directories, load_image_safe, resolve_case
from cadvision.mask_decoder import (
    MaskDecodingError,
    build_component_inventory,
    decode_mask,
    sanitize_component_mask,
)


def test_real_dataset_masks_decode_cleanly() -> None:
    cfg = get_default_config()
    dirs = discover_case_directories(cfg.dataset_dir, cfg)
    c1 = resolve_case(dirs[0], cfg.dataset_dir, cfg)
    c2 = resolve_case(dirs[1], cfg.dataset_dir, cfg)

    m1, _ = load_image_safe(c1.mask_path, "mask")
    d1 = decode_mask(m1, c1.components, channel_order="AUTO")
    inv1 = build_component_inventory(c1.case_id, d1, c1.components, cfg)
    assert d1.channel_convention == "BGR_RED_CHANNEL"
    assert d1.unknown_values == ()
    assert sum(1 for i in inv1 if i.visibility_assessment == "PRESENT_IN_CAD_MASK") == 14
    assert sum(1 for i in inv1 if i.visibility_assessment == "FRAGMENTED_OR_EDGE_ONLY") == 15
    assert sum(1 for i in inv1 if i.visibility_assessment == "ABSENT_IN_CAD_MASK") == 3

    m2, _ = load_image_safe(c2.mask_path, "mask")
    d2 = decode_mask(m2, c2.components, channel_order="AUTO")
    inv2 = build_component_inventory(c2.case_id, d2, c2.components, cfg)
    assert d2.channel_convention == "BGR_RED_CHANNEL"
    assert d2.unknown_values == ()
    assert sum(1 for i in inv2 if i.visibility_assessment == "PRESENT_IN_CAD_MASK") == 8


def test_invalid_channels_and_speckle_filtering() -> None:
    specs = [ComponentSpec(0, "bolt", 4), ComponentSpec(1, "hidden", 9)]
    bad_mask = np.zeros((40, 40, 3), dtype=np.uint8)
    bad_mask[5:15, 5:15, 0] = 4  # Blue
    bad_mask[5:15, 5:15, 2] = 4  # Red simultaneously -> invalid
    with pytest.raises(MaskDecodingError):
        decode_mask(bad_mask, specs, channel_order="AUTO")

    # Good mask with isolated 1-px speckle far from core body
    mask = np.zeros((100, 100, 3), dtype=np.uint8)
    mask[10:40, 10:40, 2] = 4
    mask[90, 90, 2] = 4  # 1-px speckle
    dec = decode_mask(mask, specs)
    assert dec.missing_json_values == (9,)
    clean = sanitize_component_mask(dec.stencil_map, 4)
    assert clean[90, 90] == 0
    assert int(clean.sum()) == 900
