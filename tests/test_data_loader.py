"""Tests for filename-agnostic dataset discovery, JSON validation, and safe loading."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cadvision.config import get_default_config
from cadvision.data_loader import (
    DatasetValidationError,
    discover_case_directories,
    load_image_safe,
    load_json_mapping,
    resolve_case,
)


def test_real_dataset_discovery_and_resolution() -> None:
    cfg = get_default_config()
    dirs = discover_case_directories(cfg.dataset_dir, cfg)
    assert len(dirs) == 2

    c1 = resolve_case(dirs[0], cfg.dataset_dir, cfg)
    c2 = resolve_case(dirs[1], cfg.dataset_dir, cfg)
    assert c1.case_id == "Case1"
    assert len(c1.components) == 32
    assert len(c1.real_paths) == 4

    assert c2.case_id == "TestCase2"
    assert len(c2.components) == 32
    assert len(c2.real_paths) == 1
    assert c2.json_mask_key == "0000_00.bmp"
    assert c2.mask_path.name == "Mask_00_00.bmp"
    assert any("resolved structurally" in w for w in c2.warnings)


def test_arbitrary_filenames_discovered_without_hardcoding(tmp_path: Path) -> None:
    cdir = tmp_path / "custom_assembly"
    cdir.mkdir()
    h, w = 80, 100
    # Synthetic CAD render on pure black backdrop named render_alpha.png
    cad = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(cad, (25, 20), (75, 60), (140, 110, 90), -1)
    cv2.imwrite(str(cdir / "render_alpha.png"), cad)

    # Real photo named photo_sample.png with textured background
    real = np.full((h, w, 3), 160, dtype=np.uint8)
    real[::2, :, :] = 120
    cv2.rectangle(real, (25, 20), (75, 60), (125, 125, 125), -1)
    cv2.imwrite(str(cdir / "photo_sample.png"), real)

    # Mask named seg_labels.png (even .png instead of .bmp!)
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    mask[20:60, 25:75, 2] = 7
    cv2.imwrite(str(cdir / "seg_labels.png"), mask)

    (cdir / "parts_list.json").write_text(
        json.dumps({"wrong_name.bmp": [{"NodeId": 1, "Name": "bracket", "StencilValue": 7}]}),
        encoding="utf-8",
    )

    resolved = resolve_case(cdir, tmp_path)
    assert resolved.mask_path.name == "seg_labels.png"
    assert resolved.cad_path.name == "render_alpha.png"
    assert [p.name for p in resolved.real_paths] == ["photo_sample.png"]


def test_corrupt_files_and_bad_json_rejected(tmp_path: Path) -> None:
    bad_img = tmp_path / "bad.png"
    bad_img.write_text("not an image", encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_image_safe(bad_img)

    dup_json = tmp_path / "dup.json"
    dup_json.write_text(
        json.dumps({"m.bmp": [{"NodeId": 0, "Name": "a", "StencilValue": 5}, {"NodeId": 1, "Name": "b", "StencilValue": 5}]}),
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError):
        load_json_mapping(dup_json)
