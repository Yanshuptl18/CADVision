"""End-to-end automated batch pipeline, visualization, and reporting tests."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cadvision.config import CADVisionConfig, OutputPaths
from cadvision.pipeline import run_batch_pipeline


def _has_color(img: np.ndarray, bgr: tuple[int, int, int], tol: int = 12) -> bool:
    diff = np.abs(img.astype(np.int16) - np.array(bgr, dtype=np.int16))
    return bool(np.any(np.all(diff <= tol, axis=2)))


def test_end_to_end_batch_pipeline_all_deliverables_generated(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dataset"
    out_root = tmp_path / "outputs"
    cdir = ds_dir / "AssemblyA"
    cdir.mkdir(parents=True)

    h, w = 260, 340
    # CAD render on black backdrop
    cad = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(cad, (40, 30), (300, 230), (140, 110, 90), -1)
    cv2.rectangle(cad, (60, 175), (150, 200), (20, 20, 20), -1)
    cv2.rectangle(cad, (180, 175), (270, 200), (20, 20, 20), -1)
    mask[30:230, 40:300, 2] = 1

    def _bolt(img: np.ndarray, ox: int, oy: int) -> None:
        yy, xx = np.ogrid[:44, :44]
        hi = ((xx + yy) % 6) < 3
        patch = img[oy : oy + 44, ox : ox + 44].copy()
        patch[hi] = (235, 235, 235)
        patch[~hi] = (55, 55, 55)
        img[oy : oy + 44, ox : ox + 44] = patch

    mask[65:109, 75:119, 2] = 2
    _bolt(cad, 75, 65)
    mask[65:109, 205:249, 2] = 3
    _bolt(cad, 205, 65)

    real = np.full((h, w, 3), 215, dtype=np.uint8)
    cv2.rectangle(real, (40, 30), (300, 230), (120, 120, 120), -1)
    cv2.rectangle(real, (60, 175), (150, 200), (35, 35, 35), -1)
    cv2.rectangle(real, (180, 175), (270, 200), (35, 35, 35), -1)
    _bolt(real, 75, 65)
    # Leave SV=3 absent (smooth paint) on real photo

    cv2.imwrite(str(cdir / "render_cad.png"), cad)
    cv2.imwrite(str(cdir / "real_photo.png"), real)
    cv2.imwrite(str(cdir / "labels_mask.bmp"), mask)
    (cdir / "mapping.json").write_text(
        json.dumps(
            {
                "wrong_key.bmp": [
                    {"NodeId": 0, "Name": "base_plate", "StencilValue": 1},
                    {"NodeId": 1, "Name": "bolt_present", "StencilValue": 2},
                    {"NodeId": 2, "Name": "bolt_absent", "StencilValue": 3},
                    {"NodeId": 3, "Name": "hidden_back_nut", "StencilValue": 4},
                ]
            }
        ),
        encoding="utf-8",
    )

    cfg = CADVisionConfig(
        project_root=tmp_path,
        dataset_dir=ds_dir,
        outputs=OutputPaths.from_root(out_root),
    )
    res = run_batch_pipeline(cfg)
    assert res["images_processed"] == 1

    case_out = out_root / "cases" / "AssemblyA" / "real_photo"
    expected_files = [
        "original_real.png",
        "original_cad.png",
        "registered_cad_overlay.png",
        "annotated_real.png",
        "annotated_cad.png",
        "present_parts.png",
        "absent_parts.png",
        "uncertain_parts.png",
        "registration_diagnostics.png",
        "components_report.csv",
        "components_report.json",
    ]
    for fn in expected_files:
        assert (case_out / fn).is_file(), f"Missing output {fn}"

    rep_json = json.loads((case_out / "components_report.json").read_text(encoding="utf-8"))
    by_name = {c["component_name"]: c for c in rep_json["components"]}
    assert by_name["base_plate"]["classification"] == "PRESENT"
    assert by_name["bolt_present"]["classification"] == "PRESENT"
    assert by_name["bolt_absent"]["classification"] == "ABSENT"
    assert by_name["hidden_back_nut"]["classification"] == "UNCERTAIN"

    # Verify Green (PRESENT) & Red (ABSENT) & Yellow (UNCERTAIN) legend/annotations
    ann = cv2.imread(str(case_out / "annotated_real.png"))
    assert ann is not None
    assert _has_color(ann, (60, 200, 60))   # Green
    assert _has_color(ann, (50, 50, 230))   # Red
    assert _has_color(ann, (0, 215, 255))   # Yellow

    # Combined summary checks
    df_all = pd.read_csv(out_root / "summary" / "combined_components.csv")
    assert len(df_all) == 4
    html_txt = (out_root / "summary" / "CAD_Real_Inspection_Report.html").read_text(encoding="utf-8")
    assert "bolt_absent" in html_txt and "ABSENT" in html_txt
