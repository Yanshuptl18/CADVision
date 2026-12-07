"""Dynamic per-image and combined batch reporting (JSON, CSV, HTML) with zero hardcoded results."""

from __future__ import annotations

import html
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from cadvision.inspection import ImageInspectionReport
from cadvision.registration import RegistrationResult


def _relpath_posix(target: Path, base_dir: Path) -> str:
    try:
        return Path(os.path.relpath(str(target.resolve()), start=str(base_dir.resolve()))).as_posix()
    except ValueError:
        return target.resolve().as_posix()


def export_per_image_reports(
    report: ImageInspectionReport,
    reg_result: RegistrationResult,
    image_paths: dict[str, Path],
    case_warnings: list[str],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write component-level JSON and CSV reports for a single real image under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()

    comp_dicts: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for c in report.components:
        reloc_dict = asdict(c.potential_relocation) if c.potential_relocation is not None else None
        comp_dicts.append(
            {
                "case_id": c.case_id,
                "input_image": c.input_image,
                "component_name": c.component_name,
                "node_id": c.node_id,
                "stencil_value": c.stencil_value,
                "cad_visibility": c.cad_visibility,
                "classification": c.status,
                "confidence_score": c.confidence_score,
                "reason_code": c.reason_code,
                "reason_detail": c.reason_detail,
                "cad_bbox_xywh_px": list(c.cad_bbox_xywh) if c.cad_bbox_xywh else None,
                "expected_bbox_xywh_px": list(c.expected_bbox_xywh) if c.expected_bbox_xywh else None,
                "observed_bbox_xywh_px": list(c.observed_bbox_xywh) if c.observed_bbox_xywh else None,
                "expected_centroid_xy_px": list(c.expected_centroid_xy) if c.expected_centroid_xy else None,
                "observed_centroid_xy_px": list(c.observed_centroid_xy) if c.observed_centroid_xy else None,
                "evidence_scores": asdict(c.evidence_scores),
                "potential_relocation": reloc_dict,
            }
        )
        rows.append(
            {
                "case_id": c.case_id,
                "input_image": c.input_image,
                "component_name": c.component_name,
                "node_id": c.node_id,
                "stencil_value": c.stencil_value,
                "cad_visibility": c.cad_visibility,
                "classification": c.status,
                "confidence_score": c.confidence_score,
                "reason_code": c.reason_code,
                "reason_detail": c.reason_detail,
                "expected_bbox_xywh_px": json.dumps(list(c.expected_bbox_xywh)) if c.expected_bbox_xywh else "",
                "observed_bbox_xywh_px": json.dumps(list(c.observed_bbox_xywh)) if c.observed_bbox_xywh else "",
                "registration_status": c.registration_status,
                "registration_confidence": c.registration_confidence,
                "relocation_displacement_px": c.potential_relocation.displacement_px if c.potential_relocation else None,
            }
        )

    cad_vis_cnt = sum(1 for c in report.components if c.cad_visibility == "PRESENT_IN_CAD_MASK")
    cad_occl_cnt = report.counts["total"] - cad_vis_cnt

    json_payload = {
        "schema_version": "1.0.0",
        "generated_at_utc": ts,
        "case_id": report.case_id,
        "input_image": report.input_image,
        "cad_image": report.cad_image,
        "counts": {
            "total": report.counts["total"],
            "cad_visible": cad_vis_cnt,
            "cad_occluded": cad_occl_cnt,
            "PRESENT": report.counts["PRESENT"],
            "ABSENT": report.counts["ABSENT"],
            "UNCERTAIN": report.counts["UNCERTAIN"],
            "visible_UNCERTAIN": sum(
                1 for c in report.components if c.status == "UNCERTAIN" and c.cad_visibility == "PRESENT_IN_CAD_MASK"
            ),
            "relocations_flagged": report.counts["relocations_flagged"],
        },
        "registration": {
            "status": reg_result.status,
            "confidence_score": reg_result.confidence_score,
            "selected_method": reg_result.selected_method,
            "transform_type": reg_result.transform_type,
            "cad_size_wh": list(reg_result.cad_size_wh),
            "real_size_wh": list(reg_result.real_size_wh),
            "baseline_grad_corr": reg_result.baseline_grad_corr,
            "post_grad_corr": reg_result.post_grad_corr,
            "ecc_score": reg_result.ecc_score,
            "edge_alignment_score": reg_result.edge_alignment_score,
            "init_source": reg_result.init_source,
            "failure_reason": reg_result.failure_reason,
            "runtime_sec": reg_result.runtime_sec,
            "feature_matches": [asdict(fm) for fm in reg_result.feature_matches],
            "notes": reg_result.notes,
        },
        "visualizations": {k: _relpath_posix(v, out_dir) for k, v in image_paths.items()},
        "warnings": case_warnings,
        "components": comp_dicts,
    }

    p_json = out_dir / "components_report.json"
    p_csv = out_dir / "components_report.csv"
    p_json.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(p_csv, index=False, encoding="utf-8")
    return p_json, p_csv


def _dynamic_image_highlights(report: ImageInspectionReport) -> list[str]:
    """Generate dynamic findings strictly from computed ImageInspectionReport verdicts."""
    if report.registration_status == "FAILED":
        return [f"Registration failed ({report.registration_failure_reason or 'error'}); all parts routed to UNCERTAIN."]
    flagged = [
        c for c in report.components
        if c.cad_visibility == "PRESENT_IN_CAD_MASK" and (c.status != "PRESENT" or c.potential_relocation is not None)
    ]
    if not flagged:
        return [f"All {sum(1 for c in report.components if c.cad_visibility == 'PRESENT_IN_CAD_MASK')} CAD-visible parts classified PRESENT."]
    return [
        f"SV={c.stencil_value} ({c.component_name}): {c.status} (conf={c.confidence_score:.3f}, {c.reason_code})"
        for c in flagged
    ]


def export_combined_summary(
    per_image_records: list[dict[str, Any]],
    sheet_path: Path | None,
    summary_dir: Path,
) -> dict[str, Path]:
    """Generate consolidated dynamic JSON, CSVs, and responsive HTML across all processed images."""
    summary_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()

    all_comp_rows: list[dict[str, Any]] = []
    img_sum_rows: list[dict[str, Any]] = []
    dynamic_findings: list[dict[str, Any]] = []

    tot_records = 0
    tot_vis = 0
    tot_occl = 0
    tot_pres = 0
    tot_abs = 0
    tot_unc = 0
    tot_vis_unc = 0

    for rec in per_image_records:
        rep: ImageInspectionReport = rec["report"]
        reg: RegistrationResult = rec["registration"]
        p_json: Path = rec["json_path"]
        vis_paths: dict[str, Path] = rec["visual_paths"]

        cad_vis = sum(1 for c in rep.components if c.cad_visibility == "PRESENT_IN_CAD_MASK")
        cad_occl = rep.counts["total"] - cad_vis
        vis_unc = sum(1 for c in rep.components if c.status == "UNCERTAIN" and c.cad_visibility == "PRESENT_IN_CAD_MASK")

        tot_records += rep.counts["total"]
        tot_vis += cad_vis
        tot_occl += cad_occl
        tot_pres += rep.counts["PRESENT"]
        tot_abs += rep.counts["ABSENT"]
        tot_unc += rep.counts["UNCERTAIN"]
        tot_vis_unc += vis_unc

        highlights = _dynamic_image_highlights(rep)
        dynamic_findings.append({"case_id": rep.case_id, "input_image": rep.input_image, "highlights": highlights})

        img_sum_rows.append(
            {
                "case_id": rep.case_id,
                "input_image": rep.input_image,
                "cad_image": rep.cad_image,
                "total_components": rep.counts["total"],
                "cad_visible": cad_vis,
                "cad_occluded": cad_occl,
                "PRESENT": rep.counts["PRESENT"],
                "ABSENT": rep.counts["ABSENT"],
                "UNCERTAIN": rep.counts["UNCERTAIN"],
                "visible_UNCERTAIN": vis_unc,
                "registration_status": reg.status,
                "registration_confidence": reg.confidence_score,
                "registration_method": reg.selected_method,
                "report_json": _relpath_posix(p_json, summary_dir),
            }
        )

        for c in rep.components:
            all_comp_rows.append(
                {
                    "case_id": c.case_id,
                    "input_image": c.input_image,
                    "component_name": c.component_name,
                    "node_id": c.node_id,
                    "stencil_value": c.stencil_value,
                    "cad_visibility": c.cad_visibility,
                    "classification": c.status,
                    "confidence_score": c.confidence_score,
                    "reason_code": c.reason_code,
                    "reason_detail": c.reason_detail,
                    "expected_bbox_xywh_px": json.dumps(list(c.expected_bbox_xywh)) if c.expected_bbox_xywh else "",
                    "observed_bbox_xywh_px": json.dumps(list(c.observed_bbox_xywh)) if c.observed_bbox_xywh else "",
                    "registration_status": c.registration_status,
                    "registration_confidence": c.registration_confidence,
                    "annotated_real_path": _relpath_posix(vis_paths["annotated_real"], summary_dir),
                }
            )

    summary_payload = {
        "schema_version": "1.0.0",
        "generated_at_utc": ts,
        "confidence_note": "Heuristic normalized evidence score in [0, 1]; not calibrated statistical probability.",
        "images_processed": len(per_image_records),
        "aggregate_counts": {
            "total_component_records": tot_records,
            "cad_visible": tot_vis,
            "cad_occluded": tot_occl,
            "PRESENT": tot_pres,
            "ABSENT": tot_abs,
            "UNCERTAIN": tot_unc,
            "visible_UNCERTAIN": tot_vis_unc,
        },
        "images": img_sum_rows,
        "dynamic_findings": dynamic_findings,
        "limitations": [
            "Missing CAD stencil labels indicate CAD-view occlusion/framing (UNCERTAIN), never proof of physical absence.",
            "No independent human ground-truth labels exist in the raw dataset; precision/recall cannot be claimed yet.",
            "Single uncalibrated 2D photos do not provide camera intrinsics or physical millimeter scale tolerances.",
            "Global 2D transformation aligns dominant planar surfaces while residual 3D depth parallax is handled via ±16 px local ROI matching.",
        ],
    }

    p_sum_json = summary_dir / "combined_summary.json"
    p_all_csv = summary_dir / "combined_components.csv"
    p_img_csv = summary_dir / "combined_images_summary.csv"
    p_html = summary_dir / "CAD_Real_Inspection_Report.html"

    p_sum_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    pd.DataFrame(all_comp_rows).to_csv(p_all_csv, index=False, encoding="utf-8")
    pd.DataFrame(img_sum_rows).to_csv(p_img_csv, index=False, encoding="utf-8")

    # Build responsive HTML dynamically from computed records
    cards_html = []
    for rec in per_image_records:
        rep = rec["report"]
        reg = rec["registration"]
        vp = rec["visual_paths"]
        ann_rel = _relpath_posix(vp["annotated_real"], summary_dir)
        ov_rel = _relpath_posix(vp["registered_cad_overlay"], summary_dir)
        abs_rel = _relpath_posix(vp["absent_parts"], summary_dir)
        unc_rel = _relpath_posix(vp["uncertain_parts"], summary_dir)
        diag_rel = _relpath_posix(vp["registration_diagnostics"], summary_dir)
        cad_rel = _relpath_posix(vp["annotated_cad"], summary_dir)
        pres_rel = _relpath_posix(vp["present_parts"], summary_dir)

        hl_html = "".join(f"<li>{html.escape(h)}</li>" for h in _dynamic_image_highlights(rep))
        cards_html.append(
            f"""
            <article class="card">
              <div class="card-head">
                <div>
                  <h3>{html.escape(rep.case_id)} &mdash; {html.escape(rep.input_image)}</h3>
                  <p class="muted">CAD: <code>{html.escape(rep.cad_image)}</code> | Reg: <strong>{html.escape(reg.status)}</strong> (conf={reg.confidence_score:.3f}, {html.escape(reg.selected_method)})</p>
                </div>
                <div class="pills">
                  <span class="pill p">PRESENT: {rep.counts['PRESENT']}</span>
                  <span class="pill a">ABSENT: {rep.counts['ABSENT']}</span>
                  <span class="pill u">UNCERTAIN: {rep.counts['UNCERTAIN']}</span>
                </div>
              </div>
              <div class="grid2">
                <div><a href="{html.escape(ann_rel)}" target="_blank"><img src="{html.escape(ann_rel)}" alt="Annotated Real" loading="lazy" /></a><div class="cap">Annotated Real (click for full-res)</div></div>
                <div><a href="{html.escape(ov_rel)}" target="_blank"><img src="{html.escape(ov_rel)}" alt="CAD Overlay" loading="lazy" /></a><div class="cap">Registered CAD-to-Real Overlay</div></div>
              </div>
              <div class="links">
                <a href="{html.escape(cad_rel)}" target="_blank">Annotated CAD</a> |
                <a href="{html.escape(pres_rel)}" target="_blank">Present Only</a> |
                <a href="{html.escape(abs_rel)}" target="_blank">Absent Only</a> |
                <a href="{html.escape(unc_rel)}" target="_blank">Uncertain Only</a> |
                <a href="{html.escape(diag_rel)}" target="_blank">Registration Diagnostics</a> |
                <a href="{html.escape(_relpath_posix(rec['json_path'], summary_dir))}" target="_blank">JSON</a> |
                <a href="{html.escape(_relpath_posix(rec['csv_path'], summary_dir))}" target="_blank">CSV</a>
              </div>
              <ul>{hl_html}</ul>
            </article>
            """
        )

    rows_html = []
    for row in all_comp_rows:
        st_cls = row["classification"].lower()
        rows_html.append(
            f"""<tr data-case="{html.escape(row['case_id'])}" data-status="{html.escape(row['classification'])}">
              <td>{html.escape(row['case_id'])}</td><td><code>{html.escape(row['input_image'])}</code></td>
              <td>{html.escape(row['component_name'])}</td><td>{row['stencil_value']}</td>
              <td><span class="badge {st_cls}">{html.escape(row['classification'])}</span></td>
              <td>{row['confidence_score']:.4f}</td>
              <td><code>{html.escape(row['reason_code'])}</code><div class="sm">{html.escape(row['reason_detail'])}</div></td>
            </tr>"""
        )

    sheet_tag = (
        f'<a href="{html.escape(_relpath_posix(sheet_path, summary_dir))}" target="_blank"><img class="sheet" src="{html.escape(_relpath_posix(sheet_path, summary_dir))}" alt="Batch Comparison" /></a>'
        if sheet_path is not None and sheet_path.is_file()
        else ""
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CADVision Automated Batch Inspection Report</title>
<style>
  body {{ margin:0; font-family:-apple-system,Segoe UI,Roboto,sans-serif; background:#f4f6f9; color:#1f242b; line-height:1.45; }}
  header {{ background:#1f2937; color:#f8fafc; padding:1.2rem 2rem; border-bottom:4px solid #2563eb; }}
  main {{ max-width:1360px; margin:1.2rem auto; padding:0 1rem 3rem; display:flex; flex-direction:column; gap:1.2rem; }}
  section {{ background:#fff; border:1px solid #dce2ea; border-radius:10px; padding:1.2rem 1.4rem; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:.8rem; margin:.8rem 0; }}
  .kpi {{ background:#f8fafc; border:1px solid #dce2ea; border-radius:8px; padding:.7rem; }}
  .kpi .v {{ font-size:1.5rem; font-weight:700; }}
  .card {{ border:1px solid #dce2ea; border-radius:8px; padding:1rem; margin-bottom:1rem; background:#fcfcfd; }}
  .card-head {{ display:flex; justify-content:space-between; flex-wrap:wrap; gap:.6rem; margin-bottom:.7rem; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:.8rem; }}
  img {{ width:100%; border-radius:6px; border:1px solid #dce2ea; }}
  .cap {{ font-size:.78rem; color:#5b6572; margin-top:.25rem; }}
  .links {{ margin:.6rem 0; font-size:.85rem; }}
  .pills {{ display:flex; gap:.4rem; flex-wrap:wrap; }}
  .pill {{ padding:.2rem .6rem; border-radius:999px; font-size:.78rem; font-weight:700; }}
  .pill.p,.badge.present {{ background:#e8f7ec; color:#1d6f2d; }}
  .pill.a,.badge.absent {{ background:#fdecec; color:#b42323; }}
  .pill.u,.badge.uncertain {{ background:#fff7db; color:#8c6600; }}
  .badge {{ padding:.15rem .45rem; border-radius:4px; font-size:.75rem; font-weight:700; }}
  .tbl-wrap {{ max-height:560px; overflow:auto; border:1px solid #dce2ea; border-radius:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:.83rem; }}
  th,td {{ padding:.45rem .6rem; border-bottom:1px solid #e2e8f0; text-align:left; vertical-align:top; }}
  th {{ position:sticky; top:0; background:#f1f5f9; }}
  .sm {{ font-size:.74rem; color:#5b6572; }}
  .muted {{ color:#5b6572; font-size:.84rem; margin:.2rem 0; }}
</style>
</head>
<body>
<header><h1>CADVision &mdash; Automated CAD-to-Real Inspection Report</h1><p>Generated: {html.escape(ts)}</p></header>
<main>
<section>
  <h2>Batch Executive Summary</h2>
  <div class="kpis">
    <div class="kpi"><div class="v">{len(per_image_records)}</div><div>Real Images</div></div>
    <div class="kpi"><div class="v">{tot_records}</div><div>Total Components</div></div>
    <div class="kpi"><div class="v">{tot_vis} / {tot_occl}</div><div>CAD Visible / Occluded</div></div>
    <div class="kpi"><div class="v" style="color:#2e9e44">{tot_pres}</div><div>PRESENT</div></div>
    <div class="kpi"><div class="v" style="color:#d93838">{tot_abs}</div><div>ABSENT</div></div>
    <div class="kpi"><div class="v" style="color:#c48f00">{tot_unc}</div><div>UNCERTAIN (Vis:{tot_vis_unc})</div></div>
  </div>
  {sheet_tag}
</section>
<section><h2>Per-Image Inspection Deliverables</h2>{"".join(cards_html)}</section>
<section>
  <h2>All Component Decisions ({tot_records} records)</h2>
  <div style="margin-bottom:.6rem;">
    Filter Status:
    <select id="fs" onchange="filterTbl()"><option value="">All</option><option>PRESENT</option><option>ABSENT</option><option>UNCERTAIN</option></select>
    Filter Case:
    <select id="fc" onchange="filterTbl()"><option value="">All</option>{"".join(f"<option>{html.escape(c)}</option>" for c in sorted({r['case_id'] for r in all_comp_rows}))}</select>
  </div>
  <div class="tbl-wrap"><table id="tbl"><thead><tr><th>Case</th><th>Image</th><th>Component</th><th>SV</th><th>Status</th><th>Conf</th><th>Reason</th></tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>
</section>
</main>
<script>
function filterTbl(){{
  var s=document.getElementById('fs').value, c=document.getElementById('fc').value;
  document.querySelectorAll('#tbl tbody tr').forEach(function(r){{
    r.style.display=((!s||r.dataset.status===s)&&(!c||r.dataset.case===c))?'':'none';
  }});
}}
</script>
</body>
</html>
"""
    p_html.write_text(html_doc, encoding="utf-8")

    return {
        "combined_summary_json": p_sum_json,
        "combined_components_csv": p_all_csv,
        "combined_images_summary_csv": p_img_csv,
        "html_report": p_html,
    }
