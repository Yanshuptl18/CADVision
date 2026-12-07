"""End-to-end automated batch pipeline runner across all discovered inspection cases."""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Any

from cadvision.config import CADVisionConfig, get_default_config
from cadvision.data_loader import discover_case_directories, load_image_safe, resolve_case
from cadvision.inspection import inspect_image
from cadvision.mask_decoder import build_component_inventory, decode_mask, export_component_masks
from cadvision.preprocessing import handle_alpha_channel
from cadvision.reporting import export_combined_summary, export_per_image_reports
from cadvision.visualization import build_combined_comparison_sheet, export_per_image_visuals

logger = logging.getLogger(__name__)


def run_batch_pipeline(config: CADVisionConfig | None = None) -> dict[str, Any]:
    """Discover all cases under ``config.dataset_dir`` and run the full inspection pipeline."""
    t_total = time.perf_counter()
    cfg = config or get_default_config()
    cfg.validate_paths(require_dataset=True)
    cfg.ensure_runtime_directories()

    case_dirs = discover_case_directories(cfg.dataset_dir, config=cfg)
    per_image_records: list[dict[str, Any]] = []
    sheet_items: list[tuple[Any, Path]] = []

    for cdir in case_dirs:
        cpaths = resolve_case(cdir, dataset_root=cfg.dataset_dir, config=cfg)
        logger.info("Processing case '%s' (%d real images)", cpaths.case_id, len(cpaths.real_paths))

        m_raw, _ = load_image_safe(cpaths.mask_path, role="mask")
        decoded = decode_mask(m_raw, cpaths.components, channel_order="AUTO")
        inventory = build_component_inventory(cpaths.case_id, decoded, cpaths.components, config=cfg)
        stencil_2d = decoded.stencil_map
        export_component_masks(stencil_2d, inventory, cfg.outputs.masks / cpaths.case_id)
        del m_raw, decoded
        gc.collect()

        cad_raw, _ = load_image_safe(cpaths.cad_path, role="cad")
        cad_bgr, _ = handle_alpha_channel(cad_raw)
        del cad_raw
        gc.collect()

        for rp in cpaths.real_paths:
            real_raw, _ = load_image_safe(rp, role="real")
            real_bgr, _ = handle_alpha_channel(real_raw)
            del real_raw
            gc.collect()

            rep, reg_res, cad_w, mask_w = inspect_image(
                case_id=cpaths.case_id,
                cad_bgr_or_bgra=cad_bgr,
                real_bgr_or_bgra=real_bgr,
                cad_stencil_mask=stencil_2d,
                components=cpaths.components,
                inventory=inventory,
                reg_result=None,
                cad_filename=cpaths.cad_path.name,
                real_filename=rp.name,
                config=cfg,
            )

            img_out_dir = cfg.outputs.cases / cpaths.case_id / rp.stem
            vis_paths = export_per_image_visuals(
                report=rep,
                reg_result=reg_res,
                cad_bgr=cad_bgr,
                real_bgr=real_bgr,
                cad_warped=cad_w,
                mask_warped=mask_w,
                cad_stencil_2d=stencil_2d,
                out_dir=img_out_dir,
            )
            p_json, p_csv = export_per_image_reports(
                report=rep,
                reg_result=reg_res,
                image_paths=vis_paths,
                case_warnings=cpaths.warnings,
                out_dir=img_out_dir,
            )

            per_image_records.append(
                {
                    "report": rep,
                    "registration": reg_res,
                    "visual_paths": vis_paths,
                    "json_path": p_json,
                    "csv_path": p_csv,
                }
            )
            sheet_items.append((rep, vis_paths["annotated_real"]))

            del real_bgr, cad_w, mask_w
            gc.collect()

        del cad_bgr, stencil_2d
        gc.collect()

    sheet_path = build_combined_comparison_sheet(sheet_items, cfg.outputs.summary / "combined_comparison_sheet.png")
    summary_paths = export_combined_summary(per_image_records, sheet_path, cfg.outputs.summary)
    elapsed = round(time.perf_counter() - t_total, 2)
    logger.info("Batch pipeline finished across %d real images in %.2fs.", len(per_image_records), elapsed)

    return {
        "images_processed": len(per_image_records),
        "runtime_sec": elapsed,
        "summary_paths": {k: str(v) for k, v in summary_paths.items()},
        "comparison_sheet": str(sheet_path),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_batch_pipeline()
