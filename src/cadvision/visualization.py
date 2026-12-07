"""Visualization generator for all required per-image and combined CAD-to-Real outputs."""

from __future__ import annotations

import gc
import logging
from pathlib import Path

import cv2
import numpy as np

from cadvision.inspection import STATUS_COLORS_BGR, ComponentInspectionResult, ImageInspectionReport
from cadvision.mask_decoder import sanitize_component_mask
from cadvision.registration import RegistrationResult

logger = logging.getLogger(__name__)


def _overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return max(0, ix1 - ix0) * max(0, iy1 - iy0)


def _place_badge(
    hw: tuple[int, int],
    anchor: tuple[int, int, int, int],
    text: str,
    scale: float,
    thick: int,
    placed: list[tuple[int, int, int, int]],
    protected: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    h, w = hw
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    px, py = max(6, int(round(8 * scale))), max(4, int(round(5 * scale)))
    bw, bh = tw + 2 * px, th + base + 2 * py
    ax, ay, aw, ah = anchor
    mg = max(6, int(round(7 * scale)))
    sy = bh + max(4, int(round(5 * scale)))

    cands = [
        (ax, ay - bh - mg),
        (ax, ay + ah + mg),
        (ax + aw - bw, ay - bh - mg),
        (ax + aw - bw, ay + ah + mg),
        (ax + aw + mg, ay),
        (ax - bw - mg, ay),
    ]
    for k in range(2, 6):
        cands.extend([(ax, ay - bh - mg - (k - 1) * sy), (ax, ay + ah + mg + (k - 1) * sy)])

    best, best_cost = None, 10**15
    for cx, cy in cands:
        x = max(4, min(w - bw - 4, cx))
        y = max(4, min(h - bh - 4, cy))
        r = (x, y, bw, bh)
        l_hit = sum(_overlap_area(r, p) for p in placed)
        c_hit = sum(_overlap_area(r, pr) for pr in protected if pr != anchor and pr[2] * pr[3] < 120000)
        cost = l_hit * 10000 + c_hit * 50 + abs(x - ax) + abs(y - ay)
        if l_hit == 0 and c_hit == 0:
            return r
        if cost < best_cost:
            best_cost, best = cost, r
    return best if best is not None else (4, 4, bw, bh)


def _draw_legend(width: int, height: int = 56, title: str = "") -> np.ndarray:
    strip = np.full((height, width, 3), (34, 40, 49), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    sc = max(0.32, min(1.0, width / 1600.0))
    th = 2 if width >= 1400 else 1
    cx = max(8, int(width * 0.012))
    cy = height // 2
    if title and width >= 720:
        (tw, _), _ = cv2.getTextSize(title, font, sc, th)
        cv2.putText(strip, title, (cx, cy + 5), font, sc, (240, 244, 248), th, cv2.LINE_AA)
        cx += tw + max(14, int(width * 0.018))

    sw = max(12, int(min(height * 0.42, width * 0.035)))
    pad = max(8, int(width * 0.015))
    for lbl, col in [
        ("PRESENT", STATUS_COLORS_BGR["PRESENT"]),
        ("ABSENT", STATUS_COLORS_BGR["ABSENT"]),
        ("UNCERTAIN", STATUS_COLORS_BGR["UNCERTAIN"]),
        ("RELOCATION", STATUS_COLORS_BGR["RELOCATION"]),
    ]:
        short_lbl = lbl[:4] if width < 480 else lbl
        cv2.rectangle(strip, (cx, cy - sw // 2), (cx + sw, cy + sw // 2), col, -1)
        cv2.rectangle(strip, (cx, cy - sw // 2), (cx + sw, cy + sw // 2), (230, 230, 230), 1)
        cx += sw + max(4, int(width * 0.006))
        (lw, lh), _ = cv2.getTextSize(short_lbl, font, sc, th)
        cv2.putText(strip, short_lbl, (cx, cy + lh // 2), font, sc, (245, 247, 250), th, cv2.LINE_AA)
        cx += lw + pad
    return strip


def annotate_components_on_image(
    base_bgr: np.ndarray,
    report: ImageInspectionReport,
    use_cad_coords: bool = False,
    status_filter: str | None = None,
    stencil_mask: np.ndarray | None = None,
    banner_note: str | None = None,
) -> np.ndarray:
    """Render two-pass Green/Red/Yellow/Orange boxes, masks, and non-overlapping labels."""
    h, w = base_bgr.shape[:2]
    canvas = base_bgr.copy()

    def _bbox_of(c: ComponentInspectionResult) -> tuple[int, int, int, int] | None:
        return c.cad_bbox_xywh if use_cad_coords else c.expected_bbox_xywh

    visible = [
        c for c in report.components
        if _bbox_of(c) is not None and c.cad_visibility == "PRESENT_IN_CAD_MASK"
    ]
    if status_filter is not None:
        visible = [c for c in visible if c.status == status_filter]
        if not visible:
            # Dim canvas subtly and add explicit notice
            canvas = (canvas.astype(np.float32) * 0.55).astype(np.uint8)
        else:
            # Dim background slightly so filtered parts stand out sharply
            dimmed = (canvas.astype(np.float32) * 0.55).astype(np.uint8)
            for c in visible:
                bx = _bbox_of(c)
                if bx is not None:
                    x, y, bw, bh = bx
                    dimmed[y : y + bh, x : x + bw] = canvas[y : y + bh, x : x + bw]
            canvas = dimmed

    visible_sorted = sorted(visible, key=lambda c: (_bbox_of(c)[2] * _bbox_of(c)[3]) if _bbox_of(c) else 0)
    line_t = max(2, int(round(max(h, w) / 720.0)))
    f_sc = max(0.46, min(1.30, max(h, w) / 2900.0))
    f_th = max(1, int(round(f_sc * 1.8)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    if stencil_mask is not None and stencil_mask.shape[:2] == (h, w):
        overlay = canvas.copy()
        for c in visible_sorted:
            col = STATUS_COLORS_BGR[c.status]
            m = (stencil_mask == c.stencil_value).astype(np.uint8) if not use_cad_coords else sanitize_component_mask(stencil_mask, c.stencil_value)
            if int(m.sum()) == 0:
                continue
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, cnts, -1, col, max(1, line_t - 1), cv2.LINE_AA)
            if c.status in ("ABSENT", "UNCERTAIN") or status_filter is not None:
                overlay[m > 0] = col
        canvas = cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0.0)

    protected = [_bbox_of(c) for c in visible_sorted if _bbox_of(c) is not None]
    placed: list[tuple[int, int, int, int]] = []
    queue: list[tuple[tuple[int, int, int, int], tuple[int, int], str, tuple[int, int, int]]] = []

    for c in visible_sorted:
        bx = _bbox_of(c)
        if bx is None:
            continue
        x, y, bw, bh = bx
        col = STATUS_COLORS_BGR[c.status]
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), col, max(2, line_t - 1) if bw * bh >= 100000 else line_t)

        if not use_cad_coords and c.potential_relocation is not None and (status_filter in (None, "ABSENT")):
            rx, ry, rw, rh = c.potential_relocation.observed_bbox_xywh
            rcol = STATUS_COLORS_BGR["RELOCATION"]
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), rcol, line_t)
            ec = (int(round(c.potential_relocation.expected_centroid_xy[0])), int(round(c.potential_relocation.expected_centroid_xy[1])))
            oc = (int(round(c.potential_relocation.observed_centroid_xy[0])), int(round(c.potential_relocation.observed_centroid_xy[1])))
            cv2.arrowedLine(canvas, ec, oc, rcol, line_t, cv2.LINE_AA, tipLength=0.18)

        short = c.component_name.replace(" style 1 grad", "").strip()
        if len(short) > 20:
            short = short[:18] + ".."
        lbl = f"{short} [SV={c.stencil_value}] {c.status} ({c.confidence_score:.2f})"
        badge = _place_badge((h, w), bx, lbl, f_sc, f_th, placed, protected)
        placed.append(badge)
        ap = (x + bw // 2, y if badge[1] + badge[3] // 2 <= y + bh // 2 else y + bh)
        queue.append((badge, ap, lbl, col))

    for rect, ap, lbl, col in queue:
        bx, by, bw, bh = rect
        bcx, bcy = bx + bw // 2, by + bh // 2
        if abs(bcy - ap[1]) > bh // 2 + 12 or abs(bcx - ap[0]) > bw // 2 + 24:
            cv2.line(canvas, ap, (bcx, by + bh if ap[1] > bcy else by), col, max(1, f_th), cv2.LINE_AA)
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (26, 30, 36), -1)
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), col, max(1, f_th))
        (_, th), base = cv2.getTextSize(lbl, font, f_sc, f_th)
        cv2.putText(canvas, lbl, (bx + max(6, int(round(8 * f_sc))), by + (bh + th - base) // 2), font, f_sc, (248, 250, 252), f_th, cv2.LINE_AA)

    leg_h = max(48, int(round(h * 0.045)))
    legend = _draw_legend(w, leg_h, title=banner_note or f"{report.case_id}/{report.input_image}")
    return np.vstack([canvas, legend])


def _save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])


def export_per_image_visuals(
    report: ImageInspectionReport,
    reg_result: RegistrationResult,
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    cad_warped: np.ndarray | None,
    mask_warped: np.ndarray | None,
    cad_stencil_2d: np.ndarray,
    out_dir: Path,
) -> dict[str, Path]:
    """Generate all 9 required per-image PNG deliverables under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Original real & 2. Original CAD
    p_orig_real = out_dir / "original_real.png"
    p_orig_cad = out_dir / "original_cad.png"
    _save_png(p_orig_real, real_bgr)
    _save_png(p_orig_cad, cad_bgr)
    paths["original_real"] = p_orig_real
    paths["original_cad"] = p_orig_cad

    # 3. Registered CAD-to-real overlay
    p_reg_ov = out_dir / "registered_cad_overlay.png"
    if cad_warped is not None:
        blend = cv2.addWeighted(real_bgr, 0.58, cad_warped, 0.42, 0.0)
        _save_png(p_reg_ov, blend)
        del blend
    else:
        notice = real_bgr.copy()
        cv2.putText(notice, f"REGISTRATION FAILED ({reg_result.failure_reason or 'error'})", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (50, 50, 230), 3, cv2.LINE_AA)
        _save_png(p_reg_ov, notice)
        del notice
    paths["registered_cad_overlay"] = p_reg_ov

    # 4. Part-wise annotated real & 5. Part-wise annotated CAD
    p_ann_real = out_dir / "annotated_real.png"
    p_ann_cad = out_dir / "annotated_cad.png"
    ann_real = annotate_components_on_image(real_bgr, report, use_cad_coords=False, stencil_mask=mask_warped)
    ann_cad = annotate_components_on_image(
        cad_bgr, report, use_cad_coords=True, stencil_mask=cad_stencil_2d,
        banner_note=f"CAD Ref ({report.case_id}/{report.cad_image})",
    )
    _save_png(p_ann_real, ann_real)
    _save_png(p_ann_cad, ann_cad)
    paths["annotated_real"] = p_ann_real
    paths["annotated_cad"] = p_ann_cad

    # Compact downsampled thumbnail returned for combined comparison sheet via attribute or separate save
    del ann_cad

    # 6. Present, 7. Absent, 8. Uncertain separate visualizations
    p_pres = out_dir / "present_parts.png"
    p_abs = out_dir / "absent_parts.png"
    p_unc = out_dir / "uncertain_parts.png"

    im_pres = annotate_components_on_image(real_bgr, report, status_filter="PRESENT", stencil_mask=mask_warped, banner_note=f"PRESENT ONLY ({report.counts['PRESENT']}/{report.counts['total']})")
    im_abs = annotate_components_on_image(real_bgr, report, status_filter="ABSENT", stencil_mask=mask_warped, banner_note=f"ABSENT ONLY ({report.counts['ABSENT']}/{report.counts['total']})")
    vis_unc = sum(1 for c in report.components if c.status == "UNCERTAIN" and c.expected_bbox_xywh is not None)
    occl_unc = sum(1 for c in report.components if c.status == "UNCERTAIN" and c.reason_code == "NOT_VISIBLE_IN_CAD_VIEW")
    im_unc = annotate_components_on_image(
        real_bgr, report, status_filter="UNCERTAIN", stencil_mask=mask_warped,
        banner_note=f"UNCERTAIN (Total={report.counts['UNCERTAIN']}: Vis={vis_unc}, CAD-Occl={occl_unc})",
    )
    _save_png(p_pres, im_pres)
    _save_png(p_abs, im_abs)
    _save_png(p_unc, im_unc)
    paths["present_parts"] = p_pres
    paths["absent_parts"] = p_abs
    paths["uncertain_parts"] = p_unc
    del ann_real, im_pres, im_abs, im_unc

    # 9. Registration diagnostics
    p_diag = out_dir / "registration_diagnostics.png"
    if reg_result.diagnostics_canvas_bgr is not None:
        _save_png(p_diag, reg_result.diagnostics_canvas_bgr)
    else:
        blank_diag = np.full((360, 720, 3), 240, dtype=np.uint8)
        cv2.putText(blank_diag, f"Registration {reg_result.status}: {reg_result.failure_reason or ''}", (24, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 230), 2, cv2.LINE_AA)
        _save_png(p_diag, blank_diag)
    paths["registration_diagnostics"] = p_diag

    gc.collect()
    return paths


def build_combined_comparison_sheet(
    items: list[tuple[ImageInspectionReport, Path]],
    out_path: Path,
) -> Path:
    """Create one combined comparison grid across all processed real photographs."""
    cw, ch = 580, 450
    gap = 18
    cols = 3
    rows = max(1, int(np.ceil(max(1, len(items)) / float(cols))))
    font = cv2.FONT_HERSHEY_SIMPLEX
    cards: list[np.ndarray] = []

    for rep, ann_path in items:
        card = np.full((ch, cw, 3), 255, dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (cw, 50), (44, 52, 64), -1)
        cv2.putText(card, f"{rep.case_id} / {rep.input_image}", (12, 22), font, 0.58, (245, 247, 250), 2, cv2.LINE_AA)
        cv2.putText(card, f"Reg: {rep.registration_status} (conf={rep.registration_confidence:.3f})", (12, 42), font, 0.44, (200, 210, 220), 1, cv2.LINE_AA)

        im = cv2.imread(str(ann_path))
        img_h = ch - 50 - 52
        if im is not None:
            sc = min(cw / im.shape[1], img_h / im.shape[0])
            rz = cv2.resize(im, (max(1, int(round(im.shape[1] * sc))), max(1, int(round(im.shape[0] * sc)))), interpolation=cv2.INTER_AREA)
            oy = 50 + (img_h - rz.shape[0]) // 2
            ox = (cw - rz.shape[1]) // 2
            card[oy : oy + rz.shape[0], ox : ox + rz.shape[1]] = rz

        fy = ch - 52
        cv2.rectangle(card, (0, fy), (cw, ch), (246, 248, 251), -1)
        vis_u = sum(1 for c in rep.components if c.status == "UNCERTAIN" and c.reason_code != "NOT_VISIBLE_IN_CAD_VIEW")
        c_line = f"Total:{rep.counts['total']}  PRESENT:{rep.counts['PRESENT']}  ABSENT:{rep.counts['ABSENT']}  UNCERTAIN:{rep.counts['UNCERTAIN']} (Vis:{vis_u})"
        cv2.putText(card, c_line, (10, fy + 20), font, 0.42, (30, 35, 42), 1, cv2.LINE_AA)
        flags = [f"SV{c.stencil_value}:{c.status[0]}" for c in rep.components if c.reason_code != "NOT_VISIBLE_IN_CAD_VIEW" and c.status != "PRESENT"]
        f_line = "Flags: " + (", ".join(flags[:5]) if flags else "All CAD-visible parts PRESENT")
        f_col = STATUS_COLORS_BGR["ABSENT"] if rep.counts["ABSENT"] > 0 else ((0, 150, 200) if vis_u > 0 else STATUS_COLORS_BGR["PRESENT"])
        cv2.putText(card, f_line, (10, fy + 41), font, 0.42, f_col, 1, cv2.LINE_AA)
        cv2.rectangle(card, (0, 0), (cw - 1, ch - 1), (205, 210, 218), 2)
        cards.append(card)

    while len(cards) < rows * cols:
        sum_card = np.full((ch, cw, 3), 255, dtype=np.uint8)
        cv2.rectangle(sum_card, (0, 0), (cw, 50), (44, 52, 64), -1)
        cv2.putText(sum_card, "Batch Inspection Summary", (14, 32), font, 0.62, (245, 247, 250), 2, cv2.LINE_AA)
        lines = [
            f"Real Images Inspected: {len(items)}",
            f"Total Component Records: {sum(r.counts['total'] for r, _ in items)}",
            f"Total PRESENT: {sum(r.counts['PRESENT'] for r, _ in items)}",
            f"Total ABSENT: {sum(r.counts['ABSENT'] for r, _ in items)}",
            f"Total UNCERTAIN: {sum(r.counts['UNCERTAIN'] for r, _ in items)}",
            "Generated dynamically from batch inspection.",
        ]
        for idx, ln in enumerate(lines):
            cv2.putText(sum_card, ln, (18, 95 + idx * 36), font, 0.50, (30, 35, 42), 1, cv2.LINE_AA)
        cv2.rectangle(sum_card, (0, 0), (cw - 1, ch - 1), (205, 210, 218), 2)
        cards.append(sum_card)

    gw = cols * cw + (cols + 1) * gap
    gh = rows * ch + (rows + 1) * gap
    hdr_h, leg_h = 60, 48
    sheet = np.full((hdr_h + gh + leg_h, gw, 3), (242, 244, 247), dtype=np.uint8)
    cv2.rectangle(sheet, (0, 0), (gw, hdr_h), (34, 40, 49), -1)
    cv2.putText(sheet, "CADVision Batch Inspection Comparison Across All Test Inputs", (20, 39), font, 0.80, (245, 247, 250), 2, cv2.LINE_AA)
    for idx, cd in enumerate(cards):
        r, c = idx // cols, idx % cols
        y0, x0 = hdr_h + gap + r * (ch + gap), gap + c * (cw + gap)
        sheet[y0 : y0 + ch, x0 : x0 + cw] = cd
    sheet[-leg_h:, :] = _draw_legend(gw, leg_h, title="Legend:")
    _save_png(out_path, sheet)
    return out_path
