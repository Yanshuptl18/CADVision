"""Segmentation mask decoding, per-component extraction, and CAD visibility audit."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from cadvision.config import CADVisionConfig, get_default_config
from cadvision.data_loader import ComponentSpec

logger = logging.getLogger(__name__)

VisibilityAssessment = Literal[
    "PRESENT_IN_CAD_MASK",
    "FRAGMENTED_OR_EDGE_ONLY",
    "ABSENT_IN_CAD_MASK",
    "UNCERTAIN_SMALL_REGION",
]


class MaskDecodingError(Exception):
    """Raised when mask encoding, dtype, channels, or stencil IDs fail validation."""


@dataclass(frozen=True)
class DecodedMask:
    """2D uint8 stencil ID map and channel integrity diagnostics."""

    stencil_map: np.ndarray
    source_shape: tuple[int, ...]
    stencil_channel_index: int
    channel_convention: str
    unique_values: tuple[int, ...]
    unknown_values: tuple[int, ...]
    missing_json_values: tuple[int, ...]
    channel_max_values: tuple[int, ...]


@dataclass(frozen=True)
class ComponentInventoryEntry:
    """Geometry and CAD visibility status for one JSON component."""

    case_id: str
    component_name: str
    node_id: int
    stencil_value: int
    raw_pixel_count: int
    eroded_3x3_pixel_count: int
    largest_eroded_cc_area: int
    bounding_box_xywh: tuple[int, int, int, int] | None
    centroid_xy: tuple[float, float] | None
    visibility_assessment: VisibilityAssessment
    notes: str


def decode_mask(
    mask_raw: np.ndarray,
    components: list[ComponentSpec],
    channel_order: Literal["AUTO", "BGR", "RGB"] = "AUTO",
    background_value: int = 0,
) -> DecodedMask:
    """Validate and decode a segmentation mask into 2D integer StencilValues."""
    if mask_raw is None or mask_raw.size == 0:
        raise MaskDecodingError("Segmentation mask is empty.")
    if mask_raw.dtype != np.uint8:
        raise MaskDecodingError(f"Expected uint8 mask, got {mask_raw.dtype}.")

    if mask_raw.ndim == 2:
        stencil_map = mask_raw.copy()
        st_idx = 0
        ch_max = (int(mask_raw.max()),)
        conv = "GRAY"
    elif mask_raw.ndim == 3 and mask_raw.shape[2] in (3, 4):
        ch_max = tuple(int(mask_raw[:, :, c].max()) for c in range(3))
        if channel_order == "BGR":
            if ch_max[0] != 0 or ch_max[1] != 0:
                raise MaskDecodingError(f"Expected B=0, G=0 in BGR mask; got ch_max={ch_max}.")
            st_idx = 2
            conv = "BGR_RED_CHANNEL"
        elif channel_order == "RGB":
            if ch_max[1] != 0 or ch_max[2] != 0:
                raise MaskDecodingError(f"Expected G=0, B=0 in RGB mask; got ch_max={ch_max}.")
            st_idx = 0
            conv = "RGB_RED_CHANNEL"
        else:
            # AUTO: determine which single non-zero RGB/BGR channel carries stencil values
            non_zero_chs = [i for i, mx in enumerate(ch_max) if mx > 0]
            if not non_zero_chs:
                raise MaskDecodingError("Mask contains zero non-background pixels across all channels.")
            if len(non_zero_chs) != 1:
                raise MaskDecodingError(
                    f"Ambiguous multi-channel non-zero values in mask (ch_max={ch_max}); expected single stencil channel."
                )
            st_idx = non_zero_chs[0]
            conv = {2: "BGR_RED_CHANNEL", 0: "RGB_RED_CHANNEL", 1: "GREEN_CHANNEL"}[st_idx]
        stencil_map = mask_raw[:, :, st_idx].copy()
    else:
        raise MaskDecodingError(f"Unsupported mask shape {mask_raw.shape}.")

    unique_vals = tuple(int(v) for v in np.unique(stencil_map))
    if not any(v != background_value for v in unique_vals):
        raise MaskDecodingError("Mask contains only background pixels.")

    expected = {c.stencil_value for c in components}
    fg_vals = {v for v in unique_vals if v != background_value}
    unknown = tuple(sorted(fg_vals - expected))
    missing = tuple(sorted(expected - fg_vals))

    return DecodedMask(
        stencil_map=stencil_map,
        source_shape=tuple(mask_raw.shape),
        stencil_channel_index=st_idx,
        channel_convention=conv,
        unique_values=unique_vals,
        unknown_values=unknown,
        missing_json_values=missing,
        channel_max_values=ch_max,
    )


def sanitize_component_mask(
    stencil_map: np.ndarray,
    stencil_value: int,
    config: CADVisionConfig | None = None,
) -> np.ndarray:
    """Extract binary mask for ``stencil_value`` stripped of 1-px anti-aliasing speckles."""
    cfg = config or get_default_config()
    raw = (stencil_map == stencil_value).astype(np.uint8)
    if int(raw.sum()) == 0:
        return raw

    k = cfg.mask_erosion_kernel_size
    kernel = np.ones((k, k), dtype=np.uint8)
    eroded = cv2.erode(raw, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(eroded, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(raw)

    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = [idx + 1 for idx, a in enumerate(areas) if int(a) >= cfg.min_interior_cc_area_px]
    if not keep_ids:
        return np.zeros_like(raw)

    clean_er = np.isin(labels, keep_ids).astype(np.uint8)
    return (cv2.dilate(clean_er, kernel) & raw).astype(np.uint8)


def sanitize_stencil_map(
    stencil_map: np.ndarray,
    inventory: list[ComponentInventoryEntry],
    config: CADVisionConfig | None = None,
) -> np.ndarray:
    """Build a clean full-frame 2D stencil map keeping only sanitized visible components."""
    cfg = config or get_default_config()
    out = np.zeros_like(stencil_map)
    for item in inventory:
        if item.visibility_assessment != "PRESENT_IN_CAD_MASK":
            continue
        clean = sanitize_component_mask(stencil_map, item.stencil_value, config=cfg)
        out[clean > 0] = item.stencil_value
    return out


def build_component_inventory(
    case_id: str,
    decoded: DecodedMask,
    components: list[ComponentSpec],
    config: CADVisionConfig | None = None,
) -> list[ComponentInventoryEntry]:
    """Decode per-component masks, sanitized bounding boxes, and CAD visibility status."""
    cfg = config or get_default_config()
    k = cfg.mask_erosion_kernel_size
    kernel = np.ones((k, k), dtype=np.uint8)
    stencil = decoded.stencil_map
    inventory: list[ComponentInventoryEntry] = []

    for spec in components:
        raw = (stencil == spec.stencil_value).astype(np.uint8)
        raw_px = int(raw.sum())
        if raw_px == 0:
            inventory.append(
                ComponentInventoryEntry(
                    case_id=case_id,
                    component_name=spec.name,
                    node_id=spec.node_id,
                    stencil_value=spec.stencil_value,
                    raw_pixel_count=0,
                    eroded_3x3_pixel_count=0,
                    largest_eroded_cc_area=0,
                    bounding_box_xywh=None,
                    centroid_xy=None,
                    visibility_assessment="ABSENT_IN_CAD_MASK",
                    notes="Zero CAD mask pixels (occluded or outside field of view).",
                )
            )
            continue

        eroded = cv2.erode(raw, kernel)
        eroded_px = int(eroded.sum())
        if eroded_px == 0:
            ys, xs = np.where(raw > 0)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            inventory.append(
                ComponentInventoryEntry(
                    case_id=case_id,
                    component_name=spec.name,
                    node_id=spec.node_id,
                    stencil_value=spec.stencil_value,
                    raw_pixel_count=raw_px,
                    eroded_3x3_pixel_count=0,
                    largest_eroded_cc_area=0,
                    bounding_box_xywh=(x0, y0, x1 - x0 + 1, y1 - y0 + 1),
                    centroid_xy=(round(float(xs.mean()), 2), round(float(ys.mean()), 2)),
                    visibility_assessment="FRAGMENTED_OR_EDGE_ONLY",
                    notes="Only 1-px perimeter/anti-aliasing fragments present in CAD mask.",
                )
            )
            continue

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(eroded, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.array([0])
        max_er_cc = int(areas.max())

        if max_er_cc < cfg.min_interior_cc_area_px:
            ys, xs = np.where(raw > 0)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            inventory.append(
                ComponentInventoryEntry(
                    case_id=case_id,
                    component_name=spec.name,
                    node_id=spec.node_id,
                    stencil_value=spec.stencil_value,
                    raw_pixel_count=raw_px,
                    eroded_3x3_pixel_count=eroded_px,
                    largest_eroded_cc_area=max_er_cc,
                    bounding_box_xywh=(x0, y0, x1 - x0 + 1, y1 - y0 + 1),
                    centroid_xy=(round(float(xs.mean()), 2), round(float(ys.mean()), 2)),
                    visibility_assessment="UNCERTAIN_SMALL_REGION",
                    notes=f"Largest eroded core ({max_er_cc} px) below minimum {cfg.min_interior_cc_area_px} px.",
                )
            )
            continue

        keep_ids = [idx + 1 for idx, a in enumerate(areas) if int(a) >= cfg.min_interior_cc_area_px]
        clean_er = np.isin(labels, keep_ids).astype(np.uint8)
        clean_mask = (cv2.dilate(clean_er, kernel) & raw) > 0
        ys, xs = np.where(clean_mask)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        inventory.append(
            ComponentInventoryEntry(
                case_id=case_id,
                component_name=spec.name,
                node_id=spec.node_id,
                stencil_value=spec.stencil_value,
                raw_pixel_count=raw_px,
                eroded_3x3_pixel_count=eroded_px,
                largest_eroded_cc_area=max_er_cc,
                bounding_box_xywh=(x0, y0, x1 - x0 + 1, y1 - y0 + 1),
                centroid_xy=(round(float(xs.mean()), 2), round(float(ys.mean()), 2)),
                visibility_assessment="PRESENT_IN_CAD_MASK",
                notes="Visible solid CAD region (1-px boundary speckles sanitized).",
            )
        )

    return inventory


def export_component_masks(
    stencil_map: np.ndarray,
    inventory: list[ComponentInventoryEntry],
    out_dir: Path,
) -> list[Path]:
    """Save cropped binary segmentation masks for each visible CAD component."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for item in inventory:
        if item.visibility_assessment != "PRESENT_IN_CAD_MASK" or item.bounding_box_xywh is None:
            continue
        x, y, bw, bh = item.bounding_box_xywh
        clean = sanitize_component_mask(stencil_map, item.stencil_value)
        crop = (clean[y : y + bh, x : x + bw] * 255).astype(np.uint8)
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in item.component_name)[:32]
        out_p = out_dir / f"SV{item.stencil_value:02d}_{safe}_mask.png"
        cv2.imwrite(str(out_p), crop)
        saved.append(out_p)
    return saved
