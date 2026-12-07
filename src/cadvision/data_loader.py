"""Filename-agnostic dataset discovery, validation, and safe image/JSON loading."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cadvision.config import CADVisionConfig, get_default_config

logger = logging.getLogger(__name__)


class DatasetValidationError(Exception):
    """Raised when case discovery, JSON schema, or image loading fails validation."""


@dataclass(frozen=True)
class ComponentSpec:
    """One CAD component entry parsed from JSON mapping."""

    node_id: int
    name: str
    stencil_value: int


@dataclass(frozen=True)
class ImageMetadata:
    """Observed properties of a loaded raster file."""

    path: Path
    filename: str
    role: str
    width: int
    height: int
    channels: int
    dtype: str
    color_layout: str
    has_alpha: bool
    alpha_min: int | None
    alpha_max: int | None
    non_opaque_alpha_count: int
    file_size_bytes: int


@dataclass
class CasePaths:
    """Resolved file paths for one inspection case without keeping large images in RAM."""

    case_id: str
    case_dir: Path
    json_path: Path
    json_mask_key: str
    mask_path: Path
    cad_path: Path
    real_paths: list[Path]
    components: list[ComponentSpec]
    warnings: list[str] = field(default_factory=list)


def load_image_safe(image_path: Path, role: str = "image") -> tuple[np.ndarray, ImageMetadata]:
    """Load an image unmodified via OpenCV and record shape, alpha, and dtype metadata."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.size == 0:
        raise DatasetValidationError(f"Failed to decode image file: {image_path}")
    if raw.dtype != np.uint8:
        raise DatasetValidationError(f"Unsupported pixel dtype '{raw.dtype}' in {image_path}; expected uint8.")

    if raw.ndim == 2:
        h, w = raw.shape
        ch = 1
        layout = "GRAY"
        has_alpha = False
        a_min = a_max = None
        non_opaque = 0
    elif raw.ndim == 3:
        h, w, ch = raw.shape
        if ch == 3:
            layout = "BGR"
            has_alpha = False
            a_min = a_max = None
            non_opaque = 0
        elif ch == 4:
            layout = "BGRA"
            has_alpha = True
            alpha = raw[:, :, 3]
            a_min = int(alpha.min())
            a_max = int(alpha.max())
            non_opaque = int((alpha < 255).sum())
        else:
            raise DatasetValidationError(f"Unsupported channel count ({ch}) in {image_path}")
    else:
        raise DatasetValidationError(f"Unexpected array dimensions {raw.ndim} in {image_path}")

    meta = ImageMetadata(
        path=image_path,
        filename=image_path.name,
        role=role,
        width=int(w),
        height=int(h),
        channels=int(ch),
        dtype=str(raw.dtype),
        color_layout=layout,
        has_alpha=has_alpha,
        alpha_min=a_min,
        alpha_max=a_max,
        non_opaque_alpha_count=non_opaque,
        file_size_bytes=int(image_path.stat().st_size),
    )
    return raw.copy(), meta


def load_json_mapping(json_path: Path) -> tuple[str, list[ComponentSpec]]:
    """Parse and validate component-to-stencil JSON mapping."""
    if not json_path.is_file():
        raise FileNotFoundError(f"JSON mapping file not found: {json_path}")

    try:
        data: Any = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Malformed JSON in {json_path}: {exc}") from exc

    if not isinstance(data, dict) or not data:
        raise DatasetValidationError(f"Expected non-empty JSON object in {json_path}")

    mask_key = next(iter(data.keys()))
    raw_items = data[mask_key]
    if not isinstance(raw_items, list):
        raise DatasetValidationError(f"Expected component list under key '{mask_key}' in {json_path}")

    components: list[ComponentSpec] = []
    seen_stencils: set[int] = set()
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, dict):
            raise DatasetValidationError(f"Component entry #{idx} in {json_path} must be a dict.")
        for req in ("NodeId", "Name", "StencilValue"):
            if req not in entry:
                raise DatasetValidationError(f"Component entry #{idx} missing '{req}' in {json_path}")

        sv = int(entry["StencilValue"])
        if sv <= 0 or sv > 255:
            raise DatasetValidationError(f"Invalid StencilValue={sv} in {json_path} (expected 1..255).")
        if sv in seen_stencils:
            raise DatasetValidationError(f"Duplicate StencilValue={sv} in {json_path}.")
        seen_stencils.add(sv)

        components.append(
            ComponentSpec(
                node_id=int(entry["NodeId"]),
                name=str(entry["Name"]),
                stencil_value=sv,
            )
        )
    return str(mask_key), components


def _classify_image_roles(
    image_paths: list[Path],
    json_mask_key: str,
    expected_stencils: set[int],
) -> tuple[Path, Path, list[Path], list[str]]:
    """Infer Mask, CAD render, and Real image roles structurally without hardcoded filenames."""
    warnings: list[str] = []
    mask_scores: list[tuple[float, Path]] = []
    summaries: dict[Path, dict[str, Any]] = {}

    for p in image_paths:
        arr, _ = load_image_safe(p, role="probe")
        small = arr[::4, ::4] if min(arr.shape[:2]) >= 400 else arr
        h, w = small.shape[:2]

        # Score likelihood that this image is a discrete segmentation stencil map
        if small.ndim == 2:
            uvals = set(int(v) for v in np.unique(small))
            overlap = len(uvals & expected_stencils)
            is_mask_score = 5.0 * overlap + (20.0 if p.suffix.lower() == ".bmp" else 0.0)
            black_bg_ratio = 0.0
        else:
            b_max = int(small[:, :, 0].max())
            g_max = int(small[:, :, 1].max())
            r_u = set(int(v) for v in np.unique(small[:, :, 2]))
            overlap = len(r_u & expected_stencils)
            pure_red_mask = (b_max == 0 and g_max == 0 and overlap > 0)
            is_mask_score = (1000.0 if pure_red_mask else 0.0) + overlap * 5.0 + (20.0 if p.name == json_mask_key else 0.0)
            gray_rgb = small[:, :, :3].max(axis=2)
            # CAD renders typically have large pure-black zeroed background around object
            black_bg_ratio = float((gray_rgb <= 3).mean())

        summaries[p] = {"black_bg_ratio": black_bg_ratio, "mask_score": is_mask_score}
        mask_scores.append((is_mask_score, p))

    mask_scores.sort(key=lambda x: (-x[0], x[1].name))
    mask_path = mask_scores[0][1]
    if mask_scores[0][0] <= 0.0:
        raise DatasetValidationError(f"Could not identify segmentation mask among {[p.name for p in image_paths]}")
    if mask_path.name != json_mask_key:
        msg = (
            f"JSON mask key '{json_mask_key}' does not match resolved mask file '{mask_path.name}' "
            f"in {mask_path.parent.name}; resolved structurally."
        )
        logger.warning(msg)
        warnings.append(msg)

    non_masks = [p for p in image_paths if p != mask_path]
    if len(non_masks) < 2:
        raise DatasetValidationError(f"Expected CAD render and >=1 real image beside {mask_path.name}")

    # Score likelihood of being the CAD render: large black background + optional stem hints
    def _cad_score(p: Path) -> tuple[float, str]:
        bg_r = summaries[p]["black_bg_ratio"]
        stem_u = p.stem.upper()
        hint = 0.25 if ("FG" in stem_u or "CAD" in stem_u) else (-0.25 if ("BG" in stem_u or "REAL" in stem_u or "TEST" in stem_u) else 0.0)
        return (bg_r + hint, p.name)

    cad_path = max(non_masks, key=_cad_score)
    real_paths = sorted([p for p in non_masks if p != cad_path], key=lambda p: p.name)
    if not real_paths:
        raise DatasetValidationError(f"No real photographs identified in {mask_path.parent}")

    return mask_path, cad_path, real_paths, warnings


def discover_case_directories(dataset_dir: Path, config: CADVisionConfig | None = None) -> list[Path]:
    """Recursively discover directories containing a JSON mapping and >=3 image files."""
    cfg = config or get_default_config(dataset_dir=dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    exts = set(cfg.supported_image_extensions)
    candidates: list[Path] = []
    for folder in [dataset_dir, *sorted(p for p in dataset_dir.rglob("*") if p.is_dir())]:
        files = [f for f in folder.iterdir() if f.is_file()]
        has_json = any(f.suffix.lower() == ".json" for f in files)
        img_cnt = sum(1 for f in files if f.suffix.lower() in exts)
        if has_json and img_cnt >= 3:
            candidates.append(folder)

    if not candidates:
        raise DatasetValidationError(f"No valid inspection case directories found under {dataset_dir}")
    return candidates


def resolve_case(case_dir: Path, dataset_root: Path | None = None, config: CADVisionConfig | None = None) -> CasePaths:
    """Resolve JSON mapping, Mask, CAD image, and Real photographs for one case directory."""
    cfg = config or get_default_config()
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Case directory does not exist: {case_dir}")

    case_id = "Case1" if (dataset_root is not None and case_dir.resolve() == dataset_root.resolve()) else case_dir.name
    files = sorted(f for f in case_dir.iterdir() if f.is_file())
    jsons = [f for f in files if f.suffix.lower() == ".json"]
    if len(jsons) != 1:
        raise DatasetValidationError(f"Expected 1 JSON mapping file in {case_dir}, found {[j.name for j in jsons]}")

    json_path = jsons[0]
    json_mask_key, components = load_json_mapping(json_path)
    expected_svs = {c.stencil_value for c in components}

    exts = set(cfg.supported_image_extensions)
    imgs = [f for f in files if f.suffix.lower() in exts]
    if len(imgs) < 3:
        raise DatasetValidationError(f"Expected >=3 images (CAD, Mask, Real) in {case_dir}, found {len(imgs)}")

    mask_path, cad_path, real_paths, warnings = _classify_image_roles(imgs, json_mask_key, expected_svs)

    _, cad_meta = load_image_safe(cad_path, role="cad")
    _, mask_meta = load_image_safe(mask_path, role="mask")
    if (cad_meta.width, cad_meta.height) != (mask_meta.width, mask_meta.height):
        raise DatasetValidationError(
            f"CAD render {cad_path.name} ({cad_meta.width}x{cad_meta.height}) and "
            f"mask {mask_path.name} ({mask_meta.width}x{mask_meta.height}) dimensions differ."
        )

    for rp in real_paths:
        _, rmeta = load_image_safe(rp, role="real")
        if (rmeta.width, rmeta.height) != (cad_meta.width, cad_meta.height):
            wmsg = f"Real image {rp.name} resolution ({rmeta.width}x{rmeta.height}) differs from CAD ({cad_meta.width}x{cad_meta.height})."
            logger.warning(wmsg)
            warnings.append(wmsg)
        if rmeta.has_alpha and rmeta.non_opaque_alpha_count > 0:
            wmsg = f"Image {rp.name} contains {rmeta.non_opaque_alpha_count} non-opaque alpha pixels (min={rmeta.alpha_min}, max={rmeta.alpha_max})."
            logger.warning(wmsg)
            warnings.append(wmsg)

    return CasePaths(
        case_id=case_id,
        case_dir=case_dir,
        json_path=json_path,
        json_mask_key=json_mask_key,
        mask_path=mask_path,
        cad_path=cad_path,
        real_paths=real_paths,
        components=components,
        warnings=warnings,
    )
