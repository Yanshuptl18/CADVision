"""Alpha-safe image normalization, contrast enhancement, and edge extraction."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class PreprocessingError(Exception):
    """Raised when an input image is empty, wrong dtype, or invalid shape."""


@dataclass(frozen=True)
class AlphaDiagnostics:
    """Alpha compositing record for an image."""

    has_alpha: bool
    alpha_min: int | None
    alpha_max: int | None
    non_opaque_pixel_count: int
    composited_to_bgr: bool


@dataclass(frozen=True)
class PreprocessParams:
    """Deterministic preprocessing settings."""

    alpha_composite_bg_bgr: tuple[int, int, int] = (128, 128, 128)
    gaussian_ksize: tuple[int, int] = (3, 3)
    gaussian_sigma: float = 0.8
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    canny_low_min: int = 25
    canny_high_max: int = 180
    working_max_dim: int = 800


@dataclass
class PreprocessedImage:
    """Full-resolution and working-scale image representations."""

    source_name: str
    role: str
    bgr: np.ndarray
    gray: np.ndarray
    enhanced_gray: np.ndarray
    gradient_mag: np.ndarray
    edges_canny: np.ndarray
    working_gray: np.ndarray
    working_scale: float
    alpha_diagnostics: AlphaDiagnostics


def handle_alpha_channel(
    image: np.ndarray,
    bg_fill_bgr: tuple[int, int, int] = (128, 128, 128),
) -> tuple[np.ndarray, AlphaDiagnostics]:
    """Convert Gray/BGR/BGRA uint8 array into a fresh 3-channel BGR copy without mutation."""
    if image is None or image.size == 0:
        raise PreprocessingError("Cannot preprocess an empty image.")
    if image.dtype != np.uint8:
        raise PreprocessingError(f"Expected uint8 image, got {image.dtype}.")

    if image.ndim == 2:
        return (
            cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
            AlphaDiagnostics(False, None, None, 0, False),
        )
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise PreprocessingError(f"Unsupported image shape {image.shape}.")
    if image.shape[2] == 3:
        return image.copy(), AlphaDiagnostics(False, None, None, 0, False)

    alpha = image[:, :, 3]
    a_min, a_max = int(alpha.min()), int(alpha.max())
    non_opaque = int((alpha < 255).sum())
    if non_opaque == 0:
        return image[:, :, :3].copy(), AlphaDiagnostics(True, a_min, a_max, 0, False)

    logger.warning(
        "Compositing %d non-opaque alpha pixels (min=%d, max=%d) onto neutral BGR=%s.",
        non_opaque,
        a_min,
        a_max,
        bg_fill_bgr,
    )
    af = alpha.astype(np.float32)[:, :, None] / 255.0
    fg = image[:, :, :3].astype(np.float32)
    bg = np.array(bg_fill_bgr, dtype=np.float32)[None, None, :]
    bgr = np.clip(np.round(fg * af + bg * (1.0 - af)), 0, 255).astype(np.uint8)
    return bgr, AlphaDiagnostics(True, a_min, a_max, non_opaque, True)


def downsample_for_working(image: np.ndarray, max_dim: int = 800) -> tuple[np.ndarray, float]:
    """Resize preserving aspect ratio so max(H, W) <= max_dim."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim or max_dim <= 0:
        return image.copy(), 1.0
    scale = max_dim / float(longest)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA), scale


def preprocess_image(
    image: np.ndarray,
    source_name: str = "image",
    role: str = "unknown",
    params: PreprocessParams | None = None,
) -> PreprocessedImage:
    """Produce normalized grayscale, CLAHE luminance, Sobel magnitude, and Canny maps."""
    cfg = params or PreprocessParams()
    bgr, alpha_diag = handle_alpha_channel(image, bg_fill_bgr=cfg.alpha_composite_bg_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, _, _ = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=cfg.clahe_tile_grid_size)
    enhanced_gray = cv2.GaussianBlur(clahe.apply(l_ch), cfg.gaussian_ksize, sigmaX=cfg.gaussian_sigma)

    gx = cv2.Sobel(enhanced_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(enhanced_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_f = cv2.magnitude(gx, gy)
    gmax = float(grad_f.max())
    grad_u8 = np.clip((grad_f / gmax) * 255.0, 0, 255).astype(np.uint8) if gmax > 0 else np.zeros_like(enhanced_gray)

    med = float(np.median(enhanced_gray))
    low = int(max(cfg.canny_low_min, min(100.0, 0.66 * med)))
    high = int(min(cfg.canny_high_max, max(low * 2.0, 1.33 * med)))
    edges = cv2.Canny(enhanced_gray, threshold1=low, threshold2=high)
    work_gray, work_scale = downsample_for_working(enhanced_gray, max_dim=cfg.working_max_dim)

    return PreprocessedImage(
        source_name=source_name,
        role=role,
        bgr=bgr,
        gray=gray,
        enhanced_gray=enhanced_gray,
        gradient_mag=grad_u8,
        edges_canny=edges,
        working_gray=work_gray,
        working_scale=work_scale,
        alpha_diagnostics=alpha_diag,
    )
