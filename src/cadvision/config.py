"""Centralized configuration and path discovery for CADVision."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


def detect_project_root(start_path: Path | None = None) -> Path:
    """Locate the CADVision project root directory dynamically."""
    origin = (start_path or Path(__file__)).resolve()
    for candidate in [origin, *origin.parents]:
        if (candidate / "pyproject.toml").is_file() or (candidate / "AI_sample_CAD").is_dir():
            return candidate
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class OutputPaths:
    """Structured output directories strictly outside the read-only dataset."""

    root: Path
    cases: Path
    summary: Path
    masks: Path

    @classmethod
    def from_root(cls, root: Path) -> "OutputPaths":
        return cls(
            root=root,
            cases=root / "cases",
            summary=root / "summary",
            masks=root / "component_masks",
        )

    def all_dirs(self) -> tuple[Path, ...]:
        return (self.root, self.cases, self.summary, self.masks)


@dataclass(frozen=True)
class CADVisionConfig:
    """CPU-only configuration parameters and thresholds."""

    project_root: Path
    dataset_dir: Path
    outputs: OutputPaths
    random_seed: int = 42
    require_cuda: bool = False
    # Mask morphology
    mask_erosion_kernel_size: int = 3
    min_interior_cc_area_px: int = 50
    # Registration
    reg_working_max_dim: int = 800
    ecc_max_iterations: int = 200
    ecc_eps: float = 1e-6
    reg_min_confidence_for_decision: float = 0.35
    # Component inspection
    max_local_roi_search_px: int = 16
    large_structural_area_px: int = 100000
    min_fastener_std_present: float = 16.5
    min_fastener_dyn_range_present: float = 45.0
    flat_missing_std_max: float = 6.0
    flat_missing_dyn_range_max: float = 15.0
    inner_core_edge_hole_max: float = 0.045
    relocation_min_dist_px: float = 24.0
    relocation_search_pad_px: int = 90
    relocation_vec_diff_min: float = 0.09
    relocation_vec_far_min: float = 0.16
    relocation_vec_ratio_min: float = 1.8
    tau_present: float = 0.60
    tau_absent: float = 0.38
    supported_image_extensions: tuple[str, ...] = field(
        default=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    )

    def validate_paths(self, require_dataset: bool = True) -> None:
        if not self.project_root.is_dir():
            raise FileNotFoundError(f"Project root not found: {self.project_root}")
        if require_dataset and not self.dataset_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")

        ds = self.dataset_dir.resolve()
        out = self.outputs.root.resolve()
        if out == ds or ds in out.parents:
            raise ValueError(f"Output directory ({out}) must not reside inside dataset directory ({ds}).")

    def ensure_runtime_directories(self) -> None:
        self.validate_paths(require_dataset=False)
        for directory in self.outputs.all_dirs():
            directory.mkdir(parents=True, exist_ok=True)


def get_default_config(project_root: Path | None = None, dataset_dir: Path | None = None) -> CADVisionConfig:
    """Return default ``CADVisionConfig`` anchored at ``project_root``."""
    root = (project_root or detect_project_root()).resolve()
    ds = (dataset_dir or (root / "AI_sample_CAD")).resolve()
    return CADVisionConfig(
        project_root=root,
        dataset_dir=ds,
        outputs=OutputPaths.from_root(root / "outputs"),
    )
