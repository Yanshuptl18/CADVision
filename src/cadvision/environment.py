"""Runtime CPU, RAM, and installed library verification for CADVision."""

from __future__ import annotations

import importlib
import platform
import sys

REQUIRED_MODULES = ("cv2", "numpy", "skimage", "sklearn", "scipy", "pandas", "matplotlib", "PIL")


def verify_environment() -> dict[str, str]:
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "os": platform.platform(),
    }
    for mod in REQUIRED_MODULES:
        m = importlib.import_module(mod)
        versions[mod] = getattr(m, "__version__", "installed")
    return versions


if __name__ == "__main__":
    info = verify_environment()
    print("=== CADVision CPU Environment Check ===")
    for k, v in info.items():
        print(f"  {k:12s}: {v}")
