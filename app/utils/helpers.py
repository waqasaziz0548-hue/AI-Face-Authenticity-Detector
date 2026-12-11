"""Small shared helpers."""
from __future__ import annotations

import hashlib
import importlib.util
from datetime import datetime
from pathlib import Path


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.0f} {unit}" if unit == "B" else f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} GB"


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def missing_dependencies(required: dict[str, str]) -> list[str]:
    """Return pip package names whose import module is not installed.

    ``required`` maps import-name -> pip-name.
    """
    return [pip for mod, pip in required.items() if importlib.util.find_spec(mod) is None]


CORE_DEPENDENCIES = {
    "customtkinter": "customtkinter",
    "cv2": "opencv-python",
    "PIL": "pillow",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "reportlab": "reportlab",
    "torch": "torch",
    "transformers": "transformers",
}
