"""Input validation for image files."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from app.utils.config import SUPPORTED_EXTENSIONS

Image.MAX_IMAGE_PIXELS = 100_000_000  # guard against decompression bombs (Pillow raises above 2x this)


class ValidationError(Exception):
    """Raised when an input file cannot be analysed."""


@dataclass
class ImageInfo:
    path: str
    width: int
    height: int
    format: str
    size_bytes: int


def validate_image_file(path: str | Path, max_mb: float = 25.0) -> ImageInfo:
    """Validate extension, size and decodability. Raises ValidationError with a user-friendly message."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise ValidationError(f"File not found: {p.name}")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{p.suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    size = os.path.getsize(p)
    if size == 0:
        raise ValidationError(f"{p.name} is empty.")
    if size > max_mb * 1024 * 1024:
        raise ValidationError(f"{p.name} is {size / 1048576:.1f} MB; the limit is {max_mb:g} MB.")
    try:
        with Image.open(p) as im:
            im.verify()  # structural check, does not decode pixels
        with Image.open(p) as im:  # verify() invalidates the handle, reopen for size/format
            width, height = im.size
            fmt = im.format or p.suffix.lstrip(".").upper()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValidationError(f"{p.name} is not a valid or readable image ({exc.__class__.__name__}).") from exc
    if width < 32 or height < 32:
        raise ValidationError(f"{p.name} is too small ({width}x{height}px). Minimum is 32x32.")
    return ImageInfo(str(p), width, height, fmt, size)
