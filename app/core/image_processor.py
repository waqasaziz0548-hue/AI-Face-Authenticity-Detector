"""Image loading, metadata inspection, cropping and annotation (Pillow based, memory-conscious)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageFont, ImageOps

from app.utils.helpers import human_size


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    score: float | None = None

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.w, self.y + self.h


def load_image(path: str | Path, max_dimension: int = 1600) -> Image.Image:
    """Load an image as RGB, apply EXIF orientation and downscale so the longest side <= max_dimension."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            bg.alpha_composite(im)
            im = bg
        im = im.convert("RGB")
        if max(im.size) > max_dimension:
            im.thumbnail((max_dimension, max_dimension), Image.LANCZOS)
        im.load()
        return im.copy()


def read_metadata(path: str | Path) -> dict:
    """Return basic file/image metadata plus selected EXIF and text-chunk fields."""
    p = Path(path)
    out: dict = {"filename": p.name, "file_size": human_size(p.stat().st_size), "file_size_bytes": p.stat().st_size}
    with Image.open(p) as im:
        out.update(format=im.format, mode=im.mode, width=im.size[0], height=im.size[1])
        out["resolution"] = f"{im.size[0]} x {im.size[1]}"
        out["megapixels"] = round(im.size[0] * im.size[1] / 1e6, 2)
        dpi = im.info.get("dpi")
        if dpi:
            out["dpi"] = tuple(round(float(d)) for d in dpi)
        exif_named: dict = {}
        try:
            exif = im.getexif()
            for tag_id, value in exif.items():
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if isinstance(value, bytes):
                    continue
                exif_named[name] = str(value)[:120]
            # camera settings live in the Exif sub-IFD
            sub = exif.get_ifd(0x8769)
            for tag_id, value in sub.items():
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if name in ("DateTimeOriginal", "ExposureTime", "FNumber", "ISOSpeedRatings", "LensModel"):
                    exif_named[name] = str(value)[:120]
        except Exception:  # corrupt EXIF must never break analysis
            pass
        out["exif"] = exif_named
        # PNG/WebP text chunks sometimes carry generator prompts ("parameters", "prompt", "Software")
        text = {k: str(v)[:300] for k, v in im.info.items() if isinstance(v, (str,)) and k.lower() not in ("icc_profile",)}
        out["text_chunks"] = text
    return out


def crop_face(img: Image.Image, box: FaceBox, margin: float = 0.25) -> Image.Image:
    m = int(max(box.w, box.h) * margin)
    x0, y0 = max(0, box.x - m), max(0, box.y - m)
    x1, y1 = min(img.width, box.x + box.w + m), min(img.height, box.y + box.h + m)
    return img.crop((x0, y0, x1, y1))


def draw_boxes(
    img: Image.Image,
    boxes: list[FaceBox],
    selected: set[int] | None = None,
    labels: dict[int, str] | None = None,
    colors: dict[int, str] | None = None,
) -> Image.Image:
    """Return a copy of ``img`` with numbered bounding boxes. Unselected faces are drawn dimmed."""
    out = img.copy()
    d = ImageDraw.Draw(out)
    thick = max(2, int(max(out.size) / 300))
    try:
        font = ImageFont.truetype("arial.ttf", max(12, int(max(out.size) / 45)))
    except OSError:
        font = ImageFont.load_default()
    for i, b in enumerate(boxes):
        is_sel = selected is None or i in selected
        color = (colors or {}).get(i, "#2F80ED") if is_sel else "#6B7A99"
        d.rectangle(b.xyxy, outline=color, width=thick)
        tag = f"#{i + 1}" + (f" {labels[i]}" if labels and i in labels else "")
        tw = d.textlength(tag, font=font)
        th = font.size if hasattr(font, "size") else 12
        d.rectangle((b.x, max(0, b.y - th - 6), b.x + tw + 8, max(th + 6, b.y)), fill=color)
        d.text((b.x + 4, max(0, b.y - th - 4)), tag, fill="white", font=font)
    return out


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"))[:, :, ::-1].copy()


def fit_size(size: tuple[int, int], box: tuple[int, int]) -> tuple[int, int]:
    """Largest size with the same aspect ratio as ``size`` that fits in ``box``."""
    w, h = size
    s = min(box[0] / w, box[1] / h)
    return max(1, int(w * s)), max(1, int(h * s))
