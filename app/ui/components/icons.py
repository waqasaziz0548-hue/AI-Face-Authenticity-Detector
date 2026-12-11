"""Vector-style sidebar icons drawn with Pillow (4x supersampled), so no binary assets are required."""
from __future__ import annotations

from functools import lru_cache

import customtkinter as ctk
from PIL import Image, ImageDraw

S = 4  # supersampling
N = 28 * S


def _canvas():
    im = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


def _p(v):
    return int(v * S)


def _draw(name: str, color: str) -> Image.Image:
    im, d = _canvas()
    w = _p(2.4)
    if name == "dashboard":
        for x, y, ww, hh in ((4, 4, 8, 11), (16, 4, 8, 6), (4, 18, 8, 6), (16, 13, 8, 11)):
            d.rounded_rectangle((_p(x), _p(y), _p(x + ww), _p(y + hh)), radius=_p(2), outline=color, width=w)
    elif name == "detect":  # face-scan frame
        for (ax, ay, bx, by) in ((4, 4, 11, 4), (4, 4, 4, 11), (24, 4, 17, 4), (24, 4, 24, 11),
                                 (4, 24, 11, 24), (4, 24, 4, 17), (24, 24, 17, 24), (24, 24, 24, 17)):
            d.line((_p(ax), _p(ay), _p(bx), _p(by)), fill=color, width=w)
        d.ellipse((_p(10.5), _p(8.5), _p(17.5), _p(15.5)), outline=color, width=w)
        d.arc((_p(8), _p(14.5), _p(20), _p(24)), 200, 340, fill=color, width=w)
    elif name == "batch":  # two stacked photos
        d.rounded_rectangle((_p(8), _p(4), _p(24), _p(18)), radius=_p(2), outline=color, width=w)
        d.rounded_rectangle((_p(4), _p(10), _p(20), _p(24)), radius=_p(2), fill=(0, 0, 0, 0), outline=color, width=w)
        d.polygon([(_p(6.5), _p(21.5)), (_p(10.5), _p(16)), (_p(13), _p(19)), (_p(15), _p(17)), (_p(17.5), _p(21.5))], fill=color)
    elif name == "history":
        d.ellipse((_p(4), _p(4), _p(24), _p(24)), outline=color, width=w)
        d.line((_p(14), _p(8), _p(14), _p(14.5)), fill=color, width=w)
        d.line((_p(14), _p(14.5), _p(18.5), _p(17)), fill=color, width=w)
    elif name == "analytics":
        for x, h in ((5, 9), (12, 16), (19, 12)):
            d.rounded_rectangle((_p(x), _p(24 - h), _p(x + 4), _p(24)), radius=_p(1), fill=color)
    elif name == "model":
        d.rounded_rectangle((_p(7), _p(7), _p(21), _p(21)), radius=_p(2), outline=color, width=w)
        d.rectangle((_p(11), _p(11), _p(17), _p(17)), fill=color)
        for t in (10, 14, 18):
            for a, b in ((t, 3), (t, 21.5)):
                d.line((_p(a), _p(b), _p(a), _p(b + 3.5)), fill=color, width=_p(1.6))
            for a, b in ((3, t), (21.5, t)):
                d.line((_p(a), _p(b), _p(a + 3.5), _p(b)), fill=color, width=_p(1.6))
    elif name == "settings":
        for y, kx in ((8, 9), (14, 18), (20, 12)):
            d.line((_p(4), _p(y), _p(24), _p(y)), fill=color, width=_p(2))
            d.ellipse((_p(kx - 3), _p(y - 3), _p(kx + 3), _p(y + 3)), fill=color)
    elif name == "about":
        d.ellipse((_p(4), _p(4), _p(24), _p(24)), outline=color, width=w)
        d.ellipse((_p(12.6), _p(8), _p(15.4), _p(10.8)), fill=color)
        d.line((_p(14), _p(13), _p(14), _p(20)), fill=color, width=w)
    return im.resize((28 * 2, 28 * 2), Image.LANCZOS)


@lru_cache(maxsize=None)
def icon(name: str, color: str = "#8FA3CC", size: int = 22) -> ctk.CTkImage:
    img = _draw(name, color)
    return ctk.CTkImage(light_image=img, dark_image=img, size=(size, size))
