"""Supporting image-forensic indicators.

These are *context signals*, not detectors. No single indicator (or the whole set) proves an image is
AI-generated; compression, editing, resizing and social-media re-encoding all change them. The ``flag``
field is "notable" only for a small number of conservative heuristics that are NOT validated thresholds.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

AI_TOOL_PATTERN = re.compile(
    r"stable[\s_-]?diffusion|midjourney|dall[\s·-]?e|comfyui|automatic1111|invokeai|firefly|novelai|"
    r"sdxl|leonardo\.ai|negative prompt|\bsteps:\s*\d+|\bsampler\b|generated (by|with) ai",
    re.IGNORECASE,
)


@dataclass
class Indicator:
    key: str
    group: str
    name: str
    value: str
    explanation: str
    numeric: float | None = None
    flag: str = "info"  # "info" | "notable"


@dataclass
class ForensicReport:
    indicators: list[Indicator] = field(default_factory=list)
    extras: dict = field(default_factory=dict)  # arrays/images for charts (histograms, ELA map, spectrum)


def _gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.uint8)


def noise_analysis(img: Image.Image) -> tuple[list[Indicator], dict]:
    g = _gray(img)
    residual = g.astype(np.float32) - cv2.medianBlur(g, 3).astype(np.float32)
    sigma = float(np.std(residual))
    h, w = residual.shape
    bs = max(16, min(h, w) // 4)
    stds = [
        float(np.std(residual[y : y + bs, x : x + bs]))
        for y in range(0, h - bs + 1, bs)
        for x in range(0, w - bs + 1, bs)
    ]
    uniformity = float(np.std(stds) / (np.mean(stds) + 1e-6)) if stds else 0.0
    flag = "notable" if sigma < 0.8 else "info"
    inds = [
        Indicator("noise_sigma", "Noise", "Noise residual (std)", f"{sigma:.2f}",
                  "High-frequency residual after median filtering. Very low values can indicate smoothing, "
                  "heavy denoising or synthetic rendering, but also strong compression or beauty filters.",
                  sigma, flag),
        Indicator("noise_uniformity", "Noise", "Noise uniformity (CV)", f"{uniformity:.2f}",
                  "Variation of local noise level across blocks. Camera noise usually varies with brightness; "
                  "a very uniform or very erratic pattern is only a weak contextual hint.",
                  uniformity),
    ]
    amp = np.clip(np.abs(residual) * 12, 0, 255).astype(np.uint8)
    return inds, {"noise_map": Image.fromarray(amp)}


def _jpeg_quality_estimate(img_path_info: dict | None) -> float | None:
    q = (img_path_info or {}).get("quantization")
    if not q:
        return None
    table = q.get(0) or next(iter(q.values()))
    return float(np.mean(table))


def compression_analysis(img: Image.Image, source_path: str | None) -> tuple[list[Indicator], dict]:
    inds: list[Indicator] = []
    extras: dict = {}
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=90)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(img.convert("RGB"), np.int16) - np.asarray(resaved, np.int16))
    ela_mean = float(diff.mean())
    inds.append(Indicator(
        "ela_mean", "Compression", "Error level (ELA) mean", f"{ela_mean:.2f}",
        "Difference after re-saving at JPEG quality 90. Regions with different compression history can stand "
        "out, but ELA is easily affected by resizing and re-encoding and is not reliable on its own.",
        ela_mean))
    ela_img = np.clip(diff.max(axis=2) * (255.0 / max(diff.max(), 1)), 0, 255).astype(np.uint8)
    extras["ela_map"] = Image.fromarray(ela_img)

    is_jpeg = False
    if source_path:
        try:
            with Image.open(source_path) as src:
                is_jpeg = src.format == "JPEG"
                qtab = getattr(src, "quantization", None)
        except Exception:
            qtab = None
        if is_jpeg:
            mean_q = _jpeg_quality_estimate({"quantization": qtab})
            if mean_q is not None:
                inds.append(Indicator(
                    "jpeg_qtable", "Compression", "JPEG quantisation (mean step)", f"{mean_q:.1f}",
                    "Mean luminance quantisation step: lower means higher JPEG quality. Indicates compression "
                    "history only."))
        else:
            inds.append(Indicator("jpeg_na", "Compression", "JPEG tables", "n/a",
                                  "Source file is not a JPEG, so quantisation tables are not available."))
    g = _gray(img).astype(np.float32)
    if g.shape[0] >= 32 and g.shape[1] >= 32:
        dh = np.abs(np.diff(g, axis=1))
        cols = np.arange(dh.shape[1])
        edge = dh[:, cols % 8 == 7].mean()
        inner = dh[:, cols % 8 != 7].mean()
        blockiness = float(edge / (inner + 1e-6))
        inds.append(Indicator(
            "blockiness", "Compression", "8x8 blockiness ratio", f"{blockiness:.3f}",
            "Ratio of pixel steps on 8-px block boundaries vs inside blocks (~1.0 means little visible JPEG "
            "blocking). Resizing destroys the block grid, so values near 1.0 are common.", blockiness))
    return inds, extras


def resolution_analysis(img: Image.Image, original_size: tuple[int, int] | None = None) -> list[Indicator]:
    w, h = original_size or img.size
    mp = w * h / 1e6
    pow2 = all(d % 64 == 0 for d in (w, h))
    square = w == h
    note = ("Dimensions are multiples of 64" + (" and square" if square else "") +
            ": common for generative-model outputs, but also for many resized or cropped images."
            if pow2 else "Dimensions are not multiples of 64 (typical of camera or edited images, but not conclusive).")
    return [
        Indicator("resolution", "Resolution", "Resolution", f"{w} x {h} ({mp:.2f} MP)",
                  "Pixel dimensions of the original file.", mp),
        Indicator("aspect", "Resolution", "Aspect ratio", f"{w / h:.3f}", "Width divided by height.", w / h),
        Indicator("dims64", "Resolution", "Generative-size pattern", "Yes" if pow2 else "No", note),
    ]


def color_analysis(img: Image.Image) -> tuple[list[Indicator], dict]:
    rgb = np.asarray(img.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = float(hsv[..., 1].mean() / 255)
    g = _gray(img)
    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    small = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    uniq = len({tuple(px) for px in small.reshape(-1, 3)}) / (128 * 128)
    channel_hists = [np.bincount(rgb[..., c].ravel(), minlength=256) for c in range(3)]
    inds = [
        Indicator("mean_rgb", "Colour", "Mean RGB", f"{rgb[..., 0].mean():.0f}, {rgb[..., 1].mean():.0f}, {rgb[..., 2].mean():.0f}",
                  "Average red, green and blue values (0-255)."),
        Indicator("saturation", "Colour", "Mean saturation", f"{sat:.2f}",
                  "Average colour saturation (0-1). Heavily stylised or filtered images score high.", sat),
        Indicator("entropy", "Colour", "Luminance entropy", f"{entropy:.2f} bits",
                  "Spread of brightness values (max 8 bits).", entropy),
        Indicator("unique_colors", "Colour", "Distinct-colour ratio", f"{uniq:.2f}",
                  "Share of distinct colours in a 128x128 downscale.", uniq),
    ]
    return inds, {"rgb_hist": channel_hists}


def texture_analysis(img: Image.Image) -> list[Indicator]:
    g = _gray(img)
    edges = cv2.Canny(g, 100, 200)
    density = float((edges > 0).mean())
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    grad = float(np.sqrt(gx**2 + gy**2).mean())
    return [
        Indicator("edge_density", "Edges & texture", "Edge density (Canny)", f"{density * 100:.1f}%",
                  "Fraction of pixels classified as edges.", density),
        Indicator("sharpness", "Edges & texture", "Sharpness (Laplacian var.)", f"{lap:.1f}",
                  "Variance of the Laplacian; low values mean smooth or blurred content.", lap),
        Indicator("gradient", "Edges & texture", "Mean gradient magnitude", f"{grad:.1f}",
                  "Average Sobel gradient: overall texture strength.", grad),
    ]


def frequency_analysis(img: Image.Image) -> tuple[list[Indicator], dict]:
    g = cv2.resize(_gray(img), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = (g - g.mean()) * np.outer(np.hanning(256), np.hanning(256))
    spec = np.fft.fftshift(np.abs(np.fft.fft2(g)))
    logspec = np.log1p(spec)
    yy, xx = np.indices(spec.shape)
    r = np.hypot(yy - 128, xx - 128).astype(int)
    radial = np.bincount(r.ravel(), weights=spec.ravel())[:128] / np.maximum(np.bincount(r.ravel())[:128], 1)
    power = spec**2
    total = power.sum() + 1e-9
    high = float(power[np.hypot(yy - 128, xx - 128) > 64].sum() / total)
    img_spec = Image.fromarray((255 * (logspec - logspec.min()) / (np.ptp(logspec) + 1e-9)).astype(np.uint8))
    return [
        Indicator("hf_ratio", "Frequency", "High-frequency energy ratio", f"{high * 100:.3f}%",
                  "Share of spectral power beyond half the Nyquist radius. Some generators leave unusual "
                  "spectral patterns, but resizing and compression change this too.", high),
    ], {"spectrum": img_spec, "radial_profile": radial}


def metadata_analysis(meta: dict) -> list[Indicator]:
    exif = meta.get("exif", {})
    text = meta.get("text_chunks", {})
    camera = " ".join(x for x in (exif.get("Make"), exif.get("Model")) if x)
    blob = " ".join([*exif.values(), *text.values()])
    hit = AI_TOOL_PATTERN.search(blob)
    inds = [
        Indicator("exif_present", "Metadata", "EXIF data", "Present" if exif else "Absent",
                  "Many camera photos carry EXIF, but it is stripped by most social platforms and editors, so "
                  "absence is common and not conclusive."),
        Indicator("camera", "Metadata", "Camera make/model", camera or "Not found", "Reported by the file's EXIF."),
        Indicator("software", "Metadata", "Software tag", exif.get("Software", "Not found"),
                  "Editing or generation software recorded by the file."),
        Indicator("ai_tool_meta", "Metadata", "Generator keywords in metadata",
                  f"Found: '{hit.group(0)}'" if hit else "None found",
                  "Searches EXIF/text chunks for names of common image generators. Metadata can be added or "
                  "removed by anyone, so treat it as a hint only.",
                  flag="notable" if hit else "info"),
    ]
    return inds


def run_forensics(img: Image.Image, source_path: str | None, metadata: dict, original_size=None) -> ForensicReport:
    """Run all analyses. A failure in one analysis is recorded and does not stop the others."""
    rep = ForensicReport()
    steps = [
        ("noise", lambda: noise_analysis(img)),
        ("compression", lambda: compression_analysis(img, source_path)),
        ("resolution", lambda: (resolution_analysis(img, original_size), {})),
        ("color", lambda: color_analysis(img)),
        ("texture", lambda: (texture_analysis(img), {})),
        ("frequency", lambda: frequency_analysis(img)),
        ("metadata", lambda: (metadata_analysis(metadata), {})),
    ]
    for name, fn in steps:
        try:
            inds, extras = fn()
            rep.indicators.extend(inds)
            rep.extras.update(extras)
        except Exception as exc:
            rep.indicators.append(Indicator(f"{name}_error", name.title(), f"{name.title()} analysis", "Failed", str(exc)))
    return rep
