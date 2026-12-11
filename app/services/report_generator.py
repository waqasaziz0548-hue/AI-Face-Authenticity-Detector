"""PDF report generation (ReportLab). Charts are rendered with Matplotlib's non-interactive Agg canvas."""
from __future__ import annotations

import io
from collections import OrderedDict
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.core.ai_classifier import ModelInfo
from app.core.prediction_engine import AnalysisResult
from app.utils.config import APP_NAME, APP_VERSION, CATEGORY_COLORS, DISCLAIMER, THEME

CONFIDENCE_GUIDE = (
    "<b>How to read the confidence value.</b> It is the probability the model assigns to its top class, after "
    "a softmax. It is <i>not</i> a measured accuracy: models are often over-confident on images unlike their "
    "training data (new generators, heavy compression, filters, small or cropped faces). Results below the "
    "configured threshold are reported as <b>Inconclusive</b>. Images the model rates highly as AI-generated "
    "should be reviewed by a human expert before any conclusion is drawn."
)
LIMITATIONS = [
    "The classifier is a general AI-image detector, not a face-specific forensic tool; faces are located by a "
    "separate detector and cropped before classification.",
    "Detection quality drops for generators newer than the model's training data, low-resolution crops, "
    "re-compressed or screenshotted images, and photos with beauty filters or heavy editing.",
    "Forensic indicators (noise, ELA, spectrum, metadata, ...) are supporting context only. None of them proves "
    "an image is synthetic or authentic, and missing metadata is common for genuine photos.",
    "Real photographs can be flagged as AI-generated and AI images can pass as real (false positives and "
    "false negatives). Do not use this report as sole evidence about a person or an image's origin.",
]


def _fig_png(fig: Figure, dpi: int = 160) -> io.BytesIO:
    buf = io.BytesIO()
    FigureCanvasAgg(fig)
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf


def probability_chart(ai: float, real: float, threshold: float) -> io.BytesIO:
    fig = Figure(figsize=(5.2, 1.7), facecolor="white")
    ax = fig.add_subplot(111)
    bars = ax.barh(["Real", "AI-generated"], [real * 100, ai * 100], color=[THEME["real"], THEME["ai"]])
    ax.set_xlim(0, 100)
    ax.axvline(threshold * 100, color="#555", linestyle="--", linewidth=1)
    ax.text(threshold * 100, 1.55, f" threshold {threshold * 100:.0f}%", fontsize=7, color="#555", va="bottom")
    for b, v in zip(bars, (real, ai)):
        ax.text(min(v * 100 + 1.5, 88), b.get_y() + b.get_height() / 2, f"{v * 100:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Model probability (%)", fontsize=8)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _fig_png(fig)


def _rl_image(pil: Image.Image, max_w: float, max_h: float) -> RLImage:
    buf = io.BytesIO()
    pil.convert("RGB").save(buf, "JPEG", quality=88)
    buf.seek(0)
    w, h = pil.size
    s = min(max_w / w, max_h / h)
    return RLImage(buf, width=w * s, height=h * s)


def _table(rows, col_widths, header=True):
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("FONTSIZE", (0, 0), (-1, -1), 8), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C5CDE0")),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6FC")])]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(THEME["card"])), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(style))
    return t


def generate_report(result: AnalysisResult, model_info: ModelInfo | None, path: str | Path) -> Path:
    """Write a PDF analysis report for one image and return its path."""
    path = Path(path)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor(THEME["card"]), fontSize=20, alignment=0)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor(THEME["accent_hover"]), fontSize=12, spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=8.5, leading=11.5)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, textColor=colors.HexColor("#555555"))
    cell = ParagraphStyle("c", parent=body, fontSize=7.5, leading=9.5)

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=14 * mm, title=f"Analysis report - {result.filename}", author=APP_NAME)
    W = A4[0] - 32 * mm
    el: list = [Paragraph(f"{APP_NAME}", h1), Paragraph("Image Authenticity Analysis Report", ss["Heading3"]),
                Paragraph(f"Generated {result.analyzed_at} &nbsp;|&nbsp; v{APP_VERSION}", small), Spacer(1, 6)]

    cat_color = CATEGORY_COLORS.get(result.category, "#333333")
    verdict = Table([[Paragraph(f"<font color='white' size=14><b>{result.category}</b></font>", body),
                      Paragraph(f"<font color='white' size=10>Model confidence: <b>{result.confidence * 100:.1f}%</b></font>", body)]],
                    colWidths=[W * 0.5, W * 0.5])
    verdict.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(cat_color)), ("PADDING", (0, 0), (-1, -1), 8)]))
    el += [verdict, Spacer(1, 4), Paragraph(f"<i>{DISCLAIMER}</i>", small)]

    el.append(Paragraph("Summary", h2))
    el.append(_table([
        ["Field", "Value"],
        ["File", Paragraph(result.filename, cell)],
        ["SHA-256", Paragraph(result.image_hash, cell)],
        ["AI-generated probability", f"{result.ai_prob * 100:.1f}%"],
        ["Real-image probability", f"{result.real_prob * 100:.1f}%"],
        ["Decision threshold", f"{result.threshold * 100:.0f}% (below this the result is Inconclusive)"],
        ["Faces detected / analysed", f"{result.num_faces} / {result.faces_analyzed}" + (" (whole image classified)" if result.used_whole_image else "")],
        ["Processing time", f"{result.processing_ms:.0f} ms"],
        ["Resolution / size", f"{result.metadata.get('resolution', '?')} px, {result.metadata.get('file_size', '?')}"],
    ], [W * 0.32, W * 0.68]))
    el += [Spacer(1, 6), RLImage(probability_chart(result.ai_prob, result.real_prob, result.threshold), width=W * 0.78, height=W * 0.78 * 0.33)]
    for w in result.warnings:
        el.append(Paragraph(f"<font color='#B26A00'><b>Note:</b> {w}</font>", body))
    el.append(Paragraph(CONFIDENCE_GUIDE, body))

    if result.annotated is not None:
        el.append(KeepTogether([Paragraph("Annotated image", h2), _rl_image(result.annotated, W, 90 * mm)]))

    faces = [r for r in result.face_results if r.crop is not None]
    if faces:
        el.append(Paragraph("Per-face results", h2))
        rows = [["Face", "Crop", "AI prob.", "Real prob.", "Category", "Confidence"]]
        for r in faces[:12]:
            rows.append([f"#{r.index + 1}" if r.box else "whole", _rl_image(r.crop, 22 * mm, 22 * mm),
                         f"{r.ai_prob * 100:.1f}%", f"{r.real_prob * 100:.1f}%", r.category, f"{r.confidence * 100:.1f}%"])
        el.append(_table(rows, [W * 0.1, W * 0.2, W * 0.15, W * 0.15, W * 0.22, W * 0.18]))
        if len(faces) > 12:
            el.append(Paragraph(f"... and {len(faces) - 12} more faces not shown.", small))

    if result.indicators:
        el.append(Paragraph("Forensic indicators (supporting context only)", h2))
        groups: "OrderedDict[str, list]" = OrderedDict()
        for ind in result.indicators:
            groups.setdefault(ind.group, []).append(ind)
        rows = [["Group", "Indicator", "Value", "Meaning"]]
        for g, items in groups.items():
            for ind in items:
                name = ind.name + (" (notable)" if ind.flag == "notable" else "")
                rows.append([g, Paragraph(name, cell), Paragraph(ind.value, cell), Paragraph(ind.explanation, cell)])
        el.append(_table(rows, [W * 0.13, W * 0.22, W * 0.2, W * 0.45]))
        el.append(Paragraph("'Notable' marks a conservative heuristic worth a closer look. It is not a validated threshold or proof.", small))

    if model_info:
        el.append(Paragraph("Model information", h2))
        el.append(_table([
            ["Model", model_info.model_id], ["Source", model_info.source],
            ["Architecture", model_info.architecture or "n/a"], ["Output labels", ", ".join(map(str, model_info.labels.values())) or "n/a"],
            ["Device", model_info.device], ["Revision", model_info.revision or "n/a"],
            ["Avg. inference", f"{model_info.avg_inference_ms} ms/image" if model_info.avg_inference_ms else "n/a"],
        ], [W * 0.25, W * 0.75], header=False))

    el.append(Paragraph("Limitations", h2))
    for item in LIMITATIONS:
        el.append(Paragraph(f"&bull; {item}", body))

    doc.build(el)
    return path
