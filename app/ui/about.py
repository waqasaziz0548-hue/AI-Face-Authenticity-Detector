"""About page."""
from __future__ import annotations

import customtkinter as ctk

from app.ui.components.widgets import Card, font, heading, subtitle
from app.utils.config import APP_NAME, APP_VERSION, DISCLAIMER, THEME

SECTIONS = [
    ("What this project does",
     "Analyses face photos and estimates whether they are AI-generated or real. Faces are located with a pluggable detector, each crop is "
     "classified by a pretrained Hugging Face image-classification model, and supporting image-forensic indicators are shown alongside. "
     "Results can be saved to a history database, analysed in batches, charted, and exported as CSV or PDF."),
    ("Technology stack",
     "Python 3 · CustomTkinter (GUI) · OpenCV (face detection, image processing) · Pillow · PyTorch + Hugging Face Transformers (classification) · "
     "NumPy · Matplotlib (charts) · SQLite (history) · ReportLab (PDF reports)."),
    ("Architecture",
     "ui/ (pages and widgets) → services/ (batch, export, reports) → core/ (face detection, classifier, forensics, prediction engine) → database/. "
     "All inference and file work runs in background threads; widgets are only updated on the main thread."),
    ("Responsible use",
     DISCLAIMER + " Do not use a single result as evidence about a person or an image's origin. Models can be wrong, especially on images from "
     "generators or editing pipelines they were not trained on."),
]


class AboutPage(ctk.CTkFrame):
    def __init__(self, master, ctx):
        super().__init__(master, fg_color=THEME["bg"])
        scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=22, pady=(24, 20))
        heading(scroll, "About Project").pack(anchor="w", padx=6)
        subtitle(scroll, f"{APP_NAME}  ·  version {APP_VERSION}  ·  Software Engineering project").pack(anchor="w", padx=6, pady=(0, 10))
        for title, text in SECTIONS:
            card = Card(scroll)
            card.pack(fill="x", padx=6, pady=8)
            ctk.CTkLabel(card, text=title, font=font(15, "bold"), text_color=THEME["text"]).pack(anchor="w", padx=18, pady=(14, 4))
            ctk.CTkLabel(card, text=text, wraplength=880, justify="left", anchor="w", font=font(13), text_color=THEME["muted"]).pack(anchor="w", padx=18, pady=(0, 14))
