"""New Detection page: upload / drag-drop, face selection, analysis, results, forensics, export."""
from __future__ import annotations

import logging
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk
from PIL import Image

from app.core.image_processor import draw_boxes
from app.core.prediction_engine import AnalysisResult
from app.services.export_service import save_annotated_image
from app.services.history_service import save_result
from app.services.report_generator import generate_report
from app.ui.components.charts import ChartCanvas, empty_note, style_axes
from app.ui.components.widgets import (Badge, Card, ImagePanel, KeyValueList, ProbBar, Spinner, error_dialog, font, heading,
                                       info_dialog, parse_dnd_paths, primary_button, secondary_button, subtitle)
from app.utils.config import CAT_AI, CAT_REAL, CAT_UNCERTAIN, CATEGORY_COLORS, DISCLAIMER, REPORTS_DIR, SUPPORTED_EXTENSIONS, THEME
from app.utils.validators import ValidationError

log = logging.getLogger(__name__)
FILETYPES = [("Images", " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS)), ("All files", "*.*")]


class DetectionPage(ctk.CTkFrame):
    def __init__(self, master, ctx):
        super().__init__(master, fg_color=THEME["bg"])
        self.ctx = ctx
        self.path: str | None = None
        self.prepared = None
        self.result: AnalysisResult | None = None
        self.face_vars: list[ctk.BooleanVar] = []
        self._busy = False

        self.grid_columnconfigure(0, weight=5, uniform="c")
        self.grid_columnconfigure(1, weight=6, uniform="c")
        self.grid_rowconfigure(1, weight=1)

        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=28, pady=(24, 8))
        heading(head, "New Detection").pack(anchor="w")
        subtitle(head, "Upload a face photo (JPG, PNG or WEBP) - drag & drop is supported. Faces are detected first, then classified.").pack(anchor="w")

        # left: image
        left = Card(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(28, 8), pady=(0, 20))
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)
        self.preview = ImagePanel(left, placeholder="Drop an image here\nor click  Browse...")
        self.preview.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
        if getattr(ctx.window, "dnd_ok", False):
            from tkinterdnd2 import DND_FILES
            self.preview.drop_target_register(DND_FILES)
            self.preview.dnd_bind("<<Drop>>", self._on_drop)
            self.preview.label.drop_target_register(DND_FILES)
            self.preview.label.dnd_bind("<<Drop>>", self._on_drop)
        else:
            self.preview.label.configure(text="Click  Browse...  to select an image\n(drag & drop needs: pip install tkinterdnd2)")
        self.file_label = ctk.CTkLabel(left, text="", font=font(12), text_color=THEME["muted"], anchor="w")
        self.file_label.grid(row=1, column=0, sticky="ew", padx=16)
        bar = ctk.CTkFrame(left, fg_color="transparent")
        bar.grid(row=2, column=0, sticky="ew", padx=12, pady=12)
        secondary_button(bar, "Browse...", self.browse, width=100).pack(side="left")
        self.analyze_btn = primary_button(bar, "Analyze", self.analyze, width=110, state="disabled")
        self.analyze_btn.pack(side="left", padx=8)
        self.clear_btn = secondary_button(bar, "Clear", self.clear, width=80)
        self.clear_btn.pack(side="left")
        self.spinner = Spinner(bar)
        self.spinner.pack(side="right")

        # right: tabs
        self.tabs = ctk.CTkTabview(self, fg_color=THEME["card"], segmented_button_fg_color=THEME["card_alt"],
                                   segmented_button_selected_color=THEME["accent"], segmented_button_unselected_color=THEME["card_alt"],
                                   corner_radius=14, border_width=1, border_color=THEME["border"])
        self.tabs.grid(row=1, column=1, sticky="nsew", padx=(8, 28), pady=(0, 20))
        for name in ("Image info", "Faces", "Result", "Forensics"):
            self.tabs.add(name)
        self._build_info_tab()
        self._build_faces_tab()
        self._build_result_tab()
        self._build_forensics_tab()

    # ------------------------------------------------------------------ tabs
    def _build_info_tab(self):
        t = self.tabs.tab("Image info")
        self.info_scroll = ctk.CTkScrollableFrame(t, fg_color="transparent")
        self.info_scroll.pack(fill="both", expand=True)
        self.info_kv = KeyValueList(self.info_scroll)
        self.info_kv.pack(fill="x", padx=6, pady=6)
        ctk.CTkLabel(self.info_scroll, text="No image loaded yet.", text_color=THEME["muted"]).pack()
        self._info_placeholder = self.info_scroll.winfo_children()[-1]

    def _build_faces_tab(self):
        t = self.tabs.tab("Faces")
        self.faces_header = ctk.CTkLabel(t, text="Load an image to detect faces.", font=font(13, "bold"), text_color=THEME["text"], anchor="w")
        self.faces_header.pack(fill="x", padx=6, pady=(6, 2))
        self.faces_note = subtitle(t, "Tick the faces you want to analyse. Boxes on the image update as you select.", wrap=520)
        self.faces_note.pack(fill="x", padx=6)
        self.faces_scroll = ctk.CTkScrollableFrame(t, fg_color="transparent")
        self.faces_scroll.pack(fill="both", expand=True, pady=6)

    def _build_result_tab(self):
        t = self.tabs.tab("Result")
        self.res_scroll = ctk.CTkScrollableFrame(t, fg_color="transparent")
        self.res_scroll.pack(fill="both", expand=True)
        s = self.res_scroll
        self.res_empty = ctk.CTkLabel(s, text="Run an analysis to see results here.", text_color=THEME["muted"])
        self.res_empty.pack(pady=30)
        self.res_body = ctk.CTkFrame(s, fg_color="transparent")
        top = ctk.CTkFrame(self.res_body, fg_color="transparent")
        top.pack(fill="x", pady=(4, 8))
        self.badge = Badge(top, "-", THEME["accent"], size=18, padx=18, pady=8)
        self.badge.pack(side="left")
        self.conf_label = ctk.CTkLabel(top, text="", font=font(14), text_color=THEME["text"])
        self.conf_label.pack(side="left", padx=14)
        self.bar_ai = ProbBar(self.res_body, "AI-generated", THEME["ai"])
        self.bar_real = ProbBar(self.res_body, "Real image", THEME["real"])
        self.bar_ai.pack(fill="x", pady=3)
        self.bar_real.pack(fill="x", pady=3)
        self.res_kv = KeyValueList(self.res_body)
        self.res_kv.pack(fill="x", pady=8)
        self.warn_label = ctk.CTkLabel(self.res_body, text="", text_color=THEME["uncertain"], wraplength=520, justify="left", anchor="w", font=font(12))
        self.warn_label.pack(fill="x")
        self.face_chart = ChartCanvas(self.res_body, (5.2, 2.4))
        self.face_chart.pack(fill="x", pady=8)
        ctk.CTkLabel(self.res_body, text="Model-based prediction", font=font(12, "bold"), text_color=THEME["muted"], anchor="w").pack(fill="x")
        ctk.CTkLabel(self.res_body, text=DISCLAIMER + " Confidence is the model's own probability for its top class and is not "
                     "a verified accuracy; scores below the threshold are reported as Inconclusive.",
                     wraplength=520, justify="left", anchor="w", font=font(11), text_color=THEME["muted"]).pack(fill="x", pady=(0, 8))
        acts = ctk.CTkFrame(self.res_body, fg_color="transparent")
        acts.pack(fill="x", pady=(4, 10))
        primary_button(acts, "Export PDF report", self.export_pdf, width=160).pack(side="left")
        secondary_button(acts, "Save annotated image", self.save_annotated, width=170).pack(side="left", padx=8)

    def _build_forensics_tab(self):
        t = self.tabs.tab("Forensics")
        self.for_scroll = ctk.CTkScrollableFrame(t, fg_color="transparent")
        self.for_scroll.pack(fill="both", expand=True)
        ctk.CTkLabel(self.for_scroll, text="Forensic indicators appear after analysis.", text_color=THEME["muted"]).pack(pady=30)

    # ------------------------------------------------------------------ loading
    def browse(self):
        p = filedialog.askopenfilename(parent=self, title="Select an image", filetypes=FILETYPES)
        if p:
            self.load_path(p)

    def _on_drop(self, event):
        paths = parse_dnd_paths(self, event.data)
        if paths:
            self.load_path(paths[0])
        return event.action

    def load_path(self, path: str):
        if self._busy:
            return
        self._set_busy(True, "Loading image")
        self.ctx.runner.run(lambda: self.ctx.engine.prepare(path), on_done=lambda prep: self._on_prepared(path, prep), on_error=self._on_prepare_error)

    def _on_prepare_error(self, exc):
        self._set_busy(False)
        msg = str(exc) if isinstance(exc, ValidationError) else f"Could not open the image: {exc}"
        error_dialog(self, "Invalid image", msg)

    def _on_prepared(self, path, prepared):
        self._set_busy(False)
        self.path, self.prepared, self.result = path, prepared, None
        info, img, faces, meta = prepared
        self.file_label.configure(text=f"{Path(path).name}  ·  {info.width}x{info.height}px  ·  {meta['file_size']}")
        self._fill_info(meta, img)
        self.face_vars = [ctk.BooleanVar(value=True) for _ in faces]
        self._fill_faces(img, faces)
        self._refresh_preview()
        self.res_body.pack_forget()
        self.res_empty.pack(pady=30)
        self.analyze_btn.configure(state="normal")
        self.tabs.set("Faces" if faces else "Image info")

    def _fill_info(self, meta, img):
        self._info_placeholder.pack_forget()
        kv = self.info_kv
        kv.clear()
        kv.add("File name", meta["filename"])
        kv.add("Format / mode", f"{meta['format']} / {meta['mode']}")
        kv.add("Resolution", f"{meta['resolution']} px  ({meta['megapixels']} MP)")
        kv.add("File size", meta["file_size"])
        if "dpi" in meta:
            kv.add("DPI", str(meta["dpi"]))
        if img.size != (meta["width"], meta["height"]):
            kv.add("Analysis size", f"{img.width} x {img.height} px (downscaled for speed)")
        exif = meta.get("exif", {})
        kv.add("EXIF fields", f"{len(exif)} found" if exif else "None")
        for k in ("Make", "Model", "Software", "DateTime", "DateTimeOriginal", "LensModel", "ExposureTime", "FNumber", "ISOSpeedRatings"):
            if k in exif:
                kv.add(f"  {k}", exif[k])
        for k, v in list(meta.get("text_chunks", {}).items())[:6]:
            kv.add(f"  text: {k}", v[:160])

    def _fill_faces(self, img, faces):
        for w in self.faces_scroll.winfo_children():
            w.destroy()
        if not faces:
            self.faces_header.configure(text="No faces detected")
            msg = ("The whole image will be classified instead (see Settings). The model is not face-specific, so treat results with caution."
                   if self.ctx.settings.classify_whole_image_if_no_face else
                   "Analysis is disabled for images without a detected face (see Settings).")
            ctk.CTkLabel(self.faces_scroll, text=msg, wraplength=480, justify="left", text_color=THEME["muted"]).pack(padx=8, pady=8, anchor="w")
            return
        self.faces_header.configure(text=f"{len(faces)} face{'s' if len(faces) != 1 else ''} detected")
        from app.core.image_processor import crop_face
        for i, (box, var) in enumerate(zip(faces, self.face_vars)):
            row = Card(self.faces_scroll, fg_color=THEME["card_alt"])
            row.pack(fill="x", padx=4, pady=4)
            thumb = crop_face(img, box, self.ctx.settings.face_margin)
            thumb.thumbnail((84, 84))
            ci = ctk.CTkImage(light_image=thumb, dark_image=thumb, size=thumb.size)
            lbl = ctk.CTkLabel(row, image=ci, text="")
            lbl._img = ci
            lbl.pack(side="left", padx=10, pady=8)
            ctk.CTkCheckBox(row, text=f"Face #{i + 1}   ({box.w}x{box.h} px)", variable=var, command=self._refresh_preview,
                            font=font(13), fg_color=THEME["accent"], hover_color=THEME["accent_hover"]).pack(side="left", padx=8)

    def _selected(self) -> set[int]:
        return {i for i, v in enumerate(self.face_vars) if v.get()}

    def _refresh_preview(self):
        if not self.prepared:
            return
        _info, img, faces, _meta = self.prepared
        if self.result is not None:
            self.preview.set_image(self.result.annotated)
        else:
            self.preview.set_image(draw_boxes(img, faces, self._selected()) if faces else img)

    # ------------------------------------------------------------------ analysis
    def analyze(self):
        if self._busy or not self.prepared:
            return
        faces = self.prepared[2]
        sel = self._selected()
        if faces and not sel:
            info_dialog(self, "No face selected", "Select at least one detected face to analyse.")
            self.tabs.set("Faces")
            return
        self._set_busy(True, "Analyzing")
        self.result = None
        path, prepared = self.path, self.prepared

        def work(progress):
            res = self.ctx.engine.analyze(path, selected=sel if faces else None, prepared=prepared, progress=progress)
            try:
                save_result(self.ctx.db, self.ctx.settings, res)
            except Exception:  # history problems must not hide a valid result
                log.exception("Could not save result to history")
                res.warnings.append("The result could not be saved to the history database.")
            return res

        self.ctx.runner.run(work, on_done=self._on_result, on_error=self._on_analysis_error,
                            on_progress=lambda m: self.spinner.message(m), pass_progress=True)

    def _on_analysis_error(self, exc):
        self._set_busy(False)
        error_dialog(self, "Analysis failed", f"{exc}")
        self.ctx.window.load_model() if not self.ctx.classifier.is_loaded else None

    def _on_result(self, res: AnalysisResult):
        self._set_busy(False)
        self.result = res
        self.ctx.window._set_status()
        self._show_result(res)
        self._show_forensics(res)
        self._refresh_preview()
        self.tabs.set("Result")

    def _show_result(self, r: AnalysisResult):
        self.res_empty.pack_forget()
        self.res_body.pack(fill="both", expand=True, padx=4)
        color = CATEGORY_COLORS[r.category]
        self.badge.set(r.category, color)
        note = " (below threshold)" if r.category == CAT_UNCERTAIN else ""
        self.conf_label.configure(text=f"Model confidence {r.confidence * 100:.1f}%{note}")
        self.bar_ai.set(r.ai_prob)
        self.bar_real.set(r.real_prob)
        kv = self.res_kv
        kv.clear()
        kv.add("Faces detected", str(r.num_faces))
        kv.add("Faces analysed", "whole image" if r.used_whole_image else str(r.faces_analyzed))
        kv.add("Decision threshold", f"{r.threshold * 100:.0f}%")
        kv.add("Processing time", f"{r.processing_ms / 1000:.2f} s")
        kv.add("Model", r.model_id)
        self.warn_label.configure(text="\n".join("Note: " + w for w in r.warnings))
        fig = self.face_chart.fig
        fig.clear()
        ax = fig.add_subplot(111)
        style_axes(ax, "Probability per analysed face")
        names = [f"#{f.index + 1}" if f.box else "Image" for f in r.face_results]
        ai = [f.ai_prob * 100 for f in r.face_results]
        real = [f.real_prob * 100 for f in r.face_results]
        ax.barh(names, real, color=THEME["real"], label="Real")
        ax.barh(names, ai, left=real, color=THEME["ai"], label="AI-generated")
        ax.axvline(r.threshold * 100, color="white", linestyle="--", linewidth=0.8)
        ax.axvline((1 - r.threshold) * 100, color="white", linestyle="--", linewidth=0.8)
        ax.set_xlim(0, 100)
        ax.set_xlabel("%  (dashed lines = decision thresholds)")
        ax.legend(frameon=False, labelcolor=THEME["muted"], fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.28))
        ax.invert_yaxis()
        self.face_chart.draw()

    def _show_forensics(self, r: AnalysisResult):
        for w in self.for_scroll.winfo_children():
            w.destroy()
        s = self.for_scroll
        ctk.CTkLabel(s, text="Supporting indicators only - none of these proves an image is AI-generated or real.", wraplength=520,
                     justify="left", font=font(12, "bold"), text_color=THEME["uncertain"], anchor="w").pack(fill="x", padx=6, pady=(4, 8))
        thumbs = ctk.CTkFrame(s, fg_color="transparent")
        thumbs.pack(fill="x", padx=4)
        for key, title in (("ela_map", "Error level (ELA)"), ("noise_map", "Noise residual"), ("spectrum", "Frequency spectrum")):
            img = r.forensic_extras.get(key)
            if img is None:
                continue
            box = ctk.CTkFrame(thumbs, fg_color="transparent")
            box.pack(side="left", padx=4)
            im = img.copy()
            im.thumbnail((160, 160))
            ci = ctk.CTkImage(light_image=im, dark_image=im, size=im.size)
            lb = ctk.CTkLabel(box, image=ci, text="")
            lb._img = ci
            lb.pack()
            ctk.CTkLabel(box, text=title, font=font(11), text_color=THEME["muted"]).pack()
        hists = r.forensic_extras.get("rgb_hist")
        if hists is not None:
            ch = ChartCanvas(s, (5.2, 2.0))
            ax = ch.fig.add_subplot(111)
            style_axes(ax, "Colour distribution")
            for h, c in zip(hists, ("#EB5757", "#27AE60", "#2F80ED")):
                ax.plot(h, color=c, linewidth=1)
            ax.set_xlim(0, 255)
            ax.set_xlabel("Pixel value")
            ch.pack(fill="x", pady=6)
        group = None
        for ind in r.indicators:
            if ind.group != group:
                group = ind.group
                ctk.CTkLabel(s, text=group.upper(), font=font(11, "bold"), text_color=THEME["accent"], anchor="w").pack(fill="x", padx=8, pady=(10, 2))
            row = Card(s, fg_color=THEME["card_alt"], corner_radius=10)
            row.pack(fill="x", padx=4, pady=2)
            row.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(row, text=ind.name + ("  ⚑ notable" if ind.flag == "notable" else ""), font=font(12, "bold"),
                         text_color=THEME["uncertain"] if ind.flag == "notable" else THEME["text"], anchor="w").grid(row=0, column=0, sticky="w", padx=10, pady=(6, 0))
            ctk.CTkLabel(row, text=ind.value, font=font(12, "bold"), text_color=THEME["text"], anchor="e", wraplength=230).grid(row=0, column=1, sticky="e", padx=10, pady=(6, 0))
            ctk.CTkLabel(row, text=ind.explanation, font=font(10), text_color=THEME["muted"], wraplength=500, justify="left", anchor="w").grid(row=1, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 6))

    # ------------------------------------------------------------------ export
    def export_pdf(self):
        if not self.result:
            return
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out = filedialog.asksaveasfilename(parent=self, defaultextension=".pdf", filetypes=[("PDF", "*.pdf")],
                                           initialdir=str(REPORTS_DIR), initialfile=f"{Path(self.result.filename).stem}_report.pdf")
        if not out:
            return
        res, info = self.result, self.ctx.classifier.info
        self._set_busy(True, "Creating PDF")
        self.ctx.runner.run(lambda: generate_report(res, info, out), on_done=lambda p: (self._set_busy(False), info_dialog(self, "Report saved", f"Saved to:\n{p}")),
                            on_error=lambda e: (self._set_busy(False), error_dialog(self, "Report failed", str(e))))

    def save_annotated(self):
        if not self.result:
            return
        out = filedialog.asksaveasfilename(parent=self, defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
                                           initialfile=f"{Path(self.result.filename).stem}_annotated.png")
        if not out:
            return
        try:
            save_annotated_image(self.result, out)
            info_dialog(self, "Saved", f"Annotated image saved to:\n{out}")
        except Exception as exc:
            error_dialog(self, "Could not save image", str(exc))

    # ------------------------------------------------------------------ misc
    def clear(self):
        if self._busy:
            return
        self.path = self.prepared = self.result = None
        self.face_vars = []
        self.preview.set_image(None)
        self.file_label.configure(text="")
        self.analyze_btn.configure(state="disabled")
        for w in self.faces_scroll.winfo_children():
            w.destroy()
        self.faces_header.configure(text="Load an image to detect faces.")
        self.info_kv.clear()
        self._info_placeholder.pack()
        self.res_body.pack_forget()
        self.res_empty.pack(pady=30)
        for w in self.for_scroll.winfo_children():
            w.destroy()
        self.tabs.set("Image info")

    def _set_busy(self, busy: bool, msg: str = ""):
        self._busy = busy
        if busy:
            self.spinner.start(msg)
            self.analyze_btn.configure(state="disabled")
        else:
            self.spinner.stop()
            self.analyze_btn.configure(state="normal" if self.prepared else "disabled")
