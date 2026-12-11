"""Settings page. Values are validated, saved to data/settings.json and applied immediately."""
from __future__ import annotations

import os
from tkinter import messagebox

import customtkinter as ctk

from app.core.face_detector import available_detectors
from app.ui.components.widgets import Card, error_dialog, font, heading, info_dialog, primary_button, secondary_button, subtitle
from app.utils.config import DATA_DIR, DEFAULT_MODEL_ID, Settings, THEME


class SettingsPage(ctk.CTkFrame):
    def __init__(self, master, ctx):
        super().__init__(master, fg_color=THEME["bg"])
        self.ctx = ctx
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 6))
        heading(head, "Settings").pack(anchor="w")
        subtitle(head, "Changes apply immediately after saving.").pack(anchor="w")
        scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        scroll.grid(row=1, column=0, sticky="nsew", padx=22, pady=(6, 20))
        self.scroll = scroll
        s = ctx.settings

        c = self._section("Classification")
        self.thr_var = ctk.DoubleVar(value=s.confidence_threshold)
        self.thr_label = self._row_label(c, "Confidence threshold", "A prediction is decisive only if the winning class probability reaches this value; otherwise the result is Inconclusive.")
        sl = ctk.CTkSlider(c, from_=0.5, to=0.99, number_of_steps=49, variable=self.thr_var, command=self._thr_changed, progress_color=THEME["accent"])
        sl.pack(fill="x", padx=18, pady=(0, 4))
        self.thr_val = ctk.CTkLabel(c, text="", font=font(12, "bold"), text_color=THEME["text"])
        self.thr_val.pack(anchor="e", padx=18)
        self._thr_changed()
        self.model_entry = self._entry(c, "Hugging Face model ID", s.model_id, "Changing this reloads the model (internet needed on first download). Must be a binary AI-vs-real image classifier.")

        c = self._section("Face detection")
        self.det_menu = self._menu(c, "Detector", available_detectors(), s.face_detector)
        self.min_face = self._entry(c, "Minimum face size (px)", str(s.face_min_size), "Smaller faces are ignored (20-300).")
        self.margin = self._entry(c, "Crop margin (fraction)", str(s.face_margin), "Extra context around each detected face, 0.0 - 1.0.")
        self.whole_var = ctk.BooleanVar(value=s.classify_whole_image_if_no_face)
        ctk.CTkSwitch(c, text="Classify the whole image when no face is found", variable=self.whole_var, progress_color=THEME["accent"], font=font(13)).pack(anchor="w", padx=18, pady=10)

        c = self._section("Images and privacy")
        self.max_mb = self._entry(c, "Maximum file size (MB)", f"{s.max_file_mb:g}", "Larger files are rejected.")
        self.max_dim = self._entry(c, "Maximum analysis dimension (px)", str(s.max_dimension), "Larger images are downscaled in memory (256-4000). Lower is faster on limited hardware.")
        self.save_var = ctk.BooleanVar(value=s.save_images_permanently)
        ctk.CTkSwitch(c, text="Keep a copy of analysed images in data/images (off by default)", variable=self.save_var, progress_color=THEME["accent"], font=font(13)).pack(anchor="w", padx=18, pady=(10, 2))
        ctk.CTkLabel(c, text="When off, only metadata (name, hash, scores) is stored in the history database.", font=font(11), text_color=THEME["muted"]).pack(anchor="w", padx=18, pady=(0, 12))

        btns = ctk.CTkFrame(scroll, fg_color="transparent")
        btns.pack(fill="x", padx=6, pady=10)
        primary_button(btns, "Save settings", self.save, width=140).pack(side="left")
        secondary_button(btns, "Reset to defaults", self.reset, width=140).pack(side="left", padx=8)
        secondary_button(btns, "Open data folder", self.open_data, width=140).pack(side="left")

    # ---- builders
    def _section(self, title):
        card = Card(self.scroll)
        card.pack(fill="x", padx=6, pady=8)
        ctk.CTkLabel(card, text=title, font=font(15, "bold"), text_color=THEME["text"]).pack(anchor="w", padx=18, pady=(14, 4))
        return card

    def _row_label(self, parent, text, hint=""):
        ctk.CTkLabel(parent, text=text, font=font(13, "bold"), text_color=THEME["text"]).pack(anchor="w", padx=18, pady=(8, 0))
        if hint:
            ctk.CTkLabel(parent, text=hint, font=font(11), text_color=THEME["muted"], wraplength=780, justify="left").pack(anchor="w", padx=18, pady=(0, 4))

    def _entry(self, parent, label, value, hint=""):
        self._row_label(parent, label, hint)
        e = ctk.CTkEntry(parent, width=360, height=34, fg_color=THEME["bg"], border_color=THEME["border"])
        e.insert(0, value)
        e.pack(anchor="w", padx=18, pady=(0, 10))
        return e

    def _menu(self, parent, label, values, current):
        self._row_label(parent, label)
        m = ctk.CTkOptionMenu(parent, values=values, width=220, fg_color=THEME["card_alt"], button_color=THEME["border"])
        m.set(current)
        m.pack(anchor="w", padx=18, pady=(0, 10))
        return m

    def _thr_changed(self, *_):
        v = self.thr_var.get()
        self.thr_val.configure(text=f"{v * 100:.0f}%   (uncertain band: {(1 - v) * 100:.0f}% - {v * 100:.0f}% AI probability)")

    # ---- actions
    def save(self):
        old = self.ctx.settings
        try:
            new = Settings(
                model_id=self.model_entry.get().strip() or DEFAULT_MODEL_ID,
                confidence_threshold=float(self.thr_var.get()),
                max_file_mb=float(self.max_mb.get()),
                max_dimension=int(float(self.max_dim.get())),
                face_min_size=int(float(self.min_face.get())),
                face_margin=float(self.margin.get()),
                classify_whole_image_if_no_face=bool(self.whole_var.get()),
                save_images_permanently=bool(self.save_var.get()),
                face_detector=self.det_menu.get(),
            )
        except ValueError:
            error_dialog(self, "Invalid value", "Please enter valid numbers in the numeric fields.")
            return
        model_changed = new.model_id != old.model_id
        for k, v in new.__dict__.items():  # mutate in place: engine / pages share this object
            setattr(old, k, v)
        try:
            old.save()
            self.ctx.rebuild_engine(reload_model=model_changed)
        except Exception as exc:
            error_dialog(self, "Could not apply settings", str(exc))
            return
        self._sync()
        info_dialog(self, "Saved", "Settings saved." + ("\nThe new model is loading in the background." if model_changed else ""))

    def reset(self):
        if not messagebox.askyesno("Reset settings", "Restore all settings to their defaults?", parent=self):
            return
        d = Settings()
        for k, v in d.__dict__.items():
            setattr(self.ctx.settings, k, v)
        self._sync()
        self.save()

    def _sync(self):
        s = self.ctx.settings
        self.thr_var.set(s.confidence_threshold)
        self._thr_changed()
        for e, v in ((self.model_entry, s.model_id), (self.min_face, str(s.face_min_size)), (self.margin, str(s.face_margin)),
                     (self.max_mb, f"{s.max_file_mb:g}"), (self.max_dim, str(s.max_dimension))):
            e.delete(0, "end")
            e.insert(0, v)
        self.whole_var.set(s.classify_whole_image_if_no_face)
        self.save_var.set(s.save_images_permanently)
        self.det_menu.set(s.face_detector)

    def open_data(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(DATA_DIR)  # Windows
        except AttributeError:
            import subprocess
            import sys
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(DATA_DIR)])
