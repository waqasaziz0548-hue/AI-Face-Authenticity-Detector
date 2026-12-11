"""Reusable styled widgets for the dark-navy theme."""
from __future__ import annotations

import tkinter as tk
from typing import Callable

import customtkinter as ctk
from PIL import Image

from app.core.image_processor import fit_size
from app.utils.config import THEME

FONT = "Segoe UI"


def font(size=13, weight="normal"):
    return ctk.CTkFont(family=FONT, size=size, weight=weight)


class Card(ctk.CTkFrame):
    def __init__(self, master, **kw):
        kw.setdefault("fg_color", THEME["card"])
        kw.setdefault("corner_radius", 14)
        kw.setdefault("border_width", 1)
        kw.setdefault("border_color", THEME["border"])
        super().__init__(master, **kw)


def heading(master, text, size=22):
    return ctk.CTkLabel(master, text=text, font=font(size, "bold"), text_color=THEME["text"], anchor="w")


def subtitle(master, text, wrap=0):
    return ctk.CTkLabel(master, text=text, font=font(12), text_color=THEME["muted"], anchor="w", justify="left", wraplength=wrap)


def primary_button(master, text, command: Callable, width=140, **kw):
    return ctk.CTkButton(master, text=text, command=command, width=width, height=36, corner_radius=10,
                         fg_color=THEME["accent"], hover_color=THEME["accent_hover"], font=font(13, "bold"), **kw)


def secondary_button(master, text, command: Callable, width=120, **kw):
    return ctk.CTkButton(master, text=text, command=command, width=width, height=36, corner_radius=10,
                         fg_color=THEME["card_alt"], hover_color=THEME["border"], border_width=1,
                         border_color=THEME["border"], font=font(13), text_color=THEME["text"], **kw)


class StatCard(Card):
    def __init__(self, master, title: str, value: str = "-", color: str = THEME["accent"], subtitle_text: str = ""):
        super().__init__(master)
        self.grid_columnconfigure(0, weight=1)
        bar = ctk.CTkFrame(self, width=4, height=40, fg_color=color, corner_radius=2)
        bar.grid(row=0, column=0, rowspan=3, sticky="nsw", padx=(12, 0), pady=14)
        ctk.CTkLabel(self, text=title, font=font(12), text_color=THEME["muted"], anchor="w").grid(row=0, column=0, sticky="w", padx=(26, 12), pady=(12, 0))
        self.value = ctk.CTkLabel(self, text=value, font=font(26, "bold"), text_color=THEME["text"], anchor="w")
        self.value.grid(row=1, column=0, sticky="w", padx=(26, 12))
        self.sub = ctk.CTkLabel(self, text=subtitle_text, font=font(11), text_color=THEME["muted"], anchor="w")
        self.sub.grid(row=2, column=0, sticky="w", padx=(26, 12), pady=(0, 10))

    def set(self, value: str, sub: str | None = None):
        self.value.configure(text=value)
        if sub is not None:
            self.sub.configure(text=sub)


class Badge(ctk.CTkFrame):
    """Rounded coloured pill with text."""

    def __init__(self, master, text="", color=THEME["accent"], size=12, padx=12, pady=4, **kw):
        super().__init__(master, fg_color=color, corner_radius=10, **kw)
        self.label = ctk.CTkLabel(self, text=text, text_color="white", font=font(size, "bold"))
        self.label.pack(padx=padx, pady=pady)

    def set(self, text: str, color: str):
        self.configure(fg_color=color)
        self.label.configure(text=text)


class ImagePanel(ctk.CTkFrame):
    """Shows a PIL image scaled to fit the panel (re-fits on resize, debounced)."""

    def __init__(self, master, placeholder="No image selected", **kw):
        kw.setdefault("fg_color", THEME["bg"])
        kw.setdefault("corner_radius", 12)
        super().__init__(master, **kw)
        self._pil: Image.Image | None = None
        self._placeholder = placeholder
        self._job = None
        self.label = ctk.CTkLabel(self, text=placeholder, text_color=THEME["muted"], font=font(13), justify="center")
        self.label.pack(expand=True, fill="both", padx=6, pady=6)
        self.bind("<Configure>", self._on_resize)

    def set_image(self, pil: Image.Image | None):
        self._pil = pil
        self._render()

    def _on_resize(self, _e):
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(80, self._render)

    def _render(self):
        self._job = None
        if self._pil is None:
            self.label.configure(image=None, text=self._placeholder)
            self.label._image = None
            return
        w, h = max(self.winfo_width() - 14, 50), max(self.winfo_height() - 14, 50)
        size = fit_size(self._pil.size, (w, h))
        img = ctk.CTkImage(light_image=self._pil, dark_image=self._pil, size=size)
        self.label.configure(image=img, text="")
        self.label._image = img  # keep a reference


class Spinner(ctk.CTkFrame):
    """Indeterminate progress bar plus an animated status text."""

    def __init__(self, master, **kw):
        super().__init__(master, fg_color="transparent", **kw)
        self.text = ctk.CTkLabel(self, text="", font=font(12), text_color=THEME["muted"], anchor="w")
        self.text.pack(side="left", padx=(0, 10))
        self.bar = ctk.CTkProgressBar(self, mode="indeterminate", width=140, height=6, progress_color=THEME["accent"], fg_color=THEME["card_alt"])
        self._base, self._n, self._job, self._running = "", 0, None, False

    def start(self, message="Working"):
        self._base, self._running = message, True
        self.bar.pack(side="left")
        self.bar.start()
        self._tick()

    def message(self, msg: str):
        self._base = msg.rstrip(".")

    def _tick(self):
        if not self._running:
            return
        self._n = (self._n + 1) % 4
        self.text.configure(text=self._base + "." * self._n)
        self._job = self.after(350, self._tick)

    def stop(self, final_text=""):
        self._running = False
        if self._job:
            self.after_cancel(self._job)
        self.bar.stop()
        self.bar.pack_forget()
        self.text.configure(text=final_text)


class ProbBar(ctk.CTkFrame):
    def __init__(self, master, label: str, color: str):
        super().__init__(master, fg_color="transparent")
        self.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(self, text=label, width=110, anchor="w", font=font(12), text_color=THEME["muted"]).grid(row=0, column=0)
        self.bar = ctk.CTkProgressBar(self, height=12, corner_radius=6, progress_color=color, fg_color=THEME["card_alt"])
        self.bar.grid(row=0, column=1, sticky="ew", padx=8)
        self.bar.set(0)
        self.val = ctk.CTkLabel(self, text="-", width=60, anchor="e", font=font(13, "bold"), text_color=THEME["text"])
        self.val.grid(row=0, column=2)

    def set(self, p: float):
        self.bar.set(max(0, min(1, p)))
        self.val.configure(text=f"{p * 100:.1f}%")


class KeyValueList(ctk.CTkFrame):
    def __init__(self, master, **kw):
        super().__init__(master, fg_color="transparent", **kw)
        self.grid_columnconfigure(1, weight=1)
        self._row = 0

    def clear(self):
        for w in self.winfo_children():
            w.destroy()
        self._row = 0

    def add(self, key: str, value: str, color: str | None = None, wrap: int = 420):
        ctk.CTkLabel(self, text=key, anchor="nw", font=font(12), text_color=THEME["muted"], width=170, justify="left").grid(row=self._row, column=0, sticky="nw", pady=2)
        ctk.CTkLabel(self, text=str(value), anchor="nw", font=font(12, "bold"), text_color=color or THEME["text"], justify="left", wraplength=wrap).grid(row=self._row, column=1, sticky="nw", pady=2, padx=(6, 0))
        self._row += 1


def error_dialog(parent, title: str, message: str):
    """Modal, themed message dialog (never blocks worker threads)."""
    from tkinter import messagebox
    messagebox.showerror(title, message, parent=parent)


def info_dialog(parent, title: str, message: str):
    from tkinter import messagebox
    messagebox.showinfo(title, message, parent=parent)


def parse_dnd_paths(root: tk.Misc, data: str) -> list[str]:
    """Split a tkdnd drop payload (paths with spaces are wrapped in braces)."""
    return list(root.tk.splitlist(data))
