"""Batch Analysis page: multi-select, progress, per-image results, CSV export."""
from __future__ import annotations

import threading
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk

from app.services.batch_processor import BatchItem, BatchProcessor, BatchResult
from app.services.export_service import export_batch_csv
from app.ui.components.tables import DataTable, category_tag
from app.ui.components.widgets import (Card, KeyValueList, error_dialog, font, heading, info_dialog, parse_dnd_paths,
                                       primary_button, secondary_button, subtitle)
from app.utils.config import SUPPORTED_EXTENSIONS, THEME

FILETYPES = [("Images", " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS)), ("All files", "*.*")]


class BatchPage(ctk.CTkFrame):
    def __init__(self, master, ctx):
        super().__init__(master, fg_color=THEME["bg"])
        self.ctx = ctx
        self.paths: list[str] = []
        self.items: dict[str, BatchItem] = {}
        self.cancel = threading.Event()
        self.running = False
        self.last: BatchResult | None = None
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 6))
        heading(head, "Batch Analysis").pack(anchor="w")
        subtitle(head, "Analyse many images in sequence. Results are saved to the history database and can be exported as CSV.").pack(anchor="w")

        ctl = Card(self)
        ctl.grid(row=1, column=0, sticky="ew", padx=28, pady=8)
        row = ctk.CTkFrame(ctl, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(12, 6))
        secondary_button(row, "Add images...", self.add_files, width=120).pack(side="left")
        secondary_button(row, "Add folder...", self.add_folder, width=120).pack(side="left", padx=8)
        secondary_button(row, "Clear list", self.clear, width=90).pack(side="left")
        self.forensic_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(row, text="Include forensic analysis (slower)", variable=self.forensic_var, font=font(12),
                        fg_color=THEME["accent"]).pack(side="left", padx=18)
        self.export_btn = secondary_button(row, "Export CSV", self.export_csv, width=110, state="disabled")
        self.export_btn.pack(side="right")
        self.cancel_btn = secondary_button(row, "Cancel", self.cancel_run, width=90, state="disabled")
        self.cancel_btn.pack(side="right", padx=8)
        self.start_btn = primary_button(row, "Start analysis", self.start, width=130, state="disabled")
        self.start_btn.pack(side="right")
        prog = ctk.CTkFrame(ctl, fg_color="transparent")
        prog.pack(fill="x", padx=14, pady=(0, 12))
        self.progress = ctk.CTkProgressBar(prog, height=10, progress_color=THEME["accent"], fg_color=THEME["card_alt"])
        self.progress.set(0)
        self.progress.pack(side="left", fill="x", expand=True)
        self.status = ctk.CTkLabel(prog, text="No images selected", font=font(12), text_color=THEME["muted"], width=330, anchor="e")
        self.status.pack(side="right", padx=(10, 0))

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=2, column=0, sticky="nsew", padx=22, pady=(0, 20))
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=1, minsize=280)
        body.grid_rowconfigure(0, weight=1)
        tcard = Card(body)
        tcard.grid(row=0, column=0, sticky="nsew", padx=6)
        self.table = DataTable(tcard, [("file", "File", 200, "w"), ("status", "Status", 80, "w"), ("cat", "Result", 105, "w"),
                                       ("conf", "Conf.", 55, "e"), ("ai", "AI %", 55, "e"), ("faces", "Faces", 50, "center"), ("ms", "ms", 60, "e")],
                               height=12, selectmode="browse")
        self.table.pack(fill="both", expand=True, padx=12, pady=12)
        self.table.tree.bind("<<TreeviewSelect>>", lambda _e: self._show_detail())
        dcard = Card(body)
        dcard.grid(row=0, column=1, sticky="nsew", padx=6)
        ctk.CTkLabel(dcard, text="Selected result", font=font(14, "bold"), text_color=THEME["text"]).pack(anchor="w", padx=14, pady=(12, 4))
        self.detail = KeyValueList(dcard)
        self.detail.pack(fill="x", padx=12)
        if getattr(ctx.window, "dnd_ok", False):
            from tkinterdnd2 import DND_FILES
            tcard.drop_target_register(DND_FILES)
            tcard.dnd_bind("<<Drop>>", self._on_drop)

    # ---- selection
    def _on_drop(self, event):
        self._add([p for p in parse_dnd_paths(self, event.data)])
        return event.action

    def add_files(self):
        files = filedialog.askopenfilenames(parent=self, title="Select images", filetypes=FILETYPES)
        self._add(list(files))

    def add_folder(self):
        d = filedialog.askdirectory(parent=self, title="Select a folder of images")
        if d:
            self._add([str(p) for p in sorted(Path(d).iterdir()) if p.suffix.lower() in SUPPORTED_EXTENSIONS])

    def _add(self, paths):
        if self.running:
            return
        for p in paths:
            pp = Path(p)
            if pp.is_dir():
                paths_in = [str(x) for x in sorted(pp.iterdir()) if x.suffix.lower() in SUPPORTED_EXTENSIONS]
                self._add(paths_in)
                continue
            if p not in self.paths and pp.suffix.lower() in SUPPORTED_EXTENSIONS:
                self.paths.append(p)
                self.table.add((pp.name, "queued", "", "", "", "", ""), iid=str(len(self.paths) - 1))
        self._update_ready()

    def clear(self):
        if self.running:
            return
        self.paths, self.items, self.last = [], {}, None
        self.table.clear()
        self.detail.clear()
        self.progress.set(0)
        self.export_btn.configure(state="disabled")
        self._update_ready()

    def _update_ready(self):
        n = len(self.paths)
        self.start_btn.configure(state="normal" if n and not self.running else "disabled")
        self.status.configure(text=f"{n} image{'s' if n != 1 else ''} ready" if n else "No images selected")

    # ---- run
    def start(self):
        if self.running or not self.paths:
            return
        self.running = True
        self.cancel.clear()
        self.items = {}
        for i, p in enumerate(self.paths):
            self.table.update_row(str(i), (Path(p).name, "queued", "", "", "", "", ""))
        for b, st in ((self.start_btn, "disabled"), (self.cancel_btn, "normal"), (self.export_btn, "disabled")):
            b.configure(state=st)
        self.progress.set(0)
        paths = list(self.paths)
        proc = BatchProcessor(self.ctx.engine, self.ctx.db, self.ctx.settings)
        forensic = self.forensic_var.get()
        self.ok = self.bad = 0
        self.ctx.runner.run(lambda progress: proc.run(paths, on_progress=lambda n, t, it: progress(n, t, it), cancel=self.cancel, run_forensic=forensic),
                            on_done=self._finished, on_error=self._failed, on_progress=self._progress, pass_progress=True)

    def _progress(self, n, total, item: BatchItem):
        idx = n - 1
        self.items[str(idx)] = item
        if item.ok:
            r = item.result
            self.ok += 1
            self.table.update_row(str(idx), (Path(item.path).name, "done", r.category, f"{r.confidence * 100:.0f}%", f"{r.ai_prob * 100:.0f}%",
                                             r.num_faces, f"{r.processing_ms:.0f}"), tag=category_tag(r.category))
        else:
            self.bad += 1
            self.table.update_row(str(idx), (Path(item.path).name, "failed", (item.error or "")[:60], "", "", "", ""), tag="failed")
        self.progress.set(n / total)
        self.status.configure(text=f"{n}/{total} processed · {self.ok} succeeded · {self.bad} failed")

    def _finished(self, res: BatchResult):
        self.running = False
        self.last = res
        self.cancel_btn.configure(state="disabled")
        self.export_btn.configure(state="normal" if res.items else "disabled")
        tail = " · cancelled / stopped" if res.cancelled else ""
        self.status.configure(text=f"Done: {res.succeeded} succeeded · {res.failed} failed · {res.duration_ms / 1000:.1f}s{tail}")
        self._update_ready()
        if res.cancelled and res.items and res.items[-1].error and res.items[-1].error.startswith("Model error"):
            error_dialog(self, "Batch stopped", res.items[-1].error)

    def _failed(self, exc):
        self.running = False
        self.cancel_btn.configure(state="disabled")
        self._update_ready()
        error_dialog(self, "Batch failed", str(exc))

    def cancel_run(self):
        self.cancel.set()
        self.status.configure(text="Cancelling after the current image...")

    # ---- details / export
    def _show_detail(self):
        sel = self.table.selected()
        self.detail.clear()
        if not sel or sel[0] not in self.items:
            return
        it = self.items[sel[0]]
        d = self.detail
        d.add("File", Path(it.path).name, wrap=190)
        if it.ok:
            r = it.result
            d.add("Result", r.category)
            d.add("Confidence", f"{r.confidence * 100:.1f}%")
            d.add("AI probability", f"{r.ai_prob * 100:.1f}%")
            d.add("Real probability", f"{r.real_prob * 100:.1f}%")
            d.add("Faces (detected/used)", f"{r.num_faces} / {r.faces_analyzed}")
            d.add("Time", f"{r.processing_ms:.0f} ms")
            for w in r.warnings:
                d.add("Note", w, color=THEME["uncertain"], wrap=190)
        else:
            d.add("Error", it.error or "unknown", color=THEME["danger"], wrap=190)

    def export_csv(self):
        if not self.last or not self.last.items:
            return
        out = filedialog.asksaveasfilename(parent=self, defaultextension=".csv", filetypes=[("CSV", "*.csv")], initialfile="batch_results.csv")
        if not out:
            return
        try:
            n = export_batch_csv(self.last.items, out)
            info_dialog(self, "Exported", f"{n} rows saved to:\n{out}")
        except OSError as exc:
            error_dialog(self, "Export failed", str(exc))
