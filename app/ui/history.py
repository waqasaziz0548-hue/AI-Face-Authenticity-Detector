"""Detection History: search, filter, sort, view details, delete and export."""
from __future__ import annotations

from tkinter import filedialog, messagebox

import customtkinter as ctk

from app.services.export_service import export_history_csv
from app.ui.components.tables import DataTable, category_tag
from app.ui.components.widgets import Card, KeyValueList, error_dialog, font, heading, info_dialog, primary_button, secondary_button, subtitle
from app.utils.config import THEME

SORTS = {"Date": "analyzed_at", "File name": "filename", "Result": "category", "Confidence": "confidence",
         "AI probability": "ai_prob", "Faces": "num_faces", "Duration": "duration_ms"}


class HistoryPage(ctk.CTkFrame):
    def __init__(self, master, ctx):
        super().__init__(master, fg_color=THEME["bg"])
        self.ctx = ctx
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 6))
        heading(head, "Detection History").pack(anchor="w")
        subtitle(head, "Only metadata is stored (file name, SHA-256 hash, scores). Images are not kept unless enabled in Settings.").pack(anchor="w")

        bar = Card(self)
        bar.grid(row=1, column=0, sticky="ew", padx=28, pady=8)
        r = ctk.CTkFrame(bar, fg_color="transparent")
        r.pack(fill="x", padx=14, pady=12)
        self.search = ctk.CTkEntry(r, placeholder_text="Search file name or hash...", width=240, height=34, fg_color=THEME["bg"], border_color=THEME["border"])
        self.search.pack(side="left")
        self.search.bind("<KeyRelease>", lambda _e: self._debounced())
        self.cat = ctk.CTkOptionMenu(r, values=["All", "AI-Generated", "Real Human", "Inconclusive"], width=130, command=lambda _v: self.refresh(),
                                     fg_color=THEME["card_alt"], button_color=THEME["border"])
        self.cat.pack(side="left", padx=8)
        self.src = ctk.CTkOptionMenu(r, values=["All", "single", "batch"], width=90, command=lambda _v: self.refresh(), fg_color=THEME["card_alt"], button_color=THEME["border"])
        self.src.pack(side="left")
        ctk.CTkLabel(r, text="Sort by", text_color=THEME["muted"], font=font(12)).pack(side="left", padx=(14, 4))
        self.sort = ctk.CTkOptionMenu(r, values=list(SORTS), width=120, command=lambda _v: self.refresh(), fg_color=THEME["card_alt"], button_color=THEME["border"])
        self.sort.pack(side="left")
        self.desc = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(r, text="Newest/highest first", variable=self.desc, command=self.refresh, progress_color=THEME["accent"], font=font(12)).pack(side="left", padx=12)
        secondary_button(r, "Export CSV", self.export, width=100).pack(side="right")
        secondary_button(r, "Clear all", self.clear_all, width=90).pack(side="right", padx=8)
        secondary_button(r, "Delete selected", self.delete_selected, width=120).pack(side="right")

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=2, column=0, sticky="nsew", padx=22, pady=(0, 20))
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)
        card = Card(body)
        card.grid(row=0, column=0, sticky="nsew", padx=6)
        self.table = DataTable(card, [("id", "ID", 45, "center"), ("time", "Date / time", 135, "w"), ("file", "File", 210, "w"), ("cat", "Result", 105, "w"),
                                      ("conf", "Conf.", 55, "e"), ("ai", "AI %", 55, "e"), ("faces", "Faces", 50, "center"), ("ms", "Time (ms)", 75, "e"),
                                      ("src", "Source", 60, "center"), ("hash", "SHA-256", 110, "w")], height=14)
        self.table.pack(fill="both", expand=True, padx=12, pady=(12, 6))
        self.table.tree.bind("<Double-1>", lambda _e: self.view_details())
        foot = ctk.CTkFrame(card, fg_color="transparent")
        foot.pack(fill="x", padx=14, pady=(0, 10))
        self.count = ctk.CTkLabel(foot, text="", font=font(12), text_color=THEME["muted"])
        self.count.pack(side="left")
        ctk.CTkLabel(foot, text="Double-click a row for details", font=font(11), text_color=THEME["muted"]).pack(side="right")
        self._job = None

    def _debounced(self):
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(250, self.refresh)

    def _filters(self):
        return dict(search=self.search.get().strip(), category=self.cat.get(), source=self.src.get())

    def on_show(self):
        self.refresh()

    def refresh(self):
        self._job = None
        f = self._filters()
        rows = self.ctx.db.query(**f, sort_by=SORTS[self.sort.get()], descending=self.desc.get(), limit=1000)
        self.table.clear()
        for r in rows:
            self.table.add((r.id, r.analyzed_at, r.filename, r.category, f"{r.confidence * 100:.0f}%", f"{r.ai_prob * 100:.0f}%", r.num_faces,
                            f"{r.duration_ms:.0f}", r.source, r.image_hash[:10] + "…"), iid=str(r.id), tag=category_tag(r.category))
        total = self.ctx.db.count(**f)
        self.count.configure(text=f"Showing {len(rows)} of {total} matching records" + (" (first 1000)" if total > len(rows) else ""))

    def view_details(self):
        sel = self.table.selected()
        if not sel:
            return
        rec = self.ctx.db.get(int(sel[0]))
        if not rec:
            return
        win = ctk.CTkToplevel(self)
        win.title(f"Detection #{rec.id}")
        win.geometry("560x520")
        win.configure(fg_color=THEME["bg"])
        win.transient(self.winfo_toplevel())
        card = Card(win)
        card.pack(fill="both", expand=True, padx=16, pady=16)
        ctk.CTkLabel(card, text=rec.filename, font=font(16, "bold"), text_color=THEME["text"], wraplength=500, anchor="w", justify="left").pack(anchor="w", padx=16, pady=(14, 8))
        kv = KeyValueList(card)
        kv.pack(fill="x", padx=16)
        for k, v in (("Result", rec.category), ("Model confidence", f"{rec.confidence * 100:.1f}%"), ("AI probability", f"{rec.ai_prob * 100:.1f}%"),
                     ("Real probability", f"{rec.real_prob * 100:.1f}%"), ("Decision threshold", f"{rec.threshold * 100:.0f}%"),
                     ("Faces detected / analysed", f"{rec.num_faces} / {rec.faces_analyzed}" + (" (whole image)" if rec.used_whole_image else "")),
                     ("Analysed at", rec.analyzed_at), ("Duration", f"{rec.duration_ms:.0f} ms"), ("Model", rec.model_id),
                     ("Source", rec.source + (f" (batch #{rec.batch_id})" if rec.batch_id else "")), ("SHA-256", rec.image_hash)):
            kv.add(k, v, wrap=330)
        ctk.CTkLabel(card, text="This is a stored model-based estimate, not proof of authenticity. Re-run the image in New Detection to regenerate a PDF report.",
                     wraplength=500, justify="left", font=font(11), text_color=THEME["muted"]).pack(padx=16, pady=14, anchor="w")
        win.after(100, win.focus)

    def delete_selected(self):
        ids = [int(i) for i in self.table.selected()]
        if not ids:
            info_dialog(self, "Nothing selected", "Select one or more rows first.")
            return
        if messagebox.askyesno("Delete records", f"Delete {len(ids)} selected record(s)?", parent=self):
            self.ctx.db.delete_detections(ids)
            self.refresh()

    def clear_all(self):
        if messagebox.askyesno("Clear history", "Delete ALL detection history and batch records? This cannot be undone.", parent=self):
            self.ctx.db.clear_history()
            self.refresh()

    def export(self):
        rows = self.ctx.db.query(**self._filters(), sort_by=SORTS[self.sort.get()], descending=self.desc.get(), limit=1_000_000)
        if not rows:
            info_dialog(self, "Nothing to export", "No records match the current filters.")
            return
        out = filedialog.asksaveasfilename(parent=self, defaultextension=".csv", filetypes=[("CSV", "*.csv")], initialfile="detection_history.csv")
        if not out:
            return
        try:
            n = export_history_csv(rows, out)
            info_dialog(self, "Exported", f"{n} records saved to:\n{out}")
        except OSError as exc:
            error_dialog(self, "Export failed", str(exc))
