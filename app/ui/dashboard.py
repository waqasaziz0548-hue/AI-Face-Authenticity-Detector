"""Dashboard: headline statistics, recent activity and model status."""
from __future__ import annotations

import customtkinter as ctk

from app.ui.components.charts import ChartCanvas, empty_note, style_axes
from app.ui.components.tables import DataTable, category_tag
from app.ui.components.widgets import Card, StatCard, font, heading, primary_button, secondary_button, subtitle
from app.utils.config import CAT_AI, CAT_REAL, CAT_UNCERTAIN, CATEGORY_COLORS, THEME


class DashboardPage(ctk.CTkFrame):
    def __init__(self, master, ctx):
        super().__init__(master, fg_color=THEME["bg"])
        self.ctx = ctx
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 4))
        head.grid_columnconfigure(0, weight=1)
        heading(head, "Dashboard").grid(row=0, column=0, sticky="w")
        subtitle(head, "Overview of your image authenticity analyses (model-based estimates, not proof).").grid(row=1, column=0, sticky="w")
        primary_button(head, "+  New Detection", lambda: ctx.window.show("detection"), width=160).grid(row=0, column=1, rowspan=2)

        grid = ctk.CTkFrame(self, fg_color="transparent")
        grid.grid(row=1, column=0, sticky="ew", padx=22, pady=10)
        self.cards = {
            "total": StatCard(grid, "Images analysed", "0", THEME["accent"]),
            "ai": StatCard(grid, "AI-generated detected", "0", THEME["ai"]),
            "real": StatCard(grid, "Real faces detected", "0", THEME["real"]),
            "unc": StatCard(grid, "Inconclusive", "0", THEME["uncertain"]),
            "time": StatCard(grid, "Avg. analysis time", "-", "#9B51E0"),
            "model": StatCard(grid, "Model status", "Loading", "#56CCF2"),
        }
        for i, c in enumerate(self.cards.values()):
            grid.grid_columnconfigure(i % 3, weight=1, uniform="s")
            c.grid(row=i // 3, column=i % 3, sticky="ew", padx=6, pady=6)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=2, column=0, sticky="nsew", padx=22, pady=(0, 20))
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        recent = Card(body)
        recent.grid(row=0, column=0, sticky="nsew", padx=6)
        top = ctk.CTkFrame(recent, fg_color="transparent")
        top.pack(fill="x", padx=16, pady=(14, 6))
        ctk.CTkLabel(top, text="Recent detection activity", font=font(15, "bold"), text_color=THEME["text"]).pack(side="left")
        secondary_button(top, "View all", lambda: ctx.window.show("history"), width=80).pack(side="right")
        self.table = DataTable(recent, [("time", "Time", 90, "w"), ("file", "File", 130, "w"), ("cat", "Result", 95, "w"),
                                        ("conf", "Conf.", 50, "e"), ("faces", "Faces", 45, "center")], height=9)
        self.table.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        dist = Card(body)
        dist.grid(row=0, column=1, sticky="nsew", padx=6)
        ctk.CTkLabel(dist, text="Prediction distribution", font=font(15, "bold"), text_color=THEME["text"]).pack(anchor="w", padx=16, pady=(14, 0))
        self.chart = ChartCanvas(dist, (3.6, 3.2))
        self.chart.pack(fill="both", expand=True, padx=8, pady=8)
        self.on_model_changed()

    def on_show(self):
        s = self.ctx.db.summary()
        by = s["by_category"]
        self.cards["total"].set(str(s["total"]), f"avg. model confidence {s['avg_confidence'] * 100:.0f}%" if s["total"] else "no analyses yet")
        self.cards["ai"].set(str(by.get(CAT_AI, 0)))
        self.cards["real"].set(str(by.get(CAT_REAL, 0)))
        self.cards["unc"].set(str(by.get(CAT_UNCERTAIN, 0)))
        self.cards["time"].set(f"{s['avg_ms'] / 1000:.2f} s" if s["total"] else "-", "per image, incl. forensics" if s["total"] else "")
        self.table.clear()
        for r in self.ctx.db.query(limit=10):
            self.table.add((r.analyzed_at[5:16], r.filename, r.category, f"{r.confidence * 100:.0f}%", r.num_faces), tag=category_tag(r.category))
        fig = self.chart.fig
        fig.clear()
        ax = fig.add_subplot(111)
        vals = [by.get(c, 0) for c in (CAT_AI, CAT_REAL, CAT_UNCERTAIN)]
        if sum(vals):
            ax.set_facecolor(THEME["card"])
            wedges, _t, autot = ax.pie(vals, colors=[CATEGORY_COLORS[c] for c in (CAT_AI, CAT_REAL, CAT_UNCERTAIN)],
                                       autopct=lambda p: f"{p:.0f}%" if p > 0 else "", startangle=90, pctdistance=0.78,
                                       wedgeprops=dict(width=0.42, edgecolor=THEME["card"]), textprops=dict(color="white", fontsize=9))
            ax.legend(wedges, ["AI-generated", "Real", "Inconclusive"], loc="lower center", ncol=3, frameon=False,
                      labelcolor=THEME["muted"], fontsize=8, bbox_to_anchor=(0.5, -0.08))
        else:
            style_axes(ax)
            empty_note(ax)
        self.chart.draw()

    def on_model_changed(self):
        info = self.ctx.classifier.info
        txt = {"Loaded": "Ready", "Failed": "Error", "Loading...": "Loading"}.get(info.status, info.status)
        self.cards["model"].set(txt, f"{info.device.upper()} · {info.model_id.split('/')[-1]}" if info.status == "Loaded" else ("See Model Information" if info.error else ""))
