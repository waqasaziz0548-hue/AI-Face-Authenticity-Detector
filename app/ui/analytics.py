"""Analytics dashboard (Matplotlib)."""
from __future__ import annotations

import customtkinter as ctk
import numpy as np

from app.ui.components.charts import ChartCanvas, empty_note, style_axes
from app.ui.components.widgets import Card, font, heading, secondary_button, subtitle
from app.utils.config import CAT_AI, CAT_REAL, CAT_UNCERTAIN, CATEGORY_COLORS, THEME

ORDER = (CAT_AI, CAT_REAL, CAT_UNCERTAIN)


class AnalyticsPage(ctk.CTkFrame):
    def __init__(self, master, ctx):
        super().__init__(master, fg_color=THEME["bg"])
        self.ctx = ctx
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 6))
        head.grid_columnconfigure(0, weight=1)
        heading(head, "Analytics").grid(row=0, column=0, sticky="w")
        subtitle(head, "Trends across stored analyses. Distributions describe model outputs, not ground truth.").grid(row=1, column=0, sticky="w")
        secondary_button(head, "Refresh", self.on_show, width=90).grid(row=0, column=1, rowspan=2)
        card = Card(self)
        card.grid(row=1, column=0, sticky="nsew", padx=28, pady=(8, 20))
        self.chart = ChartCanvas(card, (11, 6.4))
        self.chart.pack(fill="both", expand=True, padx=8, pady=8)

    def on_show(self):
        db = self.ctx.db
        fig = self.chart.fig
        fig.clear()
        gs = fig.add_gridspec(2, 3)
        summary = db.summary()
        by = summary["by_category"]

        ax = fig.add_subplot(gs[0, 0])
        style_axes(ax, "AI vs Real prediction distribution")
        vals = [by.get(c, 0) for c in ORDER]
        if sum(vals):
            bars = ax.bar(["AI", "Real", "Inconcl."], vals, color=[CATEGORY_COLORS[c] for c in ORDER])
            ax.bar_label(bars, color=THEME["text"], fontsize=8, padding=2)
        else:
            empty_note(ax)

        ax = fig.add_subplot(gs[0, 1])
        style_axes(ax, "Analyses over time")
        by_day = db.per_day_by_category()
        if by_day:
            days = list(by_day)
            bottom = np.zeros(len(days))
            for c in ORDER:
                v = np.array([by_day[d].get(c, 0) for d in days], dtype=float)
                ax.bar(range(len(days)), v, bottom=bottom, color=CATEGORY_COLORS[c], label=c)
                bottom += v
            step = max(1, len(days) // 6)
            ax.set_xticks(range(0, len(days), step))
            ax.set_xticklabels([days[i][5:] for i in range(0, len(days), step)], rotation=0)
            ax.legend(frameon=False, labelcolor=THEME["muted"], fontsize=7)
        else:
            empty_note(ax)

        ax = fig.add_subplot(gs[0, 2])
        style_axes(ax, "Model confidence distribution")
        conf = db.confidences()
        if conf:
            ax.hist(np.array(conf) * 100, bins=np.linspace(50, 100, 11), color=THEME["accent"], edgecolor=THEME["card"])
            ax.axvline(self.ctx.settings.confidence_threshold * 100, color="white", linestyle="--", linewidth=0.9)
            ax.set_xlabel("Winning-class probability (%)")
        else:
            empty_note(ax)

        ax = fig.add_subplot(gs[1, 0])
        style_axes(ax, "Batch analysis statistics")
        bs = db.batch_stats()
        recent = list(reversed(bs["recent"]))
        if recent:
            x = np.arange(len(recent))
            ax.bar(x, [b.succeeded for b in recent], color=THEME["real"], label="Succeeded")
            ax.bar(x, [b.failed for b in recent], bottom=[b.succeeded for b in recent], color=THEME["danger"], label="Failed")
            ax.set_xticks(x)
            ax.set_xticklabels([f"#{b.id}" for b in recent])
            ax.set_xlabel("Batch")
            ax.legend(frameon=False, labelcolor=THEME["muted"], fontsize=7)
        else:
            empty_note(ax, "No batches yet")

        ax = fig.add_subplot(gs[1, 1])
        style_axes(ax, "Detection trend: share flagged AI-generated")
        if by_day:
            days = list(by_day)
            share = [100 * by_day[d].get(CAT_AI, 0) / max(1, sum(by_day[d].values())) for d in days]
            ax.plot(range(len(days)), share, marker="o", color=THEME["ai"], linewidth=1.6)
            ax.set_ylim(0, 100)
            ax.set_ylabel("% of that day's analyses")
            step = max(1, len(days) // 6)
            ax.set_xticks(range(0, len(days), step))
            ax.set_xticklabels([days[i][5:] for i in range(0, len(days), step)])
        else:
            empty_note(ax)

        ax = fig.add_subplot(gs[1, 2])
        ax.set_facecolor(THEME["card"])
        ax.axis("off")
        lines = [("Total analyses", f"{summary['total']}"), ("Avg. model confidence", f"{summary['avg_confidence'] * 100:.1f}%" if summary["total"] else "-"),
                 ("Avg. analysis time", f"{summary['avg_ms'] / 1000:.2f} s" if summary["total"] else "-"), ("Batches run", f"{bs['batches']}"),
                 ("Batch images ok / failed", f"{bs['succeeded']} / {bs['failed']}")]
        ax.text(0, 1, "Summary", color=THEME["text"], fontsize=11, fontweight="bold", va="top")
        for i, (k, v) in enumerate(lines):
            ax.text(0, 0.82 - i * 0.14, k, color=THEME["muted"], fontsize=9, va="top")
            ax.text(1, 0.82 - i * 0.14, v, color=THEME["text"], fontsize=9, fontweight="bold", va="top", ha="right")
        self.chart.draw()
