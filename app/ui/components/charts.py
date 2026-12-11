"""Matplotlib helpers themed for the dark navy UI. Uses Figure directly (no pyplot) to stay thread/backend safe."""
from __future__ import annotations

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from app.utils.config import THEME

BG, FG, GRID = THEME["card"], THEME["text"], THEME["border"]


def style_axes(ax, title: str = ""):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=THEME["muted"], labelsize=8)
    ax.xaxis.label.set_color(THEME["muted"])
    ax.yaxis.label.set_color(THEME["muted"])
    ax.grid(color=GRID, alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=FG, fontsize=10, fontweight="bold", pad=8)


def empty_note(ax, text="No data yet"):
    ax.text(0.5, 0.5, text, ha="center", va="center", color=THEME["muted"], fontsize=10, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


class ChartCanvas:
    """A Matplotlib Figure embedded in a Tk widget."""

    def __init__(self, master, figsize=(5, 3), **grid_kw):
        # Pin dpi: Matplotlib >= 3.11 defaults to 200, which would double the widget's requested size.
        self.fig = Figure(figsize=figsize, dpi=100, facecolor=BG, constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=master)
        self.widget = self.canvas.get_tk_widget()
        self.widget.configure(bg=BG, highlightthickness=0, width=int(figsize[0] * 100), height=int(figsize[1] * 100))

    def pack(self, **kw):
        self.widget.pack(**kw)

    def grid(self, **kw):
        self.widget.grid(**kw)

    def draw(self):
        self.canvas.draw_idle()
