"""Dark-themed ttk.Treeview with scrollbars."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import customtkinter as ctk

from app.utils.config import THEME

_styled = False


def _init_style(root):
    global _styled
    if _styled:
        return
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure("Dark.Treeview", background=THEME["card"], fieldbackground=THEME["card"], foreground=THEME["text"],
                 rowheight=28, borderwidth=0, relief="flat", font=("Segoe UI", 10), bordercolor=THEME["card"],
                 lightcolor=THEME["card"], darkcolor=THEME["card"])
    st.layout("Dark.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])  # no focus ring / outer border
    st.configure("Dark.Treeview.Heading", background=THEME["card_alt"], foreground=THEME["text"], relief="flat",
                 font=("Segoe UI", 10, "bold"), padding=6)
    st.map("Dark.Treeview", background=[("selected", THEME["accent"])], foreground=[("selected", "white")])
    st.map("Dark.Treeview.Heading", background=[("active", THEME["border"])])
    st.configure("Vertical.TScrollbar", background=THEME["border"], troughcolor=THEME["card"], bordercolor=THEME["card"],
                 lightcolor=THEME["border"], darkcolor=THEME["border"], arrowcolor=THEME["muted"], gripcount=0, relief="flat")
    st.map("Vertical.TScrollbar", background=[("active", THEME["accent"])])
    _styled = True


class DataTable(ctk.CTkFrame):
    """columns: list of (id, heading, width, anchor)."""

    def __init__(self, master, columns, height=10, selectmode="extended"):
        super().__init__(master, fg_color="transparent")
        _init_style(self.winfo_toplevel())
        self.tree = ttk.Treeview(self, columns=[c[0] for c in columns], show="headings", style="Dark.Treeview",
                                 height=height, selectmode=selectmode)
        for cid, title, width, anchor in columns:
            self.tree.heading(cid, text=title)
            self.tree.column(cid, width=width, minwidth=40, anchor=anchor, stretch=True)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        for name, color in (("ai", THEME["ai"]), ("real", THEME["real"]), ("uncertain", THEME["uncertain"]), ("failed", THEME["danger"])):
            self.tree.tag_configure(name, foreground=color)

    def clear(self):
        self.tree.delete(*self.tree.get_children())

    def add(self, values, iid=None, tag=None):
        self.tree.insert("", "end", iid=iid, values=values, tags=(tag,) if tag else ())

    def update_row(self, iid, values, tag=None):
        self.tree.item(iid, values=values, tags=(tag,) if tag else ())

    def selected(self) -> list[str]:
        return list(self.tree.selection())


def category_tag(category: str) -> str:
    return {"AI-Generated": "ai", "Real Human": "real", "Inconclusive": "uncertain"}.get(category, "")
