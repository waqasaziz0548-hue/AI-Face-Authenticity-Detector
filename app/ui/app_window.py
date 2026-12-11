"""Main window: shared application context, sidebar navigation and page management."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import customtkinter as ctk

from app.core.ai_classifier import AIClassifier
from app.core.face_detector import FaceDetector, create_detector
from app.core.prediction_engine import PredictionEngine
from app.database.db_manager import DatabaseManager
from app.ui.components.icons import icon
from app.ui.components.tasks import TaskRunner
from app.ui.components.widgets import font
from app.utils.config import APP_NAME, APP_VERSION, DB_PATH, THEME, Settings

log = logging.getLogger(__name__)

try:  # optional drag & drop
    from tkinterdnd2 import TkinterDnD
    _DND = True
except ImportError:  # pragma: no cover
    TkinterDnD, _DND = None, False

NAV = [  # (key, label, icon)
    ("dashboard", "Dashboard", "dashboard"),
    ("detection", "New Detection", "detect"),
    ("batch", "Batch Analysis", "batch"),
    ("history", "Detection History", "history"),
    ("analytics", "Analytics", "analytics"),
    ("model", "Model Information", "model"),
    ("settings", "Settings", "settings"),
    ("about", "About Project", "about"),
]


@dataclass
class AppContext:
    """Everything pages need. Pages never construct models themselves, so the model is loaded exactly once."""

    settings: Settings
    db: DatabaseManager
    classifier: AIClassifier
    detector: FaceDetector
    engine: PredictionEngine
    runner: TaskRunner
    window: "MainWindow"

    def rebuild_engine(self, reload_model: bool = False):
        """Apply changed settings (detector size, thresholds are read live by the engine)."""
        self.detector = create_detector(self.settings.face_detector, self.settings.face_min_size)
        if reload_model or self.classifier.model_id != self.settings.model_id:
            self.classifier = AIClassifier(self.settings.model_id)
        self.engine = PredictionEngine(self.settings, self.detector, self.classifier)
        self.window.load_model()


def _base_class():
    if _DND:
        class _Base(ctk.CTk, TkinterDnD.DnDWrapper):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                try:
                    self.TkdndVersion = TkinterDnD._require(self)
                    self.dnd_ok = True
                except Exception as exc:  # native tkdnd library missing
                    log.warning("Drag & drop unavailable: %s", exc)
                    self.dnd_ok = False
        return _Base

    class _Plain(ctk.CTk):
        dnd_ok = False
    return _Plain


class MainWindow(_base_class()):  # type: ignore[misc]
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title(f"{APP_NAME}  v{APP_VERSION}")
        self.geometry("1320x820")
        self.minsize(1100, 700)
        self.configure(fg_color=THEME["bg"])

        settings = Settings.load()
        detector = create_detector(settings.face_detector, settings.face_min_size)
        classifier = AIClassifier(settings.model_id)
        self.ctx = AppContext(settings, DatabaseManager(DB_PATH), classifier, detector,
                              PredictionEngine(settings, detector, classifier), TaskRunner(self), self)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self.container = ctk.CTkFrame(self, fg_color=THEME["bg"], corner_radius=0)
        self.container.grid(row=0, column=1, sticky="nsew")
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        self.pages: dict[str, ctk.CTkFrame] = {}
        self._build_pages()
        self.current = ""
        self.show("dashboard")
        self.load_model()
        self.protocol("WM_DELETE_WINDOW", self._close)

    # --- layout ----------------------------------------------------------------------------------------
    def _build_sidebar(self):
        sb = ctk.CTkFrame(self, width=240, corner_radius=0, fg_color=THEME["sidebar"])
        sb.grid(row=0, column=0, sticky="nsw")
        sb.grid_propagate(False)
        ctk.CTkLabel(sb, text="AI Face", font=font(22, "bold"), text_color=THEME["text"], anchor="w").pack(fill="x", padx=22, pady=(26, 0))
        ctk.CTkLabel(sb, text="Authenticity Detector", font=font(13), text_color=THEME["accent"], anchor="w").pack(fill="x", padx=22, pady=(0, 22))
        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        for key, label, ic in NAV:
            b = ctk.CTkButton(sb, text="  " + label, image=icon(ic, THEME["muted"]), anchor="w", height=42, corner_radius=10,
                              fg_color="transparent", hover_color=THEME["card"], text_color=THEME["muted"], font=font(14),
                              command=lambda k=key: self.show(k))
            b.pack(fill="x", padx=14, pady=2)
            self.nav_buttons[key] = b
        status = ctk.CTkFrame(sb, fg_color=THEME["card"], corner_radius=12)
        status.pack(side="bottom", fill="x", padx=14, pady=16)
        ctk.CTkLabel(status, text="MODEL STATUS", font=font(10, "bold"), text_color=THEME["muted"], anchor="w").pack(fill="x", padx=12, pady=(10, 0))
        row = ctk.CTkFrame(status, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(2, 10))
        self.status_dot = ctk.CTkLabel(row, text="●", text_color=THEME["uncertain"], font=font(14), width=16)
        self.status_dot.pack(side="left")
        self.status_text = ctk.CTkLabel(row, text="Not loaded", font=font(12), text_color=THEME["text"], anchor="w")
        self.status_text.pack(side="left", padx=4)

    def _build_pages(self):
        from app.ui.about import AboutPage
        from app.ui.analytics import AnalyticsPage
        from app.ui.batch import BatchPage
        from app.ui.dashboard import DashboardPage
        from app.ui.detection import DetectionPage
        from app.ui.history import HistoryPage
        from app.ui.model_info import ModelInfoPage
        from app.ui.settings import SettingsPage
        classes = {"dashboard": DashboardPage, "detection": DetectionPage, "batch": BatchPage, "history": HistoryPage,
                   "analytics": AnalyticsPage, "model": ModelInfoPage, "settings": SettingsPage, "about": AboutPage}
        for key, cls in classes.items():
            page = cls(self.container, self.ctx)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[key] = page

    def show(self, key: str):
        for k, b in self.nav_buttons.items():
            active = k == key
            ic = next(i for kk, _l, i in NAV if kk == k)
            b.configure(fg_color=THEME["accent"] if active else "transparent", text_color="white" if active else THEME["muted"],
                        image=icon(ic, "#FFFFFF" if active else THEME["muted"]))
        page = self.pages[key]
        page.tkraise()
        self.current = key
        if hasattr(page, "on_show"):
            page.on_show()

    # --- model lifecycle ---------------------------------------------------------------------------------
    def load_model(self):
        """Load the model once in the background; pages read ctx.classifier.info for status."""
        if self.ctx.classifier.is_loaded:
            self._set_status()
            return
        self.status_dot.configure(text_color=THEME["uncertain"])
        self.status_text.configure(text="Loading model...")
        self.ctx.runner.run(self.ctx.classifier.load, on_done=lambda _i: self._on_model(), on_error=lambda e: self._on_model(e))

    def _on_model(self, err: BaseException | None = None):
        self._set_status()
        for p in self.pages.values():
            if hasattr(p, "on_model_changed"):
                p.on_model_changed()

    def _set_status(self):
        info = self.ctx.classifier.info
        ok = info.status == "Loaded"
        self.status_dot.configure(text_color=THEME["real"] if ok else THEME["danger"])
        self.status_text.configure(text=f"Ready ({info.device.upper()})" if ok else "Unavailable")

    def _close(self):
        self.ctx.runner.stop()
        self.destroy()
