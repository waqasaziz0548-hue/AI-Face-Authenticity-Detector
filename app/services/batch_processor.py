"""Sequential batch analysis with progress callbacks and cancellation (runs in a worker thread)."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.core.ai_classifier import ClassifierError
from app.core.prediction_engine import AnalysisResult, PredictionEngine
from app.database.db_manager import DatabaseManager
from app.services.history_service import save_result
from app.utils.config import Settings
from app.utils.helpers import now_iso

log = logging.getLogger(__name__)


@dataclass
class BatchItem:
    path: str
    result: AnalysisResult | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.result is not None


@dataclass
class BatchResult:
    items: list[BatchItem] = field(default_factory=list)
    duration_ms: float = 0.0
    cancelled: bool = False
    batch_id: int | None = None

    @property
    def succeeded(self) -> int:
        return sum(i.ok for i in self.items)

    @property
    def failed(self) -> int:
        return len(self.items) - self.succeeded


class BatchProcessor:
    """Analyses images one at a time (the model already uses all CPU threads; parallelism would only add RAM)."""

    def __init__(self, engine: PredictionEngine, db: DatabaseManager | None, settings: Settings):
        self.engine, self.db, self.settings = engine, db, settings

    def run(
        self,
        paths: list[str | Path],
        on_progress: Callable[[int, int, BatchItem], None] | None = None,
        cancel: threading.Event | None = None,
        run_forensic: bool = False,
    ) -> BatchResult:
        t0 = time.perf_counter()
        out = BatchResult()
        total = len(paths)
        if self.db:
            out.batch_id = self.db.start_batch(now_iso(), total)
        for n, p in enumerate(paths, 1):
            if cancel and cancel.is_set():
                out.cancelled = True
                break
            item = BatchItem(str(p))
            try:
                item.result = self.engine.analyze(p, run_forensic=run_forensic)
                item.result.annotated = None  # free memory; batch rows only need the numbers
                for fr in item.result.face_results:
                    fr.crop = None
                if self.db:
                    save_result(self.db, self.settings, item.result, "batch", out.batch_id)
            except ClassifierError as exc:
                item.error = f"Model error: {exc}"
                log.error("Batch model error on %s: %s", p, exc)
                out.items.append(item)
                if on_progress:
                    on_progress(n, total, item)
                # a model failure affects every remaining image: stop instead of failing each one
                out.cancelled = True
                break
            except Exception as exc:  # validation errors, unreadable files, no-face with fallback off...
                item.error = str(exc)
                log.warning("Batch item failed %s: %s", p, exc)
            out.items.append(item)
            if on_progress:
                on_progress(n, total, item)
        out.duration_ms = (time.perf_counter() - t0) * 1000
        if self.db and out.batch_id is not None:
            self.db.finish_batch(out.batch_id, now_iso(), out.succeeded, out.failed, out.duration_ms)
        return out
