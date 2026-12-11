"""SQLite persistence for detection history (thread-safe: one short-lived connection per call)."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from app.database.models import BatchRecord, DetectionRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    image_hash TEXT NOT NULL,
    analyzed_at TEXT NOT NULL,
    category TEXT NOT NULL,
    confidence REAL NOT NULL,
    ai_prob REAL NOT NULL,
    real_prob REAL NOT NULL,
    num_faces INTEGER NOT NULL,
    faces_analyzed INTEGER NOT NULL DEFAULT 0,
    duration_ms REAL NOT NULL,
    model_id TEXT NOT NULL,
    threshold REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'single',
    batch_id INTEGER,
    used_whole_image INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    total INTEGER NOT NULL DEFAULT 0,
    succeeded INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    duration_ms REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_det_time ON detections(analyzed_at);
CREATE INDEX IF NOT EXISTS idx_det_hash ON detections(image_hash);
"""

SORTABLE = {"id", "filename", "analyzed_at", "category", "confidence", "num_faces", "duration_ms", "ai_prob"}


class DatabaseManager:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = threading.Lock()
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._mem = sqlite3.connect(":memory:", check_same_thread=False) if self.path == ":memory:" else None
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        with self._lock:
            conn = self._mem or sqlite3.connect(self.path, timeout=10)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                if not self._mem:
                    conn.close()

    # --- writes --------------------------------------------------------------------------------------
    def add_detection(self, rec: DetectionRecord) -> int:
        d = asdict(rec)
        d.pop("id")
        d["used_whole_image"] = int(d["used_whole_image"])
        cols = ", ".join(d)
        marks = ", ".join(f":{k}" for k in d)
        with self._conn() as c:
            return c.execute(f"INSERT INTO detections ({cols}) VALUES ({marks})", d).lastrowid

    def start_batch(self, started_at: str, total: int) -> int:
        with self._conn() as c:
            return c.execute("INSERT INTO batches (started_at, total) VALUES (?, ?)", (started_at, total)).lastrowid

    def finish_batch(self, batch_id: int, finished_at: str, succeeded: int, failed: int, duration_ms: float) -> None:
        with self._conn() as c:
            c.execute("UPDATE batches SET finished_at=?, succeeded=?, failed=?, duration_ms=? WHERE id=?",
                      (finished_at, succeeded, failed, duration_ms, batch_id))

    def delete_detections(self, ids: list[int]) -> int:
        if not ids:
            return 0
        with self._conn() as c:
            return c.execute(f"DELETE FROM detections WHERE id IN ({','.join('?' * len(ids))})", ids).rowcount

    def clear_history(self) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM detections")
            c.execute("DELETE FROM batches")

    # --- reads ---------------------------------------------------------------------------------------
    @staticmethod
    def _where(search: str, category: str | None, source: str | None) -> tuple[str, list]:
        clauses, params = [], []
        if search:
            clauses.append("(filename LIKE ? OR image_hash LIKE ?)")
            params += [f"%{search}%", f"{search}%"]
        if category and category != "All":
            clauses.append("category = ?")
            params.append(category)
        if source and source != "All":
            clauses.append("source = ?")
            params.append(source)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    def query(self, search: str = "", category: str | None = None, source: str | None = None,
              sort_by: str = "analyzed_at", descending: bool = True, limit: int = 500, offset: int = 0) -> list[DetectionRecord]:
        if sort_by not in SORTABLE:
            sort_by = "analyzed_at"
        where, params = self._where(search, category, source)
        sql = f"SELECT * FROM detections{where} ORDER BY {sort_by} {'DESC' if descending else 'ASC'}, id DESC LIMIT ? OFFSET ?"
        with self._conn() as c:
            rows = c.execute(sql, [*params, limit, offset]).fetchall()
        return [self._row(r) for r in rows]

    def count(self, search: str = "", category: str | None = None, source: str | None = None) -> int:
        where, params = self._where(search, category, source)
        with self._conn() as c:
            return c.execute(f"SELECT COUNT(*) FROM detections{where}", params).fetchone()[0]

    def get(self, det_id: int) -> DetectionRecord | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM detections WHERE id=?", (det_id,)).fetchone()
        return self._row(r) if r else None

    @staticmethod
    def _row(r: sqlite3.Row) -> DetectionRecord:
        d = dict(r)
        d["used_whole_image"] = bool(d["used_whole_image"])
        return DetectionRecord(**d)

    # --- aggregates ----------------------------------------------------------------------------------
    def summary(self) -> dict:
        with self._conn() as c:
            row = c.execute("SELECT COUNT(*) n, AVG(duration_ms) avg_ms, AVG(confidence) avg_conf FROM detections").fetchone()
            cats = {r["category"]: r["n"] for r in c.execute("SELECT category, COUNT(*) n FROM detections GROUP BY category")}
        return {"total": row["n"], "avg_ms": row["avg_ms"] or 0.0, "avg_confidence": row["avg_conf"] or 0.0, "by_category": cats}

    def per_day(self) -> list[tuple[str, int]]:
        with self._conn() as c:
            return [(r["d"], r["n"]) for r in c.execute(
                "SELECT substr(analyzed_at,1,10) d, COUNT(*) n FROM detections GROUP BY d ORDER BY d")]

    def per_day_by_category(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        with self._conn() as c:
            for r in c.execute("SELECT substr(analyzed_at,1,10) d, category, COUNT(*) n FROM detections GROUP BY d, category ORDER BY d"):
                out.setdefault(r["d"], {})[r["category"]] = r["n"]
        return out

    def confidences(self) -> list[float]:
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT confidence FROM detections")]

    def batch_stats(self) -> dict:
        with self._conn() as c:
            r = c.execute("SELECT COUNT(*) n, COALESCE(SUM(total),0) t, COALESCE(SUM(succeeded),0) s, "
                          "COALESCE(SUM(failed),0) f, COALESCE(AVG(duration_ms),0) ms FROM batches WHERE finished_at IS NOT NULL").fetchone()
            recent = [BatchRecord(**dict(x)) for x in c.execute(
                "SELECT * FROM batches WHERE finished_at IS NOT NULL ORDER BY id DESC LIMIT 10")]
        return {"batches": r["n"], "images": r["t"], "succeeded": r["s"], "failed": r["f"], "avg_ms": r["ms"], "recent": recent}
