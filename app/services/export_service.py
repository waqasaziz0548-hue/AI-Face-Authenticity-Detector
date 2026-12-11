"""CSV and image exports."""
from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path

from app.core.prediction_engine import AnalysisResult
from app.database.models import DetectionRecord
from app.services.batch_processor import BatchItem

HISTORY_COLUMNS = ["id", "filename", "image_hash", "analyzed_at", "category", "confidence", "ai_prob", "real_prob",
                   "num_faces", "faces_analyzed", "duration_ms", "model_id", "threshold", "source", "batch_id"]
BATCH_COLUMNS = ["filename", "status", "category", "confidence_pct", "ai_prob_pct", "real_prob_pct", "faces_detected",
                 "faces_analyzed", "processing_ms", "whole_image_fallback", "error"]


def _safe(value):
    """Neutralise spreadsheet formula injection (a filename like '=HYPERLINK(...)' would run in Excel)."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def export_history_csv(records: list[DetectionRecord], path: str | Path) -> int:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig so Excel reads it correctly
        w = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in records:
            row = asdict(r)
            row["confidence"], row["ai_prob"], row["real_prob"] = (round(row[k], 4) for k in ("confidence", "ai_prob", "real_prob"))
            row["duration_ms"] = round(row["duration_ms"], 1)
            w.writerow({k: _safe(v) for k, v in row.items()})
    return len(records)


def export_batch_csv(items: list[BatchItem], path: str | Path) -> int:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=BATCH_COLUMNS)
        w.writeheader()
        for it in items:
            r = it.result
            w.writerow({k: _safe(v) for k, v in {
                "filename": Path(it.path).name,
                "status": "success" if it.ok else "failed",
                "category": r.category if r else "",
                "confidence_pct": f"{r.confidence * 100:.1f}" if r else "",
                "ai_prob_pct": f"{r.ai_prob * 100:.1f}" if r else "",
                "real_prob_pct": f"{r.real_prob * 100:.1f}" if r else "",
                "faces_detected": r.num_faces if r else "",
                "faces_analyzed": r.faces_analyzed if r else "",
                "processing_ms": f"{r.processing_ms:.0f}" if r else "",
                "whole_image_fallback": ("yes" if r.used_whole_image else "no") if r else "",
                "error": it.error or "",
            }.items()})
    return len(items)


def save_annotated_image(result: AnalysisResult, path: str | Path) -> None:
    if result.annotated is None:
        raise ValueError("This result has no annotated image (batch results do not keep images in memory).")
    result.annotated.save(path)
