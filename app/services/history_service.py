"""Persists analysis results. Original images are copied to data/images ONLY if the user enabled it."""
from __future__ import annotations

import shutil
from pathlib import Path

from app.core.prediction_engine import AnalysisResult
from app.database.db_manager import DatabaseManager
from app.database.models import DetectionRecord
from app.utils.config import DATA_DIR, Settings


def save_result(db: DatabaseManager, settings: Settings, result: AnalysisResult, source: str = "single",
                batch_id: int | None = None, image_dir: Path | None = None) -> int:
    """Store the result metadata (always) and the image file (only when enabled in Settings)."""
    det_id = db.add_detection(DetectionRecord.from_result(result, source, batch_id))
    if settings.save_images_permanently:
        target = (image_dir or DATA_DIR / "images")
        target.mkdir(parents=True, exist_ok=True)
        dest = target / f"{result.image_hash[:16]}{Path(result.path).suffix.lower()}"
        if not dest.exists():
            shutil.copy2(result.path, dest)
    return det_id
