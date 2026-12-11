"""Plain data classes mirroring database rows."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DetectionRecord:
    filename: str
    image_hash: str
    analyzed_at: str
    category: str
    confidence: float
    ai_prob: float
    real_prob: float
    num_faces: int
    faces_analyzed: int
    duration_ms: float
    model_id: str
    threshold: float
    source: str = "single"  # "single" | "batch"
    batch_id: int | None = None
    used_whole_image: bool = False
    id: int | None = None

    @classmethod
    def from_result(cls, r, source: str = "single", batch_id: int | None = None) -> "DetectionRecord":
        """Build a record from an AnalysisResult. Only metadata is stored -- never the image itself."""
        return cls(r.filename, r.image_hash, r.analyzed_at, r.category, r.confidence, r.ai_prob, r.real_prob,
                   r.num_faces, r.faces_analyzed, r.processing_ms, r.model_id, r.threshold, source, batch_id,
                   r.used_whole_image)


@dataclass
class BatchRecord:
    started_at: str
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    duration_ms: float = 0.0
    finished_at: str | None = None
    id: int | None = None
