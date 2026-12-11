"""Orchestrates validation -> face detection -> classification -> forensics for one image."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image

from app.core.ai_classifier import AIClassifier, decide
from app.core.face_detector import FaceDetector
from app.core.forensic_analyzer import Indicator, run_forensics
from app.core.image_processor import FaceBox, crop_face, draw_boxes, load_image, read_metadata
from app.utils.config import CAT_AI, CAT_REAL, CAT_UNCERTAIN, CATEGORY_COLORS, Settings
from app.utils.helpers import now_iso, sha256_file
from app.utils.validators import ImageInfo, validate_image_file

log = logging.getLogger(__name__)


@dataclass
class FaceResult:
    index: int
    box: FaceBox | None  # None => whole image was classified
    ai_prob: float
    real_prob: float
    category: str
    confidence: float
    inference_ms: float
    crop: Image.Image | None = None


@dataclass
class AnalysisResult:
    filename: str
    path: str
    image_hash: str
    analyzed_at: str
    category: str
    confidence: float
    ai_prob: float
    real_prob: float
    num_faces: int
    faces_analyzed: int
    processing_ms: float
    threshold: float
    model_id: str
    used_whole_image: bool
    face_results: list[FaceResult] = field(default_factory=list)
    indicators: list[Indicator] = field(default_factory=list)
    forensic_extras: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    annotated: Image.Image | None = None
    warnings: list[str] = field(default_factory=list)


class PredictionEngine:
    def __init__(self, settings: Settings, detector: FaceDetector, classifier: AIClassifier):
        self.settings = settings
        self.detector = detector
        self.classifier = classifier

    # --- step 1 (fast, used by the UI preview) -----------------------------------------------------
    def prepare(self, path: str | Path) -> tuple[ImageInfo, Image.Image, list[FaceBox], dict]:
        info = validate_image_file(path, self.settings.max_file_mb)
        img = load_image(path, self.settings.max_dimension)
        faces = self.detector.detect(img)
        meta = read_metadata(path)
        return info, img, faces, meta

    # --- step 2 --------------------------------------------------------------------------------------
    def analyze(
        self,
        path: str | Path,
        selected: set[int] | None = None,
        prepared: tuple | None = None,
        run_forensic: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> AnalysisResult:
        t0 = time.perf_counter()
        say = progress or (lambda _m: None)
        say("Validating and detecting faces...")
        info, img, faces, meta = prepared or self.prepare(path)
        warnings: list[str] = []

        idx = [i for i in range(len(faces)) if selected is None or i in selected]
        used_whole = False
        if faces and not idx:
            raise ValueError("No face is selected for analysis.")
        if faces:
            crops = [crop_face(img, faces[i], self.settings.face_margin) for i in idx]
        elif self.settings.classify_whole_image_if_no_face:
            crops, idx, used_whole = [img], [0], True
            warnings.append(
                "No face was detected, so the whole image was classified. The model is not face-specific; "
                "treat this result with extra caution."
            )
        else:
            raise ValueError("No face detected in this image (whole-image fallback is disabled in Settings).")

        say("Running AI classification...")
        outs = self.classifier.predict_batch(crops)
        thr = self.settings.confidence_threshold
        face_results = []
        for i, crop, out in zip(idx, crops, outs):
            cat, conf = decide(out.ai_prob, thr)
            face_results.append(FaceResult(i, None if used_whole else faces[i], out.ai_prob, out.real_prob,
                                           cat, conf, out.inference_ms, crop))

        ai = sum(r.ai_prob for r in face_results) / len(face_results)
        cat, conf = decide(ai, thr)
        decisive = {r.category for r in face_results if r.category != CAT_UNCERTAIN}
        if len(decisive) > 1:
            warnings.append("Faces in this image received conflicting predictions; the overall value is an average.")

        report = None
        if run_forensic:
            say("Running forensic analysis...")
            report = run_forensics(img, str(path), meta, original_size=(info.width, info.height))

        labels = {r.index: r.category for r in face_results if r.box is not None}
        colors = {r.index: CATEGORY_COLORS[r.category] for r in face_results if r.box is not None}
        annotated = draw_boxes(img, faces, set(idx), labels, colors) if faces else img.copy()

        return AnalysisResult(
            filename=Path(path).name, path=str(path), image_hash=sha256_file(path), analyzed_at=now_iso(),
            category=cat, confidence=conf, ai_prob=ai, real_prob=1 - ai, num_faces=len(faces),
            faces_analyzed=0 if used_whole else len(face_results),
            processing_ms=(time.perf_counter() - t0) * 1000, threshold=thr, model_id=self.classifier.model_id,
            used_whole_image=used_whole, face_results=face_results,
            indicators=report.indicators if report else [], forensic_extras=report.extras if report else {},
            metadata=meta, annotated=annotated, warnings=warnings,
        )
