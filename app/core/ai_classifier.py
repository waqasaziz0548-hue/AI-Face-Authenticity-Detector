"""AI-generated vs real image classification using a pretrained Hugging Face model.

Important: ``umm-maybe/AI-image-detector`` is a general AI-image detector, not a face-specific model. Faces
are cropped by a separate detector and the crops are classified; the model's label names are read from the
loaded model's config at runtime and mapped by keyword. If the mapping is ambiguous we raise instead of guessing.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field

from PIL import Image

from app.utils.config import DEFAULT_MODEL_ID

log = logging.getLogger(__name__)

_AI_TOKENS = {"ai", "artificial", "fake", "generated", "synthetic", "deepfake", "aigenerated"}
_REAL_TOKENS = {"human", "real", "authentic", "natural", "genuine", "hum", "realism"}


class ClassifierError(RuntimeError):
    """Model could not be loaded or run."""


class LabelMappingError(ClassifierError):
    """The model's labels could not be mapped unambiguously to AI / real."""


def map_labels(id2label: dict) -> tuple[str, str]:
    """Return (ai_label, real_label) from the model's id2label mapping, or raise LabelMappingError."""
    ai, real = [], []
    for label in id2label.values():
        tokens = set(re.split(r"[^a-z0-9]+", str(label).lower())) - {""}
        is_ai, is_real = bool(tokens & _AI_TOKENS), bool(tokens & _REAL_TOKENS)
        if is_ai and not is_real:
            ai.append(label)
        elif is_real and not is_ai:
            real.append(label)
    if len(id2label) != 2 or len(ai) != 1 or len(real) != 1:
        raise LabelMappingError(
            f"Cannot map model labels {list(id2label.values())} to exactly one 'AI' and one 'real' class. "
            "Choose a binary AI-vs-real model in Settings."
        )
    return ai[0], real[0]


@dataclass
class ClassifierOutput:
    ai_prob: float
    real_prob: float
    raw: dict
    inference_ms: float


@dataclass
class ModelInfo:
    model_id: str
    source: str = ""
    status: str = "Not loaded"
    error: str | None = None
    architecture: str | None = None
    model_type: str | None = None
    labels: dict = field(default_factory=dict)
    ai_label: str | None = None
    real_label: str | None = None
    device: str = "cpu"
    num_params: int | None = None
    input_size: str | None = None
    revision: str | None = None
    load_seconds: float | None = None
    last_inference_ms: float | None = None
    avg_inference_ms: float | None = None
    inference_count: int = 0
    torch_version: str | None = None
    transformers_version: str | None = None
    supported_formats: str = "JPG, JPEG, PNG, WEBP"


class HuggingFaceBackend:
    """Loads a transformers image-classification model once and runs batched inference."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.processor = None
        self.model = None
        self.device = "cpu"
        self.torch = None

    def load(self) -> None:
        try:
            import torch
            import transformers
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError as exc:
            raise ClassifierError(
                f"Missing dependency: {exc.name}. Run: pip install torch transformers"
            ) from exc
        self.torch = torch
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2))))  # leave headroom for the GUI
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForImageClassification.from_pretrained(self.model_id)
        except Exception as exc:  # network, disk, corrupt cache, wrong model type...
            raise ClassifierError(
                f"Could not load model '{self.model_id}': {exc}\n"
                "The first run needs an internet connection to download the model (~100-350 MB, then cached)."
            ) from exc
        self.model.to(self.device).eval()
        self.transformers_version = transformers.__version__

    @property
    def id2label(self) -> dict:
        return dict(self.model.config.id2label)

    def predict_probs(self, images: list[Image.Image]) -> list[dict]:
        torch = self.torch
        inputs = self.processor(images=[i.convert("RGB") for i in images], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
        labels = self.id2label
        return [{labels[i]: p for i, p in enumerate(row)} for row in probs]


class AIClassifier:
    """Thread-safe, load-once classifier wrapper. A custom ``backend`` may be injected (used by unit tests)."""

    CHUNK = 8

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, backend=None):
        self.model_id = model_id
        self._backend = backend
        self._injected = backend is not None
        self._lock = threading.Lock()
        self._times: list[float] = []
        self.info = ModelInfo(model_id=model_id, source=f"https://huggingface.co/{model_id}")

    @property
    def is_loaded(self) -> bool:
        return self.info.status == "Loaded"

    def load(self) -> ModelInfo:
        """Load the model once. Safe to call repeatedly and from worker threads."""
        with self._lock:
            if self.is_loaded:
                return self.info
            self.info.status, self.info.error = "Loading...", None
            t0 = time.perf_counter()
            try:
                if self._backend is None:
                    self._backend = HuggingFaceBackend(self.model_id)
                if not self._injected:
                    self._backend.load()
                labels = self._backend.id2label
                self.info.ai_label, self.info.real_label = map_labels(labels)
                self.info.labels = labels
                self._fill_info()
                self.info.load_seconds = round(time.perf_counter() - t0, 2)
                self.info.status = "Loaded"
                log.info("Model %s loaded on %s", self.model_id, self.info.device)
            except Exception as exc:
                self.info.status, self.info.error = "Failed", str(exc)
                if not self._injected:
                    self._backend = None
                log.exception("Model load failed")
                raise
            return self.info

    def _fill_info(self) -> None:
        b = self._backend
        self.info.device = getattr(b, "device", "cpu")
        model = getattr(b, "model", None)
        if model is not None:
            cfg = model.config
            self.info.model_type = getattr(cfg, "model_type", None)
            archs = getattr(cfg, "architectures", None)
            self.info.architecture = ", ".join(archs) if archs else type(model).__name__
            self.info.num_params = sum(p.numel() for p in model.parameters())
            self.info.revision = getattr(cfg, "_commit_hash", None)
        proc = getattr(b, "processor", None)
        size = getattr(proc, "size", None)
        if size:
            self.info.input_size = str(size)
        self.info.torch_version = getattr(getattr(b, "torch", None), "__version__", None)
        self.info.transformers_version = getattr(b, "transformers_version", None)

    def predict_batch(self, images: list[Image.Image]) -> list[ClassifierOutput]:
        if not images:
            return []
        if not self.is_loaded:
            self.load()
        outputs: list[ClassifierOutput] = []
        for i in range(0, len(images), self.CHUNK):
            chunk = images[i : i + self.CHUNK]
            with self._lock:
                t0 = time.perf_counter()
                try:
                    raws = self._backend.predict_probs(chunk)
                except Exception as exc:
                    raise ClassifierError(f"Inference failed: {exc}") from exc
                ms = (time.perf_counter() - t0) * 1000 / len(chunk)
            self._record(ms)
            for raw in raws:
                ai, real = float(raw[self.info.ai_label]), float(raw[self.info.real_label])
                total = ai + real or 1.0
                outputs.append(ClassifierOutput(ai / total, real / total, raw, ms))
        return outputs

    def predict(self, image: Image.Image) -> ClassifierOutput:
        return self.predict_batch([image])[0]

    def _record(self, ms: float) -> None:
        self._times.append(ms)
        self._times = self._times[-200:]
        self.info.inference_count += 1
        self.info.last_inference_ms = round(ms, 1)
        self.info.avg_inference_ms = round(sum(self._times) / len(self._times), 1)


def decide(ai_prob: float, threshold: float) -> tuple[str, float]:
    """Map an AI-probability to (category, confidence).

    A result is decisive only if the winning class probability >= ``threshold``; otherwise it is
    Inconclusive. ``confidence`` is the winning class probability -- a model score, not verified accuracy.
    """
    from app.utils.config import CAT_AI, CAT_REAL, CAT_UNCERTAIN

    real_prob = 1.0 - ai_prob
    win = max(ai_prob, real_prob)
    if win < threshold:
        return CAT_UNCERTAIN, win
    return (CAT_AI if ai_prob >= real_prob else CAT_REAL), win
