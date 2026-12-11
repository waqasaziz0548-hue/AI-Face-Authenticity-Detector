import os

import pytest
from PIL import Image

from app.core import ai_classifier
from app.core.ai_classifier import AIClassifier, ClassifierError, LabelMappingError, decide, map_labels
from app.utils.config import CAT_AI, CAT_REAL, CAT_UNCERTAIN
from conftest import FakeBackend

IMG = Image.new("RGB", (64, 64))


# NOTE: these tests use an injected fake backend to test *decision logic and plumbing*.
# Real-model behaviour is covered by the `model` tests below and by scripts/evaluate_model.py.
def test_ai_prediction():
    c = AIClassifier(backend=FakeBackend(0.95))
    out = c.predict(IMG)
    assert decide(out.ai_prob, 0.75) == (CAT_AI, pytest.approx(0.95))


def test_real_prediction():
    out = AIClassifier(backend=FakeBackend(0.05)).predict(IMG)
    cat, conf = decide(out.ai_prob, 0.75)
    assert cat == CAT_REAL and conf == pytest.approx(0.95)


def test_uncertain_prediction_below_threshold():
    assert decide(0.6, 0.75)[0] == CAT_UNCERTAIN
    assert decide(0.4, 0.75)[0] == CAT_UNCERTAIN
    assert decide(0.6, 0.55)[0] == CAT_AI  # configurable threshold


def test_model_loaded_once_and_stats_recorded():
    b = FakeBackend(0.9)
    c = AIClassifier(backend=b)
    c.predict_batch([IMG, IMG, IMG])
    c.predict(IMG)
    assert c.is_loaded and c.info.inference_count == 2 and c.info.avg_inference_ms is not None
    assert c.info.ai_label == "artificial" and c.info.real_label == "human"


def test_probabilities_sum_to_one():
    out = AIClassifier(backend=FakeBackend(0.37)).predict(IMG)
    assert out.ai_prob + out.real_prob == pytest.approx(1.0)


@pytest.mark.parametrize("labels,expected", [
    ({0: "artificial", 1: "human"}, ("artificial", "human")),
    ({0: "REAL", 1: "FAKE"}, ("FAKE", "REAL")),
    ({0: "ai", 1: "human"}, ("ai", "human")),
    ({0: "AI-generated", 1: "Real"}, ("AI-generated", "Real")),
])
def test_label_mapping(labels, expected):
    assert map_labels(labels) == expected


@pytest.mark.parametrize("labels", [{0: "cat", 1: "dog"}, {0: "a", 1: "b", 2: "c"}, {0: "ai", 1: "fake"}])
def test_ambiguous_labels_raise(labels):
    with pytest.raises(LabelMappingError):
        map_labels(labels)


def test_bad_labels_fail_loading():
    c = AIClassifier(backend=FakeBackend(id2label={0: "x", 1: "y"}))
    with pytest.raises(LabelMappingError):
        c.load()
    assert c.info.status == "Failed" and c.info.error


def test_model_loading_failure_is_reported(monkeypatch):
    def boom(self):
        raise ClassifierError("no network")
    monkeypatch.setattr(ai_classifier.HuggingFaceBackend, "load", boom)
    c = AIClassifier("some/model")
    with pytest.raises(ClassifierError, match="no network"):
        c.predict(IMG)
    assert c.info.status == "Failed" and "no network" in c.info.error


def test_inference_failure_wrapped():
    class Bad(FakeBackend):
        def predict_probs(self, images):
            raise RuntimeError("oom")
    with pytest.raises(ClassifierError, match="Inference failed"):
        AIClassifier(backend=Bad()).predict(IMG)


@pytest.mark.model
@pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 to run real-model tests")
def test_real_model_inference_runs():
    c = AIClassifier()
    out = c.predict(Image.new("RGB", (224, 224), "gray"))
    assert 0 <= out.ai_prob <= 1 and out.ai_prob + out.real_prob == pytest.approx(1)
    assert c.info.labels and c.info.device in ("cpu", "cuda")
