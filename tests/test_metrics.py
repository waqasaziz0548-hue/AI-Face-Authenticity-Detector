import pytest

from app.utils.metrics import compute_metrics


def test_known_confusion_matrix():
    truth = ["ai"] * 4 + ["real"] * 4
    pred = ["ai", "ai", "ai", "real"] + ["real", "real", "ai", "uncertain"]
    m = compute_metrics(truth, pred)
    assert (m.tp, m.fn, m.fp, m.tn, m.inconclusive_real) == (3, 1, 1, 2, 1)
    assert m.precision == pytest.approx(3 / 4) and m.recall == pytest.approx(3 / 4) and m.f1 == pytest.approx(0.75)
    assert m.accuracy_decisive == pytest.approx(5 / 7) and m.accuracy_strict == pytest.approx(5 / 8)
    assert m.inconclusive_rate == pytest.approx(1 / 8)


def test_undefined_metrics_are_none_not_zero():
    m = compute_metrics(["real", "real"], ["real", "real"])
    assert m.precision is None and m.recall is None and m.f1 is None and m.accuracy_decisive == 1.0


def test_length_mismatch():
    with pytest.raises(ValueError):
        compute_metrics(["ai"], [])
