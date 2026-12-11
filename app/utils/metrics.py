"""Classification metrics (NumPy-free, no scikit-learn needed). Positive class = AI-generated."""
from __future__ import annotations

from dataclasses import dataclass

AI, REAL, UNC = "ai", "real", "uncertain"


@dataclass
class Metrics:
    n: int
    tp: int
    fp: int
    tn: int
    fn: int
    inconclusive_ai: int  # AI images the model left inconclusive
    inconclusive_real: int
    accuracy_decisive: float | None  # over decisive predictions only
    accuracy_strict: float | None  # inconclusive counted as wrong
    precision: float | None
    recall: float | None
    f1: float | None
    inconclusive_rate: float | None

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _div(a: float, b: float) -> float | None:
    return a / b if b else None


def compute_metrics(truth: list[str], pred: list[str]) -> Metrics:
    """truth in {'ai','real'}; pred in {'ai','real','uncertain'}."""
    if len(truth) != len(pred):
        raise ValueError("truth and pred must have the same length")
    tp = fp = tn = fn = ia = ir = 0
    for t, p in zip(truth, pred):
        if p == UNC:
            ia += t == AI
            ir += t == REAL
        elif t == AI and p == AI:
            tp += 1
        elif t == REAL and p == AI:
            fp += 1
        elif t == REAL and p == REAL:
            tn += 1
        elif t == AI and p == REAL:
            fn += 1
    n = len(truth)
    decisive = tp + fp + tn + fn
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = _div(2 * prec * rec, prec + rec) if prec is not None and rec is not None else None
    return Metrics(n, tp, fp, tn, fn, ia, ir, _div(tp + tn, decisive), _div(tp + tn, n), prec, rec, f1, _div(ia + ir, n))
