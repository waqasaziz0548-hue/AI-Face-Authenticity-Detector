"""Evaluate the classifier on YOUR labelled images and report real metrics.

Folder layout:   test_data/real/*.jpg   (genuine photos)     test_data/ai/*.png   (AI-generated faces)
Run:             python scripts/evaluate_model.py --data test_data
Outputs:         reports/evaluation_<timestamp>.{json,csv,png}

No number is ever produced without running the model. Use a test set that is separate from anything the
model could have trained on, and report the dataset size and sources alongside the metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.ai_classifier import AIClassifier  # noqa: E402
from app.core.face_detector import create_detector  # noqa: E402
from app.core.prediction_engine import PredictionEngine  # noqa: E402
from app.utils.config import CAT_AI, CAT_REAL, REPORTS_DIR, SUPPORTED_EXTENSIONS, Settings  # noqa: E402
from app.utils.metrics import AI, REAL, UNC, compute_metrics  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="test_data")
    ap.add_argument("--threshold", type=float, default=None, help="confidence threshold (default: from settings)")
    ap.add_argument("--model", default=None, help="Hugging Face model id (default: from settings)")
    ap.add_argument("--limit", type=int, default=0, help="max images per class (0 = all)")
    a = ap.parse_args()

    s = Settings.load()
    if a.threshold:
        s.confidence_threshold = a.threshold
    if a.model:
        s.model_id = a.model
    root = Path(a.data)
    files: list[tuple[Path, str]] = []
    for label in (REAL, AI):
        imgs = sorted(p for p in (root / label).glob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
        files += [(p, label) for p in (imgs[: a.limit] if a.limit else imgs)]
    n_real = sum(1 for _, t in files if t == REAL)
    if not files or n_real == 0 or n_real == len(files):
        print(f"Need images in BOTH {root / 'real'} and {root / 'ai'}.", file=sys.stderr)
        return 2

    clf = AIClassifier(s.model_id)
    clf.load()
    engine = PredictionEngine(s, create_detector(s.face_detector, s.face_min_size), clf)
    rows, truth, pred, failed = [], [], [], 0
    for i, (p, t) in enumerate(files, 1):
        try:
            r = engine.analyze(p, run_forensic=False)
        except Exception as exc:
            failed += 1
            rows.append({"file": str(p), "truth": t, "pred": "ERROR", "ai_prob": "", "faces": "", "error": str(exc)})
            print(f"[{i}/{len(files)}] FAILED {p.name}: {exc}")
            continue
        pr = AI if r.category == CAT_AI else REAL if r.category == CAT_REAL else UNC
        truth.append(t)
        pred.append(pr)
        rows.append({"file": str(p), "truth": t, "pred": pr, "ai_prob": round(r.ai_prob, 4), "faces": r.num_faces, "error": ""})
        print(f"[{i}/{len(files)}] {p.name}: truth={t} pred={pr} p_ai={r.ai_prob:.3f}")

    m = compute_metrics(truth, pred)
    REPORTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = REPORTS_DIR / f"evaluation_{stamp}"
    summary = {"model": s.model_id, "threshold": s.confidence_threshold, "images": len(files), "failed": failed,
               "metrics": m.as_dict(), "model_info": {"labels": clf.info.labels, "device": clf.info.device, "revision": clf.info.revision}}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(5, 4), dpi=140)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    grid = [[m.tp, m.fn, m.inconclusive_ai], [m.fp, m.tn, m.inconclusive_real]]
    ax.imshow(grid, cmap="Blues")
    for y in range(2):
        for x in range(3):
            ax.text(x, y, grid[y][x], ha="center", va="center", fontsize=14, color="black")
    ax.set_xticks(range(3), ["Pred AI", "Pred Real", "Inconclusive"])
    ax.set_yticks(range(2), ["Actual AI", "Actual Real"])
    ax.set_title(f"Confusion matrix (n={m.n}, threshold {s.confidence_threshold:.2f})", fontsize=10)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")

    f2 = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"
    print("\n=== Results (positive class = AI-generated) ===")
    print(f"Images evaluated: {m.n}   failed to process: {failed}")
    print(f"Confusion matrix:  TP={m.tp}  FN={m.fn}  FP={m.fp}  TN={m.tn}  Inconclusive(AI/Real)={m.inconclusive_ai}/{m.inconclusive_real}")
    print(f"Accuracy (decisive only): {f2(m.accuracy_decisive)}   Accuracy (inconclusive = wrong): {f2(m.accuracy_strict)}")
    print(f"Precision: {f2(m.precision)}   Recall: {f2(m.recall)}   F1: {f2(m.f1)}   Inconclusive rate: {f2(m.inconclusive_rate)}")
    print(f"Saved: {out}.json / .csv / .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
