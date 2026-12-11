import csv

import pytest
from PIL import Image

from app.core.ai_classifier import AIClassifier, ClassifierError
from app.core.face_detector import HaarFaceDetector
from app.core.prediction_engine import PredictionEngine
from app.database.db_manager import DatabaseManager
from app.services.batch_processor import BatchProcessor
from app.services.export_service import export_batch_csv, export_history_csv, save_annotated_image
from app.services.history_service import save_result
from app.services.report_generator import generate_report
from app.utils.config import Settings
from conftest import FakeBackend


def engine(ai=0.9, settings=None):
    s = settings or Settings(face_min_size=40)
    return PredictionEngine(s, HaarFaceDetector(min_size=40), AIClassifier(backend=FakeBackend(ai))), s


def test_batch_mixed_success_and_failure(tmp_path, face_photo, noise_image):
    eng, s = engine()
    db = DatabaseManager(tmp_path / "b.db")
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"junk")
    progress = []
    res = BatchProcessor(eng, db, s).run([face_photo, bad, noise_image], on_progress=lambda n, t, it: progress.append((n, t, it.ok)))
    assert (res.succeeded, res.failed) == (2, 1) and progress == [(1, 3, True), (2, 3, False), (3, 3, True)]
    assert "not a valid" in res.items[1].error
    assert db.count() == 2 and db.batch_stats()["failed"] == 1 and db.query()[0].source == "batch"
    assert res.items[0].result.annotated is None  # memory released


def test_batch_cancel(tmp_path, face_photo):
    import threading
    eng, s = engine()
    ev = threading.Event()
    ev.set()
    res = BatchProcessor(eng, None, s).run([face_photo], cancel=ev)
    assert res.cancelled and res.items == []


def test_batch_stops_on_model_failure(tmp_path, face_photo, noise_image):
    class Broken(FakeBackend):
        def predict_probs(self, images):
            raise RuntimeError("boom")
    s = Settings(face_min_size=40)
    eng = PredictionEngine(s, HaarFaceDetector(), AIClassifier(backend=Broken()))
    res = BatchProcessor(eng, None, s).run([face_photo, noise_image])
    assert res.cancelled and len(res.items) == 1 and "Model error" in res.items[0].error


def test_csv_exports_and_formula_injection(tmp_path, face_photo):
    eng, s = engine()
    db = DatabaseManager(tmp_path / "c.db")
    r = eng.analyze(face_photo)
    r.filename = "=HYPERLINK(\"http://x\")"
    save_result(db, s, r)
    out = tmp_path / "h.csv"
    assert export_history_csv(db.query(), out) == 1
    row = next(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert row["filename"].startswith("'=") and row["category"] == "AI-Generated"
    from app.services.batch_processor import BatchItem
    out2 = tmp_path / "b.csv"
    export_batch_csv([BatchItem("a.jpg", r), BatchItem("b.jpg", error="bad")], out2)
    rows = list(csv.DictReader(open(out2, encoding="utf-8-sig")))
    assert [x["status"] for x in rows] == ["success", "failed"] and rows[1]["error"] == "bad"


def test_images_not_stored_by_default(tmp_path, face_photo):
    eng, s = engine()
    db = DatabaseManager(tmp_path / "d.db")
    save_result(db, s, eng.analyze(face_photo), image_dir=tmp_path / "imgs")
    assert not (tmp_path / "imgs").exists()
    s2 = Settings(face_min_size=40, save_images_permanently=True)
    save_result(db, s2, eng.analyze(face_photo), image_dir=tmp_path / "imgs")
    assert len(list((tmp_path / "imgs").iterdir())) == 1


def test_annotated_image_export(tmp_path, face_photo):
    r = engine()[0].analyze(face_photo)
    out = tmp_path / "ann.png"
    save_annotated_image(r, out)
    assert Image.open(out).size == r.annotated.size


def test_pdf_report_generation(tmp_path, face_photo):
    eng, _ = engine(0.88)
    eng.classifier.load()
    r = eng.analyze(face_photo)
    out = generate_report(r, eng.classifier.info, tmp_path / "rep.pdf")
    data = out.read_bytes()
    assert data[:5] == b"%PDF-" and len(data) > 20_000


def test_pdf_report_without_faces_or_forensics(tmp_path, noise_image):
    eng, _ = engine(0.5)
    r = eng.analyze(noise_image, run_forensic=False)
    out = generate_report(r, None, tmp_path / "r2.pdf")
    assert out.read_bytes()[:5] == b"%PDF-"
