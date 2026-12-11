import pytest

from app.database.db_manager import DatabaseManager
from app.database.models import DetectionRecord


def rec(name="a.jpg", cat="AI-Generated", conf=0.9, ts="2026-12-01 10:00:00", **kw):
    base = dict(filename=name, image_hash="ab" * 32, analyzed_at=ts, category=cat, confidence=conf,
                ai_prob=conf if cat == "AI-Generated" else 1 - conf, real_prob=1 - conf, num_faces=1,
                faces_analyzed=1, duration_ms=120.0, model_id="m", threshold=0.75)
    base.update(kw)
    return DetectionRecord(**base)


@pytest.fixture
def db(tmp_path):
    return DatabaseManager(tmp_path / "t.db")


def test_insert_and_get(db):
    i = db.add_detection(rec())
    got = db.get(i)
    assert got.filename == "a.jpg" and got.category == "AI-Generated" and got.used_whole_image is False


def test_search_filter_sort(db):
    db.add_detection(rec("cat.jpg", "Real Human", 0.8, "2026-12-01 09:00:00"))
    db.add_detection(rec("dog.jpg", "AI-Generated", 0.95, "2026-12-02 09:00:00"))
    db.add_detection(rec("catdog.png", "Inconclusive", 0.55, "2026-12-03 09:00:00"))
    assert [r.filename for r in db.query(search="cat", sort_by="filename", descending=False)] == ["cat.jpg", "catdog.png"]
    assert [r.filename for r in db.query(category="AI-Generated")] == ["dog.jpg"]
    assert db.query(sort_by="confidence")[0].filename == "dog.jpg"
    assert db.count(category="Real Human") == 1 and db.count() == 3


def test_invalid_sort_column_is_ignored_not_injected(db):
    db.add_detection(rec())
    assert len(db.query(sort_by="id; DROP TABLE detections;--")) == 1
    assert db.count() == 1


def test_search_text_is_parameterised(db):
    db.add_detection(rec("x.jpg"))
    assert db.query(search="'; DROP TABLE detections;--") == []
    assert db.count() == 1


def test_summary_and_aggregates(db):
    db.add_detection(rec(cat="AI-Generated", conf=0.9, ts="2026-12-01 10:00:00"))
    db.add_detection(rec(cat="Real Human", conf=0.8, ts="2026-12-01 11:00:00"))
    db.add_detection(rec(cat="Real Human", conf=0.7, ts="2026-12-02 11:00:00", duration_ms=300))
    s = db.summary()
    assert s["total"] == 3 and s["by_category"] == {"AI-Generated": 1, "Real Human": 2}
    assert s["avg_ms"] == pytest.approx((120 + 120 + 300) / 3)
    assert db.per_day() == [("2026-12-01", 2), ("2026-12-02", 1)]
    assert len(db.confidences()) == 3
    assert db.per_day_by_category()["2026-12-01"]["Real Human"] == 1


def test_delete_and_clear(db):
    ids = [db.add_detection(rec(f"{i}.jpg")) for i in range(3)]
    assert db.delete_detections(ids[:2]) == 2 and db.count() == 1
    db.clear_history()
    assert db.count() == 0


def test_batch_lifecycle(db):
    b = db.start_batch("2026-12-01 10:00:00", 5)
    db.finish_batch(b, "2026-12-01 10:01:00", 4, 1, 5000.0)
    st = db.batch_stats()
    assert (st["batches"], st["images"], st["succeeded"], st["failed"]) == (1, 5, 4, 1)


def test_schema_has_no_image_data_column(db):
    with db._conn() as c:
        cols = {r["name"] for r in c.execute("PRAGMA table_info(detections)")}
    assert not ({"image", "image_data", "blob", "path"} & cols)


def test_in_memory_db():
    db = DatabaseManager(":memory:")
    db.add_detection(rec())
    assert db.count() == 1
