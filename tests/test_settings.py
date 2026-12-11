from app.utils.config import Settings


def test_roundtrip_and_clamping(tmp_path):
    p = tmp_path / "s.json"
    s = Settings(confidence_threshold=5, max_dimension=10, face_min_size=1, face_margin=-3)
    s.save(p)
    t = Settings.load(p)
    assert t.confidence_threshold == 0.99 and t.max_dimension == 256 and t.face_min_size == 20 and t.face_margin == 0.0


def test_corrupt_settings_file_falls_back_to_defaults(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{not json")
    assert Settings.load(p).confidence_threshold == Settings().confidence_threshold


def test_privacy_default_off():
    assert Settings().save_images_permanently is False
