import pytest
from PIL import Image

from app.core.ai_classifier import AIClassifier
from app.core.face_detector import HaarFaceDetector
from app.core.forensic_analyzer import run_forensics
from app.core.image_processor import load_image, read_metadata
from app.core.prediction_engine import PredictionEngine
from app.utils.config import CAT_AI, CAT_UNCERTAIN, Settings
from conftest import FakeBackend


def make_engine(ai_prob, **kw):
    s = Settings(face_min_size=40, **kw)
    return PredictionEngine(s, HaarFaceDetector(min_size=40), AIClassifier(backend=FakeBackend(ai_prob)))


def test_single_face_pipeline(face_photo):
    r = make_engine(0.92).analyze(face_photo)
    assert r.num_faces >= 1 and r.faces_analyzed == r.num_faces and not r.used_whole_image
    assert r.category == CAT_AI and r.confidence == pytest.approx(0.92)
    assert r.face_results[0].crop is not None and r.annotated.size == (512, 512)
    assert len(r.indicators) > 10 and r.processing_ms > 0 and len(r.image_hash) == 64


def test_selected_faces_only(two_face_photo):
    eng = make_engine(0.9)
    prepared = eng.prepare(two_face_photo)
    r = eng.analyze(two_face_photo, selected={1}, prepared=prepared)
    assert r.num_faces == 2 and r.faces_analyzed == 1 and r.face_results[0].index == 1


def test_no_selection_raises(two_face_photo):
    with pytest.raises(ValueError, match="selected"):
        make_engine(0.9).analyze(two_face_photo, selected=set())


def test_no_face_falls_back_to_whole_image_with_warning(noise_image):
    r = make_engine(0.9).analyze(noise_image)
    assert r.used_whole_image and r.faces_analyzed == 0 and any("No face" in w for w in r.warnings)


def test_no_face_fallback_disabled(noise_image):
    with pytest.raises(ValueError, match="No face"):
        make_engine(0.9, classify_whole_image_if_no_face=False).analyze(noise_image)


def test_inconclusive(face_photo):
    assert make_engine(0.6).analyze(face_photo).category == CAT_UNCERTAIN


def test_forensics_produces_expected_groups(face_photo):
    img = load_image(face_photo)
    rep = run_forensics(img, str(face_photo), read_metadata(face_photo))
    groups = {i.group for i in rep.indicators}
    assert {"Noise", "Compression", "Resolution", "Colour", "Edges & texture", "Frequency", "Metadata"} <= groups
    assert not any(i.value == "Failed" for i in rep.indicators)
    assert {"ela_map", "spectrum", "rgb_hist", "noise_map"} <= rep.extras.keys()


def test_metadata_generator_keyword_is_detected(tmp_path):
    from PIL.PngImagePlugin import PngInfo
    p = tmp_path / "gen.png"
    info = PngInfo()
    info.add_text("parameters", "a portrait, Steps: 30, Sampler: Euler, Negative prompt: blurry")
    Image.new("RGB", (128, 128), "gray").save(p, pnginfo=info)
    rep = run_forensics(load_image(p), str(p), read_metadata(p))
    ind = next(i for i in rep.indicators if i.key == "ai_tool_meta")
    assert ind.flag == "notable"
