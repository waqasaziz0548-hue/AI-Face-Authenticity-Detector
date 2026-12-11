import pytest
from PIL import Image

from app.core.face_detector import FaceDetectorError, HaarFaceDetector, create_detector
from app.core.image_processor import load_image


def test_detects_face_in_real_photo(face_photo):
    faces = HaarFaceDetector(min_size=40).detect(load_image(face_photo))
    assert len(faces) >= 1
    assert all(f.w > 0 and f.h > 0 for f in faces)


def test_detects_multiple_faces(two_face_photo):
    faces = HaarFaceDetector(min_size=40).detect(load_image(two_face_photo))
    assert len(faces) == 2
    assert faces[0].x < faces[1].x  # sorted left to right


def test_no_face_returns_empty_list():
    assert HaarFaceDetector().detect(Image.new("RGB", (400, 400), (120, 120, 120))) == []


def test_unknown_detector_name():
    with pytest.raises(FaceDetectorError):
        create_detector("does-not-exist")
