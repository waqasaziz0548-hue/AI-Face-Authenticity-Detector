import pytest
from PIL import Image

from app.core.image_processor import FaceBox, crop_face, draw_boxes, fit_size, load_image, read_metadata
from app.utils.validators import ValidationError, validate_image_file


def test_valid_image_passes_validation(noise_image):
    info = validate_image_file(noise_image)
    assert (info.width, info.height) == (320, 240) and info.format == "JPEG"


@pytest.mark.parametrize("name", ["a.gif", "a.txt", "a.bmp"])
def test_unsupported_extension_rejected(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b"x" * 100)
    with pytest.raises(ValidationError, match="Unsupported"):
        validate_image_file(p)


def test_corrupt_image_rejected(tmp_path):
    p = tmp_path / "bad.jpg"
    p.write_bytes(b"this is not a jpeg at all")
    with pytest.raises(ValidationError, match="not a valid"):
        validate_image_file(p)


def test_missing_and_empty_files(tmp_path):
    with pytest.raises(ValidationError, match="not found"):
        validate_image_file(tmp_path / "nope.png")
    e = tmp_path / "e.png"
    e.write_bytes(b"")
    with pytest.raises(ValidationError, match="empty"):
        validate_image_file(e)


def test_oversized_file_rejected(noise_image):
    with pytest.raises(ValidationError, match="limit"):
        validate_image_file(noise_image, max_mb=0.001)


def test_tiny_image_rejected(tmp_path):
    p = tmp_path / "t.png"
    Image.new("RGB", (10, 10)).save(p)
    with pytest.raises(ValidationError, match="too small"):
        validate_image_file(p)


def test_load_image_downscales_and_converts(tmp_path):
    p = tmp_path / "big.png"
    Image.new("RGBA", (3000, 1500), (255, 0, 0, 128)).save(p)
    im = load_image(p, max_dimension=1000)
    assert im.mode == "RGB" and max(im.size) == 1000


def test_webp_supported(tmp_path):
    p = tmp_path / "x.webp"
    Image.new("RGB", (64, 64), "blue").save(p)
    assert validate_image_file(p).format == "WEBP"


def test_metadata_fields(noise_image):
    m = read_metadata(noise_image)
    assert m["width"] == 320 and m["height"] == 240 and m["format"] == "JPEG" and "file_size" in m


def test_crop_and_annotate_do_not_mutate_original():
    img = Image.new("RGB", (200, 200), "white")
    box = FaceBox(50, 50, 80, 80)
    crop = crop_face(img, box, margin=0.25)
    assert crop.width == 120 and crop.height == 120
    out = draw_boxes(img, [box], labels={0: "x"})
    assert out.getpixel((50, 100)) != (255, 255, 255) and img.getpixel((50, 100)) == (255, 255, 255)


def test_crop_clamped_at_border():
    crop = crop_face(Image.new("RGB", (100, 100)), FaceBox(0, 0, 50, 50), margin=0.5)
    assert crop.size == (75, 75)


def test_fit_size():
    assert fit_size((400, 200), (100, 100)) == (100, 50)
