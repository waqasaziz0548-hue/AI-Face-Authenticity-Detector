import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def face_photo(tmp_path_factory) -> Path:
    """A real photograph containing one frontal face (scikit-image's bundled astronaut portrait)."""
    skimage_data = pytest.importorskip("skimage.data")
    p = tmp_path_factory.mktemp("img") / "face.png"
    Image.fromarray(skimage_data.astronaut()).save(p)
    return p


@pytest.fixture(scope="session")
def two_face_photo(face_photo, tmp_path_factory) -> Path:
    im = Image.open(face_photo).convert("RGB")
    canvas = Image.new("RGB", (im.width * 2 + 40, im.height), "white")
    canvas.paste(im, (0, 0))
    canvas.paste(im, (im.width + 40, 0))
    p = tmp_path_factory.mktemp("img2") / "two.png"
    canvas.save(p)
    return p


@pytest.fixture
def noise_image(tmp_path) -> Path:
    rng = np.random.default_rng(0)
    p = tmp_path / "noise.jpg"
    Image.fromarray(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)).save(p, quality=85)
    return p


class FakeBackend:
    """Test double for the Hugging Face backend: returns fixed probabilities (used only to test decision logic)."""

    def __init__(self, ai_prob=0.9, id2label=None):
        self.ai_prob = ai_prob
        self.id2label = id2label or {0: "artificial", 1: "human"}
        self.device = "cpu"
        self.calls = 0

    def predict_probs(self, images):
        self.calls += 1
        return [{self.id2label[0]: self.ai_prob, self.id2label[1]: 1 - self.ai_prob} for _ in images]
