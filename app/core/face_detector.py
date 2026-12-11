"""Face detection. Detectors implement ``FaceDetector`` so they can be swapped (e.g. for MediaPipe/YuNet)."""
from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np
from PIL import Image

from app.core.image_processor import FaceBox


class FaceDetectorError(RuntimeError):
    pass


class FaceDetector(ABC):
    name: str = "base"

    @abstractmethod
    def detect(self, image: Image.Image) -> list[FaceBox]:
        """Return face boxes in the pixel coordinates of ``image``, sorted left-to-right."""


class HaarFaceDetector(FaceDetector):
    """OpenCV Haar cascade detector: CPU-light and dependency-free (ships with opencv-python 4.x).

    It is less accurate than modern CNN detectors (profile / occluded faces are often missed), which is why
    the detector sits behind the ``FaceDetector`` interface.
    """

    name = "OpenCV Haar Cascade (frontal)"
    DETECT_WIDTH = 900  # detection runs on a downscaled copy for speed

    def __init__(self, min_size: int = 60, min_neighbors: int = 6, scale_factor: float = 1.1):
        path = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if path is None:
            raise FaceDetectorError("This OpenCV build does not expose cv2.data (install opencv-python 4.x).")
        self._cascade = cv2.CascadeClassifier(path + "haarcascade_frontalface_default.xml")
        if self._cascade.empty():
            raise FaceDetectorError(
                "Haar cascade file could not be loaded. Install opencv-python>=4.8,<5 (OpenCV 5 dropped the cascades)."
            )
        self.min_size = min_size
        self.min_neighbors = min_neighbors
        self.scale_factor = scale_factor

    def detect(self, image: Image.Image) -> list[FaceBox]:
        rgb = np.asarray(image.convert("RGB"))
        scale = 1.0
        if rgb.shape[1] > self.DETECT_WIDTH:
            scale = self.DETECT_WIDTH / rgb.shape[1]
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        min_px = max(20, int(self.min_size * scale))
        found = self._cascade.detectMultiScale(
            gray, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors, minSize=(min_px, min_px)
        )
        boxes = [
            FaceBox(int(x / scale), int(y / scale), int(w / scale), int(h / scale))
            for (x, y, w, h) in (found if len(found) else [])
        ]
        return sorted(boxes, key=lambda b: b.x)


_REGISTRY = {"haar": HaarFaceDetector}


def available_detectors() -> list[str]:
    return list(_REGISTRY)


def create_detector(name: str = "haar", min_size: int = 60) -> FaceDetector:
    try:
        return _REGISTRY[name](min_size=min_size)
    except KeyError as exc:
        raise FaceDetectorError(f"Unknown face detector '{name}'. Available: {available_detectors()}") from exc
