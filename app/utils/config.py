"""Application configuration: paths, constants and persisted user settings."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

APP_NAME = "AI Face Authenticity Detector"
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = DATA_DIR / "history.db"
SETTINGS_PATH = DATA_DIR / "settings.json"
LOG_PATH = DATA_DIR / "app.log"

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

DEFAULT_MODEL_ID = "umm-maybe/AI-image-detector"

# Category names used everywhere (UI, DB, reports)
CAT_AI = "AI-Generated"
CAT_REAL = "Real Human"
CAT_UNCERTAIN = "Inconclusive"
CATEGORIES = (CAT_AI, CAT_REAL, CAT_UNCERTAIN)

# Colour theme (dark navy / blue)
THEME = {
    "bg": "#0A1128",
    "sidebar": "#0D1B3E",
    "card": "#12224A",
    "card_alt": "#183063",
    "border": "#1F3B7A",
    "accent": "#2F80ED",
    "accent_hover": "#1F66C7",
    "text": "#E8EEFF",
    "muted": "#8FA3CC",
    "ai": "#F2994A",
    "real": "#27AE60",
    "uncertain": "#E2B93B",
    "danger": "#EB5757",
}
CATEGORY_COLORS = {CAT_AI: THEME["ai"], CAT_REAL: THEME["real"], CAT_UNCERTAIN: THEME["uncertain"]}

DISCLAIMER = (
    "This result is a probabilistic, model-based estimate. It is not proof that an image is "
    "AI-generated or authentic, and the model's confidence is not a measured accuracy."
)


@dataclass
class Settings:
    """User-configurable settings, persisted as JSON in data/settings.json."""

    model_id: str = DEFAULT_MODEL_ID
    confidence_threshold: float = 0.75  # min. winning-class probability for a decisive result
    max_file_mb: float = 25.0
    max_dimension: int = 1600  # images larger than this are downscaled before analysis
    face_min_size: int = 60  # px, smallest face the detector reports
    face_margin: float = 0.25  # extra context around each face crop (fraction of box size)
    classify_whole_image_if_no_face: bool = True
    save_images_permanently: bool = False  # privacy: off by default
    face_detector: str = "haar"

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> "Settings":
        s = cls()
        try:
            if path.exists():
                raw = json.loads(path.read_text(encoding="utf-8"))
                names = {f.name for f in fields(cls)}
                for k, v in raw.items():
                    if k in names:
                        setattr(s, k, v)
        except (OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("Could not read settings (%s); using defaults.", exc)
        s.validate()
        return s

    def save(self, path: Path = SETTINGS_PATH) -> None:
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def validate(self) -> None:
        self.confidence_threshold = min(0.99, max(0.5, float(self.confidence_threshold)))
        self.max_file_mb = max(1.0, float(self.max_file_mb))
        self.max_dimension = int(min(4000, max(256, int(self.max_dimension))))
        self.face_min_size = int(min(300, max(20, int(self.face_min_size))))
        self.face_margin = min(1.0, max(0.0, float(self.face_margin)))


def ensure_dirs() -> None:
    for d in (DATA_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def setup_logging() -> None:
    ensure_dirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()],
    )
