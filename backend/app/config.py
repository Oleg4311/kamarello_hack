import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent

STORAGE_DIR = Path(os.getenv("LENTA_STORAGE_DIR", BASE_DIR / "storage")).resolve()
UPLOAD_DIR = STORAGE_DIR / "uploads"
REPORT_DIR = STORAGE_DIR / "reports"

SAMPLE_DATA_DIR = Path(
    os.getenv("LENTA_SAMPLE_DATA_DIR", BASE_DIR / "sample_data")
).resolve()

DETECTOR_DIR = Path(
    os.getenv("LENTA_DETECTOR_DIR", PROJECT_ROOT / "price_tag_detector")
).resolve()


def _env_bool(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).lower() not in {"0", "false", "no"}


def _default_detector_model_path() -> Path:
    candidates = [
        BASE_DIR / "models" / "detector.pt",
        DETECTOR_DIR / "runs" / "train" / "yolo11" / "weights" / "best.pt",
        DETECTOR_DIR / "runs" / "detect" / "train" / "weights" / "best.pt",
        DETECTOR_DIR / "runs" / "train" / "weights" / "best.pt",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


DETECTOR_MODEL_PATH = Path(
    os.getenv("LENTA_DETECTOR_MODEL_PATH", _default_detector_model_path())
).resolve()

DETECTOR_ENABLED = _env_bool("LENTA_USE_CV_DETECTOR", "1")

# По умолчанию CPU, чтобы не падать на деплое без CUDA.
DETECTOR_FORCE_CPU = _env_bool("LENTA_DETECTOR_CPU", "1")

# Было 0.35 — тащило слишком много мусорных bbox.
DETECTOR_CONF = float(os.getenv("LENTA_DETECTOR_CONF", "0.40"))

# Было 0.45 — чаще плодило пересекающиеся/дублирующие боксы.
DETECTOR_IOU = float(os.getenv("LENTA_DETECTOR_IOU", "0.60"))

# Было 0.10/0.45 — в crop попадало слишком много фона и QR/шум.
DETECTOR_CROP_PADDING = float(os.getenv("LENTA_DETECTOR_CROP_PADDING", "0.04"))

OCR_ENABLED = _env_bool("LENTA_USE_OCR", "1")
OCR_LANG = os.getenv("LENTA_OCR_LANG", "ru")
OCR_ENGINE = os.getenv("LENTA_OCR_ENGINE", "auto").lower()
# Язык распознавания PaddleOCR. Русская модель PP-OCRv3 на этих кропах не читает даже цифры, поэтому по умолчанию en.
OCR_PADDLE_LANG = os.getenv("LENTA_OCR_PADDLE_LANG", "en")

# Повороты кропа на 90 градусов в обе стороны: ценники на стеллажах снимаются повёрнутыми.
# Отключите (0), если все кропы уже расположены горизонтально: так OCR работает втрое быстрее.
OCR_TRY_ROTATIONS = _env_bool("LENTA_OCR_TRY_ROTATIONS", "1")

# По умолчанию выключено. LLM не должен "додумывать" из OCR-мусора.
LLM_REFINER_ENABLED = _env_bool("LENTA_USE_LLM_REFINER", "0")
LLM_MODEL_PATH = os.getenv("LENTA_LLM_MODEL_PATH", "")

WORKER_TOKEN = os.getenv("WORKER_TOKEN", "")

# Дополнительные CORS-источники фронтенда через запятую (к встроенному списку).
CORS_ORIGINS = [item.strip() for item in os.getenv("CORS_ORIGINS", "").split(",") if item.strip()]

# Было 300 — слишком много слабых кропов шло в OCR.
MAX_CROPS_PER_VIDEO = int(os.getenv("LENTA_MAX_CROPS_PER_VIDEO", "25"))

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "250"))

for directory in (UPLOAD_DIR, REPORT_DIR, SAMPLE_DATA_DIR):
    directory.mkdir(parents=True, exist_ok=True)
