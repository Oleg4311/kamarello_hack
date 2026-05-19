import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent
STORAGE_DIR = BASE_DIR / 'storage'
UPLOAD_DIR = STORAGE_DIR / 'uploads'
REPORT_DIR = STORAGE_DIR / 'reports'
SAMPLE_DATA_DIR = Path(os.getenv('LENTA_SAMPLE_DATA_DIR', BASE_DIR / 'sample_data')).resolve()
DETECTOR_DIR = Path(os.getenv('LENTA_DETECTOR_DIR', PROJECT_ROOT / 'price_tag_detector')).resolve()


def _default_detector_model_path() -> Path:
    candidates = [
        BASE_DIR / 'models' / 'detector.pt',
        DETECTOR_DIR / 'runs' / 'train' / 'yolo11' / 'weights' / 'best.pt',
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


DETECTOR_MODEL_PATH = Path(os.getenv('LENTA_DETECTOR_MODEL_PATH', _default_detector_model_path())).resolve()
DETECTOR_ENABLED = os.getenv('LENTA_USE_CV_DETECTOR', '1').lower() not in {'0', 'false', 'no'}
DETECTOR_FORCE_CPU = os.getenv('LENTA_DETECTOR_CPU', '1').lower() not in {'0', 'false', 'no'}
DETECTOR_CONF = float(os.getenv('LENTA_DETECTOR_CONF', '0.35'))
DETECTOR_IOU = float(os.getenv('LENTA_DETECTOR_IOU', '0.45'))
DETECTOR_CROP_PADDING = float(os.getenv('LENTA_DETECTOR_CROP_PADDING', '0.45'))
OCR_ENABLED = os.getenv('LENTA_USE_OCR', '1').lower() not in {'0', 'false', 'no'}
OCR_LANG = os.getenv('LENTA_OCR_LANG', 'ru')
OCR_ENGINE = os.getenv('LENTA_OCR_ENGINE', 'auto').lower()
OCR_TRY_ROTATIONS = os.getenv('LENTA_OCR_TRY_ROTATIONS', '1').lower() not in {'0', 'false', 'no'}
LLM_REFINER_ENABLED = os.getenv('LENTA_USE_LLM_REFINER', '0').lower() not in {'0', 'false', 'no'}
LLM_MODEL_PATH = os.getenv('LENTA_LLM_MODEL_PATH', '')
WORKER_TOKEN = os.getenv('WORKER_TOKEN', '')
MAX_CROPS_PER_VIDEO = int(os.getenv('LENTA_MAX_CROPS_PER_VIDEO', '300'))
MAX_UPLOAD_MB = int(os.getenv('MAX_UPLOAD_MB', '250'))
for p in (UPLOAD_DIR, REPORT_DIR, SAMPLE_DATA_DIR):
    p.mkdir(parents=True, exist_ok=True)
