"""Общая настройка тестов: временное хранилище, без сети, ML-библиотек и весов.

Все данные в тестах синтетические. Файлы из backend/sample_data не используются.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_TMP = Path(tempfile.mkdtemp(prefix="shelfvision-tests-"))
(_TMP / "samples").mkdir()

# Переменные задаются до первого импорта app.config.
for _name in list(os.environ):
    if _name.startswith("LENTA_") or _name in {"WORKER_TOKEN", "CORS_ORIGINS", "BACKEND_URL"}:
        del os.environ[_name]
os.environ["LENTA_STORAGE_DIR"] = str(_TMP / "storage")
os.environ["LENTA_SAMPLE_DATA_DIR"] = str(_TMP / "samples")
os.environ["BACKEND_URL"] = "http://backend.invalid"

sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "worker"))
sys.path.insert(0, str(ROOT))


@pytest.fixture
def api(tmp_path, monkeypatch):
    """Клиент FastAPI с пустой очередью и отдельным каталогом на каждый тест."""
    from fastapi.testclient import TestClient

    from app import main, storage_service

    uploads = tmp_path / "uploads"
    reports = tmp_path / "reports"
    uploads.mkdir()
    reports.mkdir()
    monkeypatch.setattr(main, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(main, "REPORT_DIR", reports)
    monkeypatch.setattr(main, "WORKER_TOKEN", "")
    monkeypatch.setattr(storage_service, "STORAGE_FILE", tmp_path / "jobs.json")
    main.JOBS.clear()
    yield TestClient(main.app)
    main.JOBS.clear()
