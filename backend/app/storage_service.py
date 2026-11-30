from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict

from app.config import STORAGE_DIR

logger = logging.getLogger(__name__)

# Рядом с uploads/ и reports/, чтобы один volume сохранял и файлы, и историю.
STORAGE_FILE = STORAGE_DIR / "jobs.json"


def load_jobs() -> Dict[str, Dict[str, Any]]:
    if not STORAGE_FILE.exists():
        return {}

    try:
        return json.loads(STORAGE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Job history is unreadable, starting empty: %s", exc)
        return {}


def save_jobs(jobs: Dict[str, Dict[str, Any]]) -> None:
    STORAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    # Атомарная замена: обрыв записи не должен стирать историю.
    temporary = STORAGE_FILE.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(jobs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, STORAGE_FILE)
