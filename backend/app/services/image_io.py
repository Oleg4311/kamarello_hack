from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path) -> np.ndarray | None:
    """Чтение картинки из любого пути.

    cv2.imread на Windows возвращает None для путей с кириллицей, поэтому файл
    читается в память и декодируется отдельно.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None

    if data.size == 0:
        return None

    return cv2.imdecode(data, cv2.IMREAD_COLOR)
