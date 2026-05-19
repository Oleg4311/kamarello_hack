from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _coerce_image(image: np.ndarray | str | Path) -> np.ndarray | None:
    if isinstance(image, np.ndarray):
        return image
    return cv2.imread(str(image))


def _qr_variants(source: np.ndarray) -> list[np.ndarray]:
    rotations = [
        source,
        cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(source, cv2.ROTATE_90_COUNTERCLOCKWISE),
        cv2.rotate(source, cv2.ROTATE_180),
    ]
    variants: list[np.ndarray] = []
    for image in rotations:
        variants.append(image)
        for scale in (2, 3, 4):
            h, w = image.shape[:2]
            variants.append(cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        variants.append(cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR))
        _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR))
    return variants


def read_codes_from_image(image: np.ndarray | str | Path) -> dict[str, str]:
    source = _coerce_image(image)
    if source is None:
        return {"qr": "", "barcode": ""}

    qr_value = ""
    try:
        detector = cv2.QRCodeDetector()
        for variant in _qr_variants(source):
            value, _, _ = detector.detectAndDecode(variant)
            if value:
                qr_value = value
                break
            ok, values, _, _ = detector.detectAndDecodeMulti(variant)
            if ok and values:
                qr_value = next((str(v) for v in values if str(v).strip()), "")
                if qr_value:
                    break
    except Exception:
        qr_value = ""

    return {"qr": qr_value, "barcode": ""}
