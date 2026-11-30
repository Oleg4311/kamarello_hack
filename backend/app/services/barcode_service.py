from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.services.image_io import read_image


def _coerce_image(image: np.ndarray | str | Path) -> np.ndarray | None:
    if isinstance(image, np.ndarray):
        return image

    return read_image(image)


def _normalize_for_qr(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    ).apply(gray)

    return cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)


def _threshold_for_qr(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    ).apply(gray)

    _, otsu = cv2.threshold(
        clahe,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    return cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)


def _qr_roi_candidates(source: np.ndarray) -> list[np.ndarray]:
    """
    QR обычно занимает часть ценника, а не весь crop.
    Поэтому пробуем не только полный crop, но и правые/нижние зоны.
    """
    h, w = source.shape[:2]

    rois = [source]

    candidates = [
        source[:, int(w * 0.45):w],
        source[:, int(w * 0.55):w],
        source[int(h * 0.35):h, :],
        source[int(h * 0.35):h, int(w * 0.40):w],
        source[int(h * 0.45):h, int(w * 0.45):w],
    ]

    for roi in candidates:
        if roi.size == 0:
            continue

        rh, rw = roi.shape[:2]

        if rh < 30 or rw < 30:
            continue

        rois.append(roi)

    return rois


def _qr_variants(source: np.ndarray) -> list[np.ndarray]:
    variants: list[np.ndarray] = []

    for roi in _qr_roi_candidates(source):
        rotations = [
            roi,
            cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(roi, cv2.ROTATE_90_COUNTERCLOCKWISE),
            cv2.rotate(roi, cv2.ROTATE_180),
        ]

        for image in rotations:
            variants.append(image)

            h, w = image.shape[:2]

            for scale in (2, 3, 4, 5):
                variants.append(
                    cv2.resize(
                        image,
                        (w * scale, h * scale),
                        interpolation=cv2.INTER_CUBIC,
                    )
                )

            normalized = _normalize_for_qr(image)
            thresholded = _threshold_for_qr(image)

            variants.append(normalized)
            variants.append(thresholded)

            h_norm, w_norm = normalized.shape[:2]

            for scale in (2, 3, 4):
                variants.append(
                    cv2.resize(
                        normalized,
                        (w_norm * scale, h_norm * scale),
                        interpolation=cv2.INTER_CUBIC,
                    )
                )

                variants.append(
                    cv2.resize(
                        thresholded,
                        (w_norm * scale, h_norm * scale),
                        interpolation=cv2.INTER_NEAREST,
                    )
                )

    return variants


def _read_with_opencv(source: np.ndarray) -> str:
    detector = cv2.QRCodeDetector()

    for variant in _qr_variants(source):
        try:
            value, _, _ = detector.detectAndDecode(variant)

            if value and str(value).strip():
                return str(value).strip()

            ok, values, _, _ = detector.detectAndDecodeMulti(variant)

            if ok and values:
                for item in values:
                    value = str(item).strip()
                    if value:
                        return value

        except Exception:
            continue

    return ""


def _read_with_pyzbar(source: np.ndarray) -> tuple[str, str]:
    """
    Fallback decoder.

    Требует:
        pip install pyzbar

    В Linux/Docker ещё может понадобиться системная библиотека:
        apt-get install -y libzbar0
    """
    try:
        from pyzbar.pyzbar import decode
    except Exception:
        return "", ""

    for variant in _qr_variants(source):
        try:
            decoded = decode(variant)
        except Exception:
            continue

        for item in decoded:
            try:
                value = item.data.decode("utf-8", errors="ignore").strip()
            except Exception:
                value = str(item.data).strip()

            if not value:
                continue

            code_type = str(getattr(item, "type", "") or "").upper()

            if "QR" in code_type:
                return value, ""

            if any(marker in code_type for marker in ("EAN", "CODE", "BARCODE", "UPC")):
                return "", value

            return value, ""

    return "", ""


def read_codes_from_image(image: np.ndarray | str | Path) -> dict[str, str]:
    source = _coerce_image(image)

    if source is None:
        return {
            "qr": "",
            "barcode": "",
        }

    qr_value = _read_with_opencv(source)
    barcode_value = ""

    if not qr_value:
        qr_value, barcode_value = _read_with_pyzbar(source)

    return {
        "qr": qr_value,
        "barcode": barcode_value,
    }
