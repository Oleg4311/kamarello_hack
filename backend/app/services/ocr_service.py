from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
import pandas as pd

from app.config import OCR_ENABLED, OCR_ENGINE, OCR_LANG, OCR_PADDLE_LANG, OCR_TRY_ROTATIONS
from app.services.image_io import read_image

logger = logging.getLogger(__name__)

_ocr_engine: Any | None = None
_ocr_backend = ""
_ocr_init_failed = False
_paddle_runtime_failed = False
_ocr_lock = Lock()


def upscale(img: np.ndarray, scale: float = 3.0) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(
        img,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_CUBIC,
    )


def preprocess_variants(image: np.ndarray) -> dict[str, np.ndarray]:
    if len(image.shape) == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(gray)

    return {
        "normalized_x2": upscale(norm, 2.0),
        # Цветная копия: на красных ценниках серый CLAHE ухудшает контраст цифр
        "color_x3": upscale(image if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), 3.0),
    }


def orientation_variants(image: np.ndarray) -> dict[str, np.ndarray]:
    variants = {"r0": image}

    if OCR_TRY_ROTATIONS:
        variants.update(
            {
                "r90cw": cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
                "r90ccw": cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE),
            }
        )

    return variants


def _rotate(
    image: np.ndarray,
    angle: float,
    background: tuple[int, int, int],
) -> np.ndarray:
    old_h, old_w = image.shape[:2]
    angle_rad = math.radians(angle)

    new_w = abs(math.sin(angle_rad) * old_h) + abs(math.cos(angle_rad) * old_w)
    new_h = abs(math.sin(angle_rad) * old_w) + abs(math.cos(angle_rad) * old_h)

    center = (old_w / 2, old_h / 2)

    rot = cv2.getRotationMatrix2D(center, angle, 1.0)
    rot[0, 2] += (new_w - old_w) / 2
    rot[1, 2] += (new_h - old_h) / 2

    return cv2.warpAffine(
        image,
        rot,
        (int(round(new_w)), int(round(new_h))),
        borderValue=background,
    )


def deskew_image(image: np.ndarray) -> np.ndarray:
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        _, thresh = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )

        coords = np.column_stack(np.where(thresh > 0))

        if len(coords) < 20:
            return image

        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle

        if abs(angle) > 12:
            return image

        return _rotate(image, angle, (255, 255, 255))

    except Exception:
        return image


def _empty_result() -> dict[str, Any]:
    return {
        "raw_lines": [],
        "merged_rows": [],
        "markdown_table": "",
        "plain_text": "",
    }


def _get_ocr_engine() -> Any | None:
    global _ocr_engine, _ocr_backend, _ocr_init_failed

    if not OCR_ENABLED:
        return None

    requested_backend = OCR_ENGINE if OCR_ENGINE in {"easyocr", "paddle", "auto"} else "easyocr"

    if _ocr_init_failed:
        return None

    if _ocr_engine is not None:
        return _ocr_engine

    with _ocr_lock:
        if _ocr_init_failed:
            return None

        if _ocr_engine is not None:
            return _ocr_engine

        if requested_backend == "easyocr":
            _ocr_engine = _create_easyocr_engine()
            _ocr_backend = "easyocr" if _ocr_engine is not None else ""

            if _ocr_engine is None:
                _ocr_init_failed = True

            return _ocr_engine

        try:
            from paddleocr import PaddleOCR

            _ocr_engine = PaddleOCR(use_angle_cls=False, lang=OCR_PADDLE_LANG, show_log=False)
            _ocr_backend = "paddle"

        except TypeError:
            try:
                from paddleocr import PaddleOCR

                _ocr_engine = PaddleOCR(lang=OCR_PADDLE_LANG)
                _ocr_backend = "paddle"

            except Exception as exc:
                logger.warning("PaddleOCR unavailable: %s", exc)

                if requested_backend == "auto":
                    _ocr_engine = _create_easyocr_engine()
                    _ocr_backend = "easyocr" if _ocr_engine is not None else ""

        except Exception as exc:
            logger.warning("PaddleOCR unavailable: %s", exc)

            if requested_backend == "auto":
                _ocr_engine = _create_easyocr_engine()
                _ocr_backend = "easyocr" if _ocr_engine is not None else ""

        if _ocr_engine is None:
            _ocr_init_failed = True
            return None

    return _ocr_engine


def _create_easyocr_engine() -> Any | None:
    try:
        import easyocr

        languages = ["ru", "en"] if OCR_LANG.startswith("ru") else [OCR_LANG, "en"]
        return easyocr.Reader(languages, gpu=False, verbose=False)

    except Exception as exc:
        logger.warning("EasyOCR unavailable: %s", exc)
        return None


def _switch_to_easyocr() -> Any | None:
    global _ocr_engine, _ocr_backend, _ocr_init_failed, _paddle_runtime_failed

    with _ocr_lock:
        _paddle_runtime_failed = True

        if _ocr_backend == "easyocr" and _ocr_engine is not None:
            return _ocr_engine

        engine = _create_easyocr_engine()

        if engine is None:
            _ocr_engine = None
            _ocr_backend = ""
            _ocr_init_failed = True
            return None

        _ocr_engine = engine
        _ocr_backend = "easyocr"
        _ocr_init_failed = False

        return _ocr_engine


def _coerce_image(image_or_path: np.ndarray | str | Path) -> np.ndarray | None:
    if isinstance(image_or_path, np.ndarray):
        return image_or_path

    return read_image(image_or_path)


def _box_to_xyxy(box: Any) -> list[int]:
    arr = np.array(box).astype(float).reshape(-1)

    if arr.size >= 8:
        xs = arr[0::2]
        ys = arr[1::2]
        return [
            int(xs.min()),
            int(ys.min()),
            int(xs.max()),
            int(ys.max()),
        ]

    if arr.size >= 4:
        return [int(v) for v in arr[:4]]

    return [0, 0, 0, 0]


def _line_is_probably_noise(text: str, score: float) -> bool:
    stripped = text.strip()

    if not stripped:
        return True

    if score < 0.45:
        return True

    # Крупная цена и копейки приходят отдельными короткими числами
    if re.fullmatch(r"\d{2,4}", stripped) and score >= 0.7:
        return False

    if len(stripped) <= 2:
        return True

    lower = stripped.lower()

    letters = len(re.findall(r"[a-zа-яё]", lower))
    cyr = len(re.findall(r"[а-яё]", lower))
    latin = len(re.findall(r"[a-z]", lower))
    digits = len(re.findall(r"\d", lower))

    bad = len(re.findall(r"[^a-zа-яё0-9\s.,%\-+/():'\"]", lower))

    if bad / max(len(stripped), 1) > 0.18:
        return True

    # Не выкидываем цены, скидки и штрихкоды.
    if re.search(r"\d{2,4}\s*[,.]?\s*\d{2}", lower):
        return False

    if re.search(r"-\s?\d{1,2}\s?%", lower):
        return False

    if re.search(r"\d{8,14}", lower):
        return False

    if any(marker in lower for marker in ("цена", "карт", "руб", "скид", "без карт", "с карт")):
        return False

    if letters < 4 and digits < 4:
        return True

    if cyr < 2 and digits < 4 and latin > cyr * 0.7:
        return True

    return False


def extract_text_from_image(img: np.ndarray) -> list[dict[str, Any]]:
    engine = _get_ocr_engine()

    if engine is None:
        return []

    try:
        if _ocr_backend == "easyocr":
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if len(img.shape) == 3 else img
            result = engine.readtext(rgb, detail=1, paragraph=False)
        else:
            result = engine.predict(img) if hasattr(engine, "predict") else engine.ocr(img, cls=False)

    except Exception as exc:
        if _ocr_backend == "paddle" and not _paddle_runtime_failed:
            logger.warning("PaddleOCR runtime failed, switching to EasyOCR: %s", exc)

            engine = _switch_to_easyocr()

            if engine is None:
                return []

            try:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if len(img.shape) == 3 else img
                result = engine.readtext(rgb, detail=1, paragraph=False)

            except Exception as easy_exc:
                logger.warning("EasyOCR failed on image variant: %s", easy_exc)
                return []
        else:
            logger.warning("OCR failed on image variant: %s", exc)
            return []

    lines: list[dict[str, Any]] = []

    for res in result or []:
        if _ocr_backend == "easyocr" and isinstance(res, (list, tuple)) and len(res) >= 3:
            box, text, score = res[:3]
            text = str(text).strip()
            score = float(score)

            if not _line_is_probably_noise(text, score):
                lines.append(
                    {
                        "text": text,
                        "score": score,
                        "boxes": _box_to_xyxy(box),
                    }
                )

        elif hasattr(res, "rec_texts") and hasattr(res, "rec_scores"):
            boxes = getattr(res, "rec_boxes", []) or getattr(res, "dt_polys", [])

            for txt, score, box in zip(res.rec_texts, res.rec_scores, boxes):
                text = str(txt).strip()
                score = float(score)

                if not _line_is_probably_noise(text, score):
                    lines.append(
                        {
                            "text": text,
                            "score": score,
                            "boxes": _box_to_xyxy(box),
                        }
                    )

        elif isinstance(res, dict):
            for txt, score, box in zip(
                res.get("rec_texts", []),
                res.get("rec_scores", []),
                res.get("rec_boxes", []),
            ):
                text = str(txt).strip()
                score = float(score)

                if not _line_is_probably_noise(text, score):
                    lines.append(
                        {
                            "text": text,
                            "score": score,
                            "boxes": _box_to_xyxy(box),
                        }
                    )

        elif isinstance(res, list):
            for item in res:
                if len(item) < 2:
                    continue

                text_score = item[1]

                if not isinstance(text_score, (list, tuple)) or len(text_score) < 2:
                    continue

                text = str(text_score[0]).strip()
                score = float(text_score[1])

                if not _line_is_probably_noise(text, score):
                    lines.append(
                        {
                            "text": text,
                            "score": score,
                            "boxes": _box_to_xyxy(item[0]),
                        }
                    )

    return lines


def run_multi_variant_ocr(
    image: np.ndarray | str | Path,
) -> dict[str, list[dict[str, Any]]]:
    source = _coerce_image(image)

    if source is None:
        return {}

    source = deskew_image(source)

    results: dict[str, list[dict[str, Any]]] = {}

    for orientation, oriented in orientation_variants(source).items():
        for name, variant in preprocess_variants(oriented).items():
            if len(variant.shape) == 2:
                variant = cv2.cvtColor(variant, cv2.COLOR_GRAY2BGR)

            lines = extract_text_from_image(variant)

            if lines:
                results[f"{orientation}_{name}"] = lines

    return results


def merge_text_by_rows(
    results: dict[str, list[dict[str, Any]]],
    y_threshold: int = 28,
    score_threshold: float = 0.45,
    global_y_merge_threshold: int = 18,
) -> pd.DataFrame:
    prep_row_data: dict[str, dict[float, str]] = {}

    for prep_type, boxes in results.items():
        valid = [
            b
            for b in boxes
            if float(b.get("score", 0)) >= score_threshold
        ]

        valid.sort(
            key=lambda b: (
                b.get("boxes", [0, 0, 0, 0])[1],
                b.get("boxes", [0, 0, 0, 0])[0],
            )
        )

        rows: dict[float, str] = {}

        current_y = None
        current_text: list[str] = []

        for box in valid:
            coords = box.get("boxes", [0, 0, 0, 0])
            center_y = (coords[1] + coords[3]) / 2

            if current_y is None or abs(center_y - current_y) > y_threshold:
                if current_y is not None:
                    rows[round(current_y, 1)] = " ".join(current_text)

                current_y = center_y
                current_text = [str(box["text"])]

            else:
                current_text.append(str(box["text"]))

        if current_y is not None:
            rows[round(current_y, 1)] = " ".join(current_text)

        prep_row_data[prep_type] = rows

    y_positions = sorted({y for rows in prep_row_data.values() for y in rows})

    groups: list[tuple[float, list[float]]] = []

    for y in y_positions:
        if not groups or abs(y - groups[-1][0]) > global_y_merge_threshold:
            groups.append((y, [y]))
        else:
            groups[-1][1].append(y)
            groups[-1] = (
                sum(groups[-1][1]) / len(groups[-1][1]),
                groups[-1][1],
            )

    combined = []

    for merged_y, ys in groups:
        row = {"y_position": round(merged_y, 1)}

        for prep_type, rows in prep_row_data.items():
            text = " ".join(rows[y] for y in ys if y in rows)
            row[prep_type] = text or None

        combined.append(row)

    return pd.DataFrame(combined).set_index("y_position") if combined else pd.DataFrame()


def _orientation_name(variant_name: str) -> str:
    return variant_name.split("_", 1)[0] if "_" in variant_name else "r0"


def _line_score(text: str) -> float:
    lower = text.lower()

    letters = len(re.findall(r"[a-zа-яё]", lower))
    digits = len(re.findall(r"\d", lower))

    score = min(letters, 12) * 0.4 + min(digits, 8) * 0.6

    if re.search(r"\d{2,4}\s*[,.]?\s*\d{2}", lower):
        score += 4

    if re.search(r"-\s?\d{1,2}\s?%", lower):
        score += 5

    if re.search(r"\d{8,14}", lower):
        score += 5

    if any(marker in lower for marker in ("цена", "карт", "руб", "скид", "без карт", "с карт")):
        score += 3

    if len(text.strip()) < 3:
        score -= 2

    return score


def _select_best_orientation(
    results: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for variant, lines in results.items():
        grouped.setdefault(_orientation_name(variant), {})[variant] = lines

    if len(grouped) <= 1:
        return results

    def group_score(group: dict[str, list[dict[str, Any]]]) -> float:
        texts = []

        for lines in group.values():
            for line in lines:
                text = str(line.get("text", "")).strip()
                if text:
                    texts.append(text)

        if not texts:
            return -1

        return sum(_line_score(text) for text in texts) + min(len(texts), 20) * 0.5

    best_name, best_group = max(
        grouped.items(),
        key=lambda item: group_score(item[1]),
    )

    return {
        f"{best_name}:{variant}": lines
        for variant, lines in best_group.items()
    }


def _to_markdown(rows_df: pd.DataFrame) -> str:
    """Markdown-таблица нужна только LLM: без неё OCR-результат не должен теряться."""
    if rows_df.empty:
        return ""

    try:
        return rows_df.to_markdown()

    except ImportError as exc:
        logger.warning("Markdown table skipped (install tabulate): %s", exc)
        return ""


def ocr_result_to_payload(
    results: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    results = _select_best_orientation(results)

    raw_lines = []
    seen = set()

    for variant, lines in results.items():
        for line in lines:
            text = str(line.get("text", "")).strip()
            boxes = tuple(line.get("boxes", []))
            key = (text.lower(), boxes)

            if key in seen:
                continue

            seen.add(key)
            raw_lines.append({**line, "variant": variant})

    rows_df = merge_text_by_rows(results)

    merged_rows = []

    if not rows_df.empty:
        for _, row in rows_df.iterrows():
            values = [
                str(v)
                for v in row.tolist()
                if pd.notna(v) and str(v).strip()
            ]

            if values:
                merged_rows.append(" | ".join(dict.fromkeys(values)))

    plain_lines = merged_rows or [line["text"] for line in raw_lines]
    markdown = _to_markdown(rows_df)

    return {
        "raw_lines": raw_lines,
        "merged_rows": merged_rows,
        "markdown_table": markdown,
        "plain_text": "\n".join(plain_lines),
    }


def extract_ocr_payload(image: np.ndarray | str | Path) -> dict[str, Any]:
    if not OCR_ENABLED:
        return _empty_result()

    try:
        return ocr_result_to_payload(run_multi_variant_ocr(image))

    except Exception as exc:
        logger.warning("OCR pipeline failed: %s", exc)
        return _empty_result()
