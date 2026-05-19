from __future__ import annotations

from pathlib import Path
from typing import Callable
import re

import pandas as pd

from app.config import (
    DETECTOR_CONF,
    DETECTOR_CROP_PADDING,
    DETECTOR_ENABLED,
    DETECTOR_FORCE_CPU,
    DETECTOR_IOU,
    DETECTOR_MODEL_PATH,
    LLM_REFINER_ENABLED,
    MAX_CROPS_PER_VIDEO,
    REPORT_DIR,
)
from app.services.barcode_service import read_codes_from_image
from app.services.llm_text_refiner import refine_with_llm
from app.services.ocr_service import extract_ocr_payload
from app.services.price_tag_parser import parse_price_tag_ocr

REQUIRED_COLUMNS = [
    'filename', 'product_name', 'price_default', 'price_card', 'price_discount', 'barcode',
    'discount_amount', 'id_sku', 'print_datetime', 'code', 'additional_info', 'color',
    'special_symbols', 'frame_timestamp', 'x_min', 'y_min', 'x_max', 'y_max',
    'qr_code_barcode', 'price1_qr', 'price2_qr', 'price3_qr', 'price4_qr',
    'wholesale_level_1_count', 'wholesale_level_1_price',
    'wholesale_level_2_count', 'wholesale_level_2_price',
    'action_price_qr', 'action_code_qr'
]

PRICE_TAG_KEYWORDS = (
    "цена", "карт", "руб", "скид", "без карт", "с карт", "по карте",
    "штрих", "акци", "выгода", "товар",
)

PRICE_LIKE_RE = re.compile(
    r"(?<!\d)\d{2,4}\s*[,.]\s*\d{2}(?!\d)|(?<!\d)\d{2,4}\s+\d{2}(?!\d)"
)
DISCOUNT_LIKE_RE = re.compile(r"-\s?\d{1,2}\s?%")
BARCODE_LIKE_RE = re.compile(r"(?<!\d)\d{8,14}(?!\d)")


def _ocr_text(ocr_result: dict) -> str:
    chunks: list[str] = []

    chunks.extend(
        str(x)
        for x in ocr_result.get("merged_rows", [])
        if str(x).strip()
    )

    chunks.extend(
        str(x.get("text", ""))
        for x in ocr_result.get("raw_lines", [])
        if str(x.get("text", "")).strip()
    )

    plain = str(ocr_result.get("plain_text", "") or "")
    if plain.strip():
        chunks.append(plain)

    return "\n".join(chunks)


def _has_price_tag_evidence(ocr_result: dict, parsed: dict, codes: dict) -> bool:
    """
    True только если есть реальные признаки ценника.

    Важно:
    OCR-мусор вроде 'бэб тэ нт ++г+++' не должен считаться результатом.
    """
    text = _ocr_text(ocr_result).lower()

    if not text.strip() and not codes.get("qr") and not codes.get("barcode"):
        return False

    if codes.get("qr") or codes.get("barcode"):
        return True

    if parsed.get("barcode"):
        return True

    if parsed.get("price_default") or parsed.get("price_card"):
        return True

    if parsed.get("discount_amount") or DISCOUNT_LIKE_RE.search(text):
        return True

    if any(marker in text for marker in PRICE_TAG_KEYWORDS):
        return True

    if parsed.get("price_discount") and PRICE_LIKE_RE.search(text):
        return True

    return False


def _empty_result_row(video_path: Path, record: dict, crop_name: str, reason: str) -> dict:
    x = int(record.get('x_min', 0) or 0)
    y = int(record.get('y_min', 0) or 0)
    x_max = int(record.get('x_max', 0) or 0)
    y_max = int(record.get('y_max', 0) or 0)

    processing_meta = (
        f"rejected={reason}; "
        f"pipeline=yolo_ocr_rules; "
        f"crop={crop_name}; "
        f"track_id={record.get('track_id', '')}; "
        f"confidence={record.get('confidence', '')}; "
        f"quality={record.get('quality_score', '')}; "
        f"sharpness={record.get('sharpness', '')}"
    )

    return {
        'filename': video_path.name,
        'product_name': '',
        'price_default': '',
        'price_card': '',
        'price_discount': '',
        'barcode': '',
        'discount_amount': '',
        'id_sku': '',
        'print_datetime': '',
        'code': '',
        'additional_info': processing_meta,
        'color': '',
        'special_symbols': '',
        'frame_timestamp': int(record.get('frame_timestamp_ms', 0) or 0),
        'x_min': x,
        'y_min': y,
        'x_max': x_max,
        'y_max': y_max,
        'qr_code_barcode': '',
        'price1_qr': '',
        'price2_qr': '',
        'price3_qr': '',
        'price4_qr': '',
        'wholesale_level_1_count': '',
        'wholesale_level_1_price': '',
        'wholesale_level_2_count': '',
        'wholesale_level_2_price': '',
        'action_price_qr': '',
        'action_code_qr': '',
    }


def _load_processor_class():
    from app.services.price_tag_detector_core import PriceTagProcessor
    return PriceTagProcessor


def _records_to_result_frame(video_path: Path, records: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []

    for record in records[:MAX_CROPS_PER_VIDEO]:
        x = int(record.get('x_min', 0) or 0)
        y = int(record.get('y_min', 0) or 0)
        x_max = int(record.get('x_max', 0) or 0)
        y_max = int(record.get('y_max', 0) or 0)

        crop_name = str(record.get('crop_file', '') or '')
        crop_path = REPORT_DIR / f'detector_{video_path.stem}' / 'crops' / crop_name

        if not crop_name or not crop_path.exists():
            continue

        ocr_result = extract_ocr_payload(crop_path)
        ocr_lines_count = len(ocr_result.get("raw_lines", []))

        parsed = parse_price_tag_ocr(ocr_result, crop_path)

        before_llm = dict(parsed)
        llm_status = "disabled"

        if LLM_REFINER_ENABLED:
            parsed = refine_with_llm(
                ocr_result.get("markdown_table") or ocr_result.get("plain_text", ""),
                parsed,
            )
            llm_status = "used" if parsed != before_llm else "no_change_or_failed"

        codes = read_codes_from_image(crop_path)

        if codes.get("barcode") and not parsed.get("barcode"):
            parsed["barcode"] = codes["barcode"]

        accepted = _has_price_tag_evidence(ocr_result, parsed, codes)

        processing_meta = (
            f"pipeline=yolo_ocr_rules; "
            f"ocr_lines={ocr_lines_count}; "
            f"llm={llm_status}; "
            f"crop={crop_name}; "
            f"track_id={record.get('track_id', '')}; "
            f"confidence={record.get('confidence', '')}; "
            f"quality={record.get('quality_score', '')}; "
            f"sharpness={record.get('sharpness', '')}"
        )

        if not accepted:
            # Главное изменение:
            # rejected-кропы больше НЕ попадают в итоговый CSV.
            # Иначе пользователь получает OCR-мусор вместо честного пустого результата.
            continue

        row = {
            'filename': video_path.name,
            'product_name': parsed.get('product_name', ''),
            'price_default': parsed.get('price_default', ''),
            'price_card': parsed.get('price_card', ''),
            'price_discount': parsed.get('price_discount', ''),
            'barcode': parsed.get('barcode', ''),
            'discount_amount': parsed.get('discount_amount', ''),
            'id_sku': parsed.get('id_sku', ''),
            'print_datetime': parsed.get('print_datetime', ''),
            'code': parsed.get('code', ''),
            'additional_info': (
                f"{parsed.get('additional_info', '')}; {processing_meta}"
            ).strip('; '),
            'color': parsed.get('color', ''),
            'special_symbols': parsed.get('special_symbols', ''),
            'frame_timestamp': int(record.get('frame_timestamp_ms', 0) or 0),
            'x_min': x,
            'y_min': y,
            'x_max': x_max,
            'y_max': y_max,
            'qr_code_barcode': codes.get('qr') or codes.get('barcode') or parsed.get('barcode', ''),
            'price1_qr': '',
            'price2_qr': '',
            'price3_qr': '',
            'price4_qr': '',
            'wholesale_level_1_count': '',
            'wholesale_level_1_price': '',
            'wholesale_level_2_count': '',
            'wholesale_level_2_price': '',
            'action_price_qr': '',
            'action_code_qr': '',
        }

        rows.append(row)

    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def try_analyze_with_cv_detector(
    video_path: Path,
    progress_callback: Callable[[int], None] | None = None,
) -> pd.DataFrame | None:
    if not DETECTOR_ENABLED:
        return None

    if progress_callback:
        progress_callback(5)

    output_dir = REPORT_DIR / f'detector_{video_path.stem}'

    if DETECTOR_MODEL_PATH.exists():
        model_path = str(DETECTOR_MODEL_PATH)
    else:
        raise FileNotFoundError(
            f"Detector model not found: {DETECTOR_MODEL_PATH}. "
            "Set LENTA_DETECTOR_MODEL_PATH to a trained price-tag model "
            "or mount/download it into /app/models/detector.pt."
        )

    processor_cls = _load_processor_class()
    processor = processor_cls(
        model_path=model_path,
        output_dir=str(output_dir),
        conf_threshold=DETECTOR_CONF,
        iou_threshold=DETECTOR_IOU,
        crop_padding=DETECTOR_CROP_PADDING,
        use_gpu=not DETECTOR_FORCE_CPU,
    )

    if progress_callback:
        progress_callback(15)

    records = processor.process_video(str(video_path))

    if progress_callback:
        progress_callback(90)

    if not records:
        return None

    return _records_to_result_frame(video_path, records)