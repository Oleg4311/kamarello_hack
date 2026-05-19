from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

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
    "filename", "product_name", "price_default", "price_card", "price_discount", "barcode",
    "discount_amount", "id_sku", "print_datetime", "code", "additional_info", "color",
    "special_symbols", "frame_timestamp", "x_min", "y_min", "x_max", "y_max",
    "qr_code_barcode", "price1_qr", "price2_qr", "price3_qr", "price4_qr",
    "wholesale_level_1_count", "wholesale_level_1_price",
    "wholesale_level_2_count", "wholesale_level_2_price", "action_price_qr", "action_code_qr",
]

PRICE_TAG_KEYWORDS = (
    "\u0446\u0435\u043d\u0430", "\u043a\u0430\u0440\u0442", "\u0440\u0443\u0431", "\u0441\u043a\u0438\u0434",
    "\u0431\u0435\u0437 \u043a\u0430\u0440\u0442", "\u0441 \u043a\u0430\u0440\u0442",
    "\u043f\u043e \u043a\u0430\u0440\u0442\u0435", "\u0448\u0442\u0440\u0438\u0445",
    "\u0430\u043a\u0446\u0438", "\u0432\u044b\u0433\u043e\u0434\u0430", "\u0442\u043e\u0432\u0430\u0440",
)
PRICE_LIKE_RE = re.compile(r"(?<!\d)\d{2,4}\s*[,.]\s*\d{2}(?!\d)|(?<!\d)\d{2,4}\s+\d{2}(?!\d)")
DISCOUNT_LIKE_RE = re.compile(r"-\s?\d{1,2}\s?%")


def _ocr_text(ocr_result: dict) -> str:
    chunks: list[str] = []
    chunks.extend(str(x) for x in ocr_result.get("merged_rows", []) if str(x).strip())
    chunks.extend(str(x.get("text", "")) for x in ocr_result.get("raw_lines", []) if str(x.get("text", "")).strip())
    plain = str(ocr_result.get("plain_text", "") or "")
    if plain.strip():
        chunks.append(plain)
    return "\n".join(chunks)


def _has_price_tag_evidence(ocr_result: dict, parsed: dict, codes: dict) -> bool:
    text = _ocr_text(ocr_result).lower()
    if not text.strip():
        return False
    if codes.get("qr") or codes.get("barcode") or parsed.get("barcode"):
        return True
    if parsed.get("price_default") or parsed.get("price_card") or parsed.get("price_discount"):
        return True
    if parsed.get("discount_amount") or DISCOUNT_LIKE_RE.search(text):
        return True
    if any(marker in text for marker in PRICE_TAG_KEYWORDS):
        return True
    if PRICE_LIKE_RE.search(text):
        return True

    meaningful = [
        line for line in ocr_result.get("raw_lines", [])
        if len(str(line.get("text", "")).strip()) >= 4
    ]
    return len(meaningful) >= 2


def _load_processor_class():
    from app.services.price_tag_detector_core import PriceTagProcessor

    return PriceTagProcessor


def _result_row(
    video_path: Path,
    record: dict,
    crop_name: str,
    parsed: dict,
    codes: dict,
    processing_meta: str,
    rejected: bool = False,
) -> dict:
    additional = parsed.get("additional_info", "")
    if rejected:
        additional = f"{additional}; rejected=no_price_tag_evidence; {processing_meta}".strip("; ")
    else:
        additional = f"{additional}; {processing_meta}".strip("; ")

    return {
        "filename": video_path.name,
        "product_name": parsed.get("product_name", ""),
        "price_default": parsed.get("price_default", ""),
        "price_card": parsed.get("price_card", ""),
        "price_discount": parsed.get("price_discount", ""),
        "barcode": parsed.get("barcode", ""),
        "discount_amount": parsed.get("discount_amount", ""),
        "id_sku": parsed.get("id_sku", ""),
        "print_datetime": parsed.get("print_datetime", ""),
        "code": parsed.get("code", ""),
        "additional_info": additional,
        "color": parsed.get("color", ""),
        "special_symbols": parsed.get("special_symbols", ""),
        "frame_timestamp": int(record.get("frame_timestamp_ms", 0) or 0),
        "x_min": int(record.get("x_min", 0) or 0),
        "y_min": int(record.get("y_min", 0) or 0),
        "x_max": int(record.get("x_max", 0) or 0),
        "y_max": int(record.get("y_max", 0) or 0),
        "qr_code_barcode": codes.get("qr") or codes.get("barcode") or parsed.get("barcode", ""),
        "price1_qr": "",
        "price2_qr": "",
        "price3_qr": "",
        "price4_qr": "",
        "wholesale_level_1_count": "",
        "wholesale_level_1_price": "",
        "wholesale_level_2_count": "",
        "wholesale_level_2_price": "",
        "action_price_qr": "",
        "action_code_qr": "",
    }


def _records_to_result_frame(video_path: Path, records: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []
    rejected_rows: list[dict] = []

    records = sorted(records, key=lambda item: float(item.get("quality_score", 0) or 0), reverse=True)

    for record in records[:MAX_CROPS_PER_VIDEO]:
        crop_name = str(record.get("crop_file", "") or "")
        crop_path = REPORT_DIR / f"detector_{video_path.stem}" / "crops" / crop_name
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

        accepted = _has_price_tag_evidence(ocr_result, parsed, codes)
        row = _result_row(video_path, record, crop_name, parsed, codes, processing_meta, rejected=not accepted)
        if accepted:
            rows.append(row)
        else:
            row["_debug_quality"] = float(record.get("quality_score", 0) or 0)
            rejected_rows.append(row)

    if not rows and rejected_rows:
        rejected_rows.sort(key=lambda item: item.get("_debug_quality", 0), reverse=True)
        rows = [
            {key: value for key, value in row.items() if key != "_debug_quality"}
            for row in rejected_rows[: min(20, MAX_CROPS_PER_VIDEO)]
        ]

    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def try_analyze_with_cv_detector(
    video_path: Path,
    progress_callback: Callable[[int], None] | None = None,
) -> pd.DataFrame | None:
    if not DETECTOR_ENABLED:
        return None

    if progress_callback:
        progress_callback(5)

    output_dir = REPORT_DIR / f"detector_{video_path.stem}"
    if not DETECTOR_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Detector model not found: {DETECTOR_MODEL_PATH}. "
            "Set LENTA_DETECTOR_MODEL_PATH to a trained price-tag model."
        )

    processor_cls = _load_processor_class()
    processor = processor_cls(
        model_path=str(DETECTOR_MODEL_PATH),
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
