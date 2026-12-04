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
    FRAMES_PER_TRACK,
    LLM_REFINER_ENABLED,
    MAX_CROPS_PER_VIDEO,
    REPORT_DIR,
)
from app.services.barcode_service import read_codes_from_image
from app.services.llm_text_refiner import refine_with_llm
from app.services.consensus import dedup_tracks, merge_frames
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


def _frame_files(record: dict, crops_dir: Path) -> list[Path]:
    """Кроп лучшего кадра метки и кропы остальных отобранных кадров (если детектор их сохранил)."""
    names = [str(record.get("crop_file", "") or "")]
    names += [n for n in str(record.get("extra_crops", "") or "").split("|") if n]
    return [crops_dir / n for n in names if n and (crops_dir / n).exists()]


def _read_track(record: dict, crops_dir: Path) -> dict | None:
    """OCR и разбор каждого отобранного кадра метки; ориентация определяется по первому кадру с текстом."""
    files = _frame_files(record, crops_dir)
    if not files:
        return None

    frames: list[dict] = []
    orientation: str | None = None
    accepted = False
    ocr_lines = 0
    codes: dict = {}

    for index, path in enumerate(files):
        ocr_result = extract_ocr_payload(path, orientation)
        lines = len(ocr_result.get("raw_lines", []))
        ocr_lines += lines
        if orientation is None and lines:
            orientation = ocr_result.get("orientation") or None

        parsed = parse_price_tag_ocr(ocr_result, path)

        if LLM_REFINER_ENABLED:
            parsed = refine_with_llm(ocr_result.get("markdown_table") or ocr_result.get("plain_text", ""), parsed)

        frame_codes = read_codes_from_image(path) if index == 0 else {}
        if frame_codes.get("barcode") and not parsed.get("barcode"):
            parsed["barcode"] = frame_codes["barcode"]
        if index == 0:
            codes = frame_codes

        accepted = accepted or _has_price_tag_evidence(ocr_result, parsed, frame_codes)
        frames.append(parsed)

    return {
        "record": record,
        "frames": frames,
        "parsed": merge_frames(frames),
        "codes": codes,
        "accepted": accepted,
        "ocr_lines": ocr_lines,
        "orientation": orientation or "",
        "quality": float(record.get("quality_score", 0) or 0),
    }


def _records_to_result_frame(video_path: Path, records: list[dict]) -> pd.DataFrame:
    crops_dir = REPORT_DIR / f"detector_{video_path.stem}" / "crops"
    records = sorted(records, key=lambda item: float(item.get("quality_score", 0) or 0), reverse=True)

    tracks = [t for t in (_read_track(r, crops_dir) for r in records[:MAX_CROPS_PER_VIDEO]) if t]
    accepted = dedup_tracks([t for t in tracks if t["accepted"]])
    rejected = [t for t in tracks if not t["accepted"]]

    def to_row(track: dict, rejected_flag: bool) -> dict:
        record = track["record"]
        meta = (
            f"pipeline=yolo_ocr_rules; "
            f"ocr_lines={track['ocr_lines']}; "
            f"frames={len(track['frames'])}; "
            f"merged_tracks={track.get('merged_tracks', 1)}; "
            f"orientation={track['orientation']}; "
            f"llm={'used' if LLM_REFINER_ENABLED else 'disabled'}; "
            f"crop={record.get('crop_file', '')}; "
            f"track_id={record.get('track_id', '')}; "
            f"confidence={record.get('confidence', '')}; "
            f"quality={record.get('quality_score', '')}; "
            f"sharpness={record.get('sharpness', '')}"
        )
        return _result_row(video_path, record, str(record.get("crop_file", "")), track["parsed"], track["codes"], meta,
                           rejected=rejected_flag)

    rows = [to_row(t, False) for t in accepted]

    if not rows and rejected:
        rejected.sort(key=lambda item: item["quality"], reverse=True)
        rows = [to_row(t, True) for t in rejected[: min(20, MAX_CROPS_PER_VIDEO)]]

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
        frames_per_track=FRAMES_PER_TRACK,
    )

    if progress_callback:
        progress_callback(15)
    records = processor.process_video(str(video_path))
    if progress_callback:
        progress_callback(90)

    if not records:
        return None
    return _records_to_result_frame(video_path, records)
