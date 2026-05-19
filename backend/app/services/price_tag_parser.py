from __future__ import annotations

import re
from pathlib import Path
from typing import Any

PRICE_FIELDS = {
    "product_name": "",
    "price_default": "",
    "price_card": "",
    "price_discount": "",
    "barcode": "",
    "discount_amount": "",
    "id_sku": "",
    "print_datetime": "",
    "code": "",
    "additional_info": "",
    "color": "",
    "special_symbols": "",
}

CYR = "\u0410-\u042f\u0430-\u044f\u0401\u0451"
PRICE_RE = re.compile(r"(?<!\d)(\d{2,4})\s*(?:[,.]|\s)\s*(\d{2})(?!\d)")
BARCODE_RE = re.compile(r"(?<!\d)(\d{8,14})(?!\d)")
DISCOUNT_RE = re.compile(r"-\s?\d{1,2}\s?%")
DATE_RE = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}(?:\s+\d{1,2}:\d{2})?\b")

NO_CARD_MARKERS = ("\u0431\u0435\u0437 \u043a\u0430\u0440\u0442\u044b", "\u0431\u0435\u0437 \u043a\u0430\u0440\u0442", "\u0431\u0430\u0437\u043e\u0432\u0430\u044f")
CARD_MARKERS = ("\u0441 \u043a\u0430\u0440\u0442\u043e\u0439", "\u0441 \u043a\u0430\u0440\u0442\u0430", "\u043f\u043e \u043a\u0430\u0440\u0442\u0435", "\u043a\u0430\u0440\u0442\u0430")
STOP_MARKERS = ("%", "\u043a\u0430\u0440\u0442", "\u0446\u0435\u043d\u0430", "\u0440\u0443\u0431", "\u0448\u0442\u0440\u0438\u0445", "barcode", "qr")
INFO_MARKERS = (
    "0.75", "0,75", "0.25", "0,25", "0.5", "0,5", "\u043b", "ml", "\u043c\u043b",
    "\u0444\u0440\u0430\u043d\u0446", "\u0433\u0435\u0440\u043c\u0430\u043d", "\u0440\u043e\u0441\u0441\u0438", "\u0438\u0442\u0430\u043b", "\u0438\u0441\u043f\u0430\u043d",
    "\u0441\u0443\u0445", "\u043f\u043e\u043b\u0443\u0441\u0443\u0445", "\u0431\u0435\u043b", "\u043a\u0440\u0430\u0441\u043d", "\u0440\u043e\u0437",
    "\u0431\u0435\u0437\u0430\u043b\u043a\u043e\u0433\u043e\u043b\u044c", "\u0433\u0430\u0437", "\u043d\u0435\u0433\u0430\u0437",
)
COLOR_MAP = {
    "\u043a\u0440\u0430\u0441\u043d\u044b\u0439": "\u043a\u0440\u0430\u0441\u043d\u044b\u0439",
    "\u043a\u0440\u0430\u0441\u043d": "\u043a\u0440\u0430\u0441\u043d\u044b\u0439",
    "\u0431\u0435\u043b\u044b\u0439": "\u0431\u0435\u043b\u044b\u0439",
    "\u0431\u0435\u043b": "\u0431\u0435\u043b\u044b\u0439",
    "\u0440\u043e\u0437\u043e\u0432\u044b\u0439": "\u0440\u043e\u0437\u043e\u0432\u044b\u0439",
    "\u0440\u043e\u0437": "\u0440\u043e\u0437\u043e\u0432\u044b\u0439",
    "\u0431\u043e\u0440\u0434\u043e": "\u0431\u043e\u0440\u0434\u043e",
    "\u0438\u0433\u0440\u0438\u0441\u0442\u043e\u0435": "\u0438\u0433\u0440\u0438\u0441\u0442\u043e\u0435",
}


def _lines(ocr_result: dict[str, Any]) -> list[str]:
    merged = [str(x).strip() for x in ocr_result.get("merged_rows", []) if str(x).strip()]
    if merged:
        return merged
    raw = []
    for item in ocr_result.get("raw_lines", []):
        text = str(item.get("text", "")).strip()
        if text:
            raw.append(text)
    plain = [x.strip() for x in str(ocr_result.get("plain_text", "")).splitlines() if x.strip()]
    return raw or plain


def _norm(text: str) -> str:
    text = text.replace("|", " ").replace("\u20bd", " \u0440 ")
    text = text.replace("O", "0").replace("\u041e", "0")
    return re.sub(r"\s+", " ", text).strip()


def _ean_checksum_ok(code: str) -> bool:
    if len(code) not in (8, 13) or not code.isdigit():
        return True
    digits = [int(ch) for ch in code]
    body, check = digits[:-1], digits[-1]
    if len(code) == 8:
        total = sum(d * (3 if i % 2 == 0 else 1) for i, d in enumerate(body))
    else:
        total = sum(d * (1 if i % 2 == 0 else 3) for i, d in enumerate(body))
    return (10 - total % 10) % 10 == check


def _looks_like_text_line(line: str) -> bool:
    stripped = line.strip()
    letters = re.findall(rf"[A-Za-z{CYR}]", stripped)
    if len(stripped) < 5 or len(letters) < 3:
        return False
    noisy = len(re.findall(rf"[^A-Za-z{CYR}0-9\s.,%\-+/(){{}}:;'\"]", stripped))
    if noisy / max(len(stripped), 1) > 0.25:
        return False
    latin = len(re.findall(r"[A-Za-z]", stripped))
    cyr = len(re.findall(rf"[{CYR}]", stripped))
    if latin > cyr * 2 and cyr < 4:
        return False
    return True


def _price_candidates(line: str) -> list[str]:
    prices = []
    for rub, kop in PRICE_RE.findall(line):
        value = f"{rub}.{kop}"
        try:
            number = float(value)
        except ValueError:
            continue
        if 10 <= number <= 99999:
            prices.append(value)
    return prices


def _first_price(line: str) -> str:
    prices = _price_candidates(line)
    return prices[0] if prices else ""


def _largest_lower_price(lines: list[str]) -> str:
    scored = []
    for index, line in enumerate(lines):
        lower_weight = index / max(len(lines), 1)
        for price in _price_candidates(line):
            try:
                scored.append((lower_weight, float(price), price))
            except ValueError:
                continue
    if not scored:
        return ""
    return sorted(scored, key=lambda x: (x[0], x[1]), reverse=True)[0][2]


def parse_price_tag_ocr(ocr_result: dict[str, Any], crop_path: Path | None = None) -> dict[str, str]:
    result = dict(PRICE_FIELDS)
    lines = [_norm(line) for line in _lines(ocr_result)]
    text = "\n".join(lines)
    text_lower = text.lower()

    discount = DISCOUNT_RE.search(text)
    if discount:
        result["discount_amount"] = discount.group(0).replace(" ", "")

    for barcode in BARCODE_RE.findall(text):
        if _ean_checksum_ok(barcode):
            result["barcode"] = barcode
            break

    dates = DATE_RE.findall(text)
    if dates:
        result["print_datetime"] = dates[-1]

    for line in lines:
        lower = line.lower()
        price = _first_price(line)
        if not price:
            continue
        if any(marker in lower for marker in NO_CARD_MARKERS):
            result["price_default"] = price
        elif any(marker in lower for marker in CARD_MARKERS):
            result["price_card"] = price

    result["price_discount"] = _largest_lower_price(lines)
    if not result["price_card"] and any(marker in text_lower for marker in CARD_MARKERS[:3]):
        result["price_card"] = result["price_discount"]

    info = [line for line in lines if any(marker in line.lower() for marker in INFO_MARKERS)]
    result["additional_info"] = "; ".join(dict.fromkeys(info[:4]))

    for marker, value in COLOR_MAP.items():
        if marker in text_lower:
            result["color"] = value
            break

    special = re.search(r"\b\d+\s*\u043f\u043e\s*\u0446\u0435\u043d[\u0435\u044b]\s*\d+\b", text_lower)
    if special:
        result["special_symbols"] = special.group(0)

    top_lines = []
    for line in lines[:8]:
        lower = line.lower()
        if BARCODE_RE.search(line) or DISCOUNT_RE.search(line):
            continue
        if any(marker in lower for marker in STOP_MARKERS):
            continue
        if not _looks_like_text_line(line):
            continue
        letters_count = len(re.findall(rf"[A-Za-z{CYR}]", line))
        if _price_candidates(line) and letters_count < 8:
            continue
        top_lines.append(line)
    result["product_name"] = " ".join(top_lines[:4])

    code_source_lines = [
        line for line in lines[:8]
        if not _price_candidates(line) and not DISCOUNT_RE.search(line) and not BARCODE_RE.search(line)
    ]
    short_codes = re.findall(r"(?<!\d)(\d{3,7})(?!\d)", "\n".join(code_source_lines))
    if short_codes:
        result["id_sku"] = short_codes[0]
        result["code"] = short_codes[-1]

    return result
