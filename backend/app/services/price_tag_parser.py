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
# Буква O (латинская или кириллическая) рядом с цифрой — это почти всегда ноль.
OCR_ZERO_RE = re.compile(r"(?:(?<=\d)|(?<=\d[,.]))[O\u041e]|[O\u041e](?=\d)")

NO_CARD_MARKERS = (
    "без карты",
    "без карт",
    "базовая",
)

CARD_MARKERS = (
    "с картой",
    "с карта",
    "по карте",
    "карта",
)

STOP_MARKERS = (
    "%",
    "карт",
    "цена",
    "руб",
    "штрих",
    "barcode",
    "qr",
)

INFO_MARKERS = (
    "0.75", "0,75", "0.25", "0,25", "0.5", "0,5",
    "л", "ml", "мл",
    "франц", "герман", "росси", "итал", "испан",
    "сух", "полусух", "бел", "красн", "роз",
    "безалкоголь", "газ", "негаз",
)

COLOR_MAP = {
    "красный": "красный",
    "красн": "красный",
    "белый": "белый",
    "бел": "белый",
    "розовый": "розовый",
    "роз": "розовый",
    "бордо": "бордо",
    "игристое": "игристое",
}


def _lines(ocr_result: dict[str, Any]) -> list[str]:
    merged = [
        str(x).strip()
        for x in ocr_result.get("merged_rows", [])
        if str(x).strip()
    ]

    if merged:
        return merged

    raw = []
    for item in ocr_result.get("raw_lines", []):
        text = str(item.get("text", "")).strip()
        if text:
            raw.append(text)

    plain = [
        x.strip()
        for x in str(ocr_result.get("plain_text", "")).splitlines()
        if x.strip()
    ]

    return raw or plain


def _norm(text: str) -> str:
    text = text.replace("|", " ").replace("\u20bd", " р ")
    # Меняем только O возле цифр: названия товаров ("МОЛОКО") остаются как есть.
    previous = None
    while previous != text:
        previous = text
        text = OCR_ZERO_RE.sub("0", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _ean_checksum_ok(code: str) -> bool:
    # ВАЖНО:
    # раньше здесь возвращалось True для 14-значных и прочих невалидных кодов.
    # Из-за этого OCR-мусор мог попадать в barcode.
    if len(code) not in (8, 13) or not code.isdigit():
        return False

    digits = [int(ch) for ch in code]
    body, check = digits[:-1], digits[-1]

    if len(code) == 8:
        total = sum(
            d * (3 if i % 2 == 0 else 1)
            for i, d in enumerate(body)
        )
    else:
        total = sum(
            d * (1 if i % 2 == 0 else 3)
            for i, d in enumerate(body)
        )

    return (10 - total % 10) % 10 == check


def _looks_like_text_line(line: str) -> bool:
    stripped = line.strip()

    letters = re.findall(rf"[A-Za-z{CYR}]", stripped)
    if len(stripped) < 5 or len(letters) < 3:
        return False

    noisy = len(
        re.findall(
            rf"[^A-Za-z{CYR}0-9\s.,%\-+/(){{}}:;'\"]",
            stripped,
        )
    )

    if noisy / max(len(stripped), 1) > 0.20:
        return False

    latin = len(re.findall(r"[A-Za-z]", stripped))
    cyr = len(re.findall(rf"[{CYR}]", stripped))

    # Для русских ценников много латиницы при почти полном отсутствии кириллицы —
    # почти всегда OCR-мусор.
    if latin > cyr * 0.7 and cyr < 4:
        return False

    return True


def _is_garbage_line(line: str) -> bool:
    stripped = line.strip()

    if not stripped:
        return True

    letters = re.findall(rf"[A-Za-z{CYR}]", stripped)
    cyr = re.findall(rf"[{CYR}]", stripped)
    latin = re.findall(r"[A-Za-z]", stripped)
    digits = re.findall(r"\d", stripped)

    if len(stripped) < 6:
        return True

    if len(letters) < 4:
        return True

    # Для названия товара нужна хотя бы минимальная кириллица.
    if len(cyr) < 2 and len(digits) < 4:
        return True

    # Смесь латиницы и кириллицы часто появляется от OCR на QR/шуме.
    if len(latin) > len(cyr) * 0.7:
        return True

    tokens = stripped.split()
    if tokens:
        short_tokens = [token for token in tokens if len(token) <= 2]
        if len(tokens) >= 4 and len(short_tokens) / len(tokens) > 0.6:
            return True

    bad = re.findall(
        rf"[^A-Za-z{CYR}0-9\s.,%\-+/(){{}}:;'\"]",
        stripped,
    )

    if len(bad) / max(len(stripped), 1) > 0.12:
        return True

    if len(digits) > len(letters) * 2:
        return True

    # Примерные признаки OCR-каши: много разных одиночных букв без нормальных слов.
    normal_words = re.findall(rf"[{CYR}]{{3,}}", stripped.lower())
    if len(normal_words) == 0:
        return True

    return False


def _price_candidates(line: str) -> list[str]:
    prices = []

    # Дата печати "12.05.2026" не должна читаться как цена 12.05.
    line = DATE_RE.sub(" ", line)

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


def _box_height(line: dict[str, Any]) -> float:
    box = line.get("boxes") or []
    return float(box[3] - box[1]) if len(box) == 4 else 0.0


def _big_price(ocr_result: dict[str, Any], discount: str) -> tuple[str, str]:
    """Цена по карте и обычная цена по строкам OCR одного поворота.

    Крупная цена - самое высокое отдельное число из 2-4 цифр; копейки - отдельное двузначное число
    заметно мельче. Обычная цена - число, которое при скидке даёт крупную (допуск 3%).
    Ответ берётся голосованием по вариантам обработки.
    """
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for line in ocr_result.get("raw_lines", []):
        by_variant.setdefault(str(line.get("variant", "")), []).append(line)

    votes: dict[str, int] = {}
    kop_votes: dict[str, int] = {}
    default_votes: dict[str, int] = {}
    for lines in by_variant.values():
        numbers = [(str(x.get("text", "")).strip(), _box_height(x)) for x in lines]
        numbers = [(t, h) for t, h in numbers if re.fullmatch(r"\d{2,4}", t)]
        wholes = [(t, h) for t, h in numbers if len(t) >= 3]
        if not wholes:
            continue
        big, big_h = max(wholes, key=lambda item: item[1])
        votes[big] = votes.get(big, 0) + 1
        for t, h in numbers:
            if len(t) == 2 and h < big_h * 0.7:
                kop_votes[t] = kop_votes.get(t, 0) + 1
        percent = re.search(r"\d+", discount or "")
        if percent:
            expected = int(big) / (1 - int(percent.group(0)) / 100)
            near = [t for t, _ in wholes if t != big and abs(int(t) - expected) <= expected * 0.03]
            for t in near:
                default_votes[t] = default_votes.get(t, 0) + 1
    if not votes:
        return "", ""
    whole = max(votes, key=votes.get)
    kop = max(kop_votes, key=kop_votes.get) if kop_votes else ""
    card = f"{whole}.{kop}" if kop else whole
    default = max(default_votes, key=default_votes.get) if default_votes else ""
    return card, default


def parse_price_tag_ocr(
    ocr_result: dict[str, Any],
    crop_path: Path | None = None,
) -> dict[str, str]:
    result = dict(PRICE_FIELDS)

    lines = [_norm(line) for line in _lines(ocr_result)]
    lines = [line for line in lines if line]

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

    if not result["price_card"]:
        card, default = _big_price(ocr_result, result["discount_amount"])
        if card:
            result["price_card"] = card
            if default and not result["price_default"]:
                result["price_default"] = default

    result["price_discount"] = _largest_lower_price(lines)

    if (
        not result["price_card"]
        and result["price_discount"]
        and any(marker in text_lower for marker in CARD_MARKERS[:3])
    ):
        result["price_card"] = result["price_discount"]

    info = [
        line
        for line in lines
        if not _is_garbage_line(line)
        and any(marker in line.lower() for marker in INFO_MARKERS)
    ]
    result["additional_info"] = "; ".join(dict.fromkeys(info[:4]))

    for marker, value in COLOR_MAP.items():
        if marker in text_lower:
            result["color"] = value
            break

    special = re.search(
        r"\b\d+\s*по\s*цен[еы]\s*\d+\b",
        text_lower,
    )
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

        if _is_garbage_line(line):
            continue

        letters_count = len(re.findall(rf"[A-Za-z{CYR}]", line))

        if _price_candidates(line) and letters_count < 8:
            continue

        top_lines.append(line)

    result["product_name"] = " ".join(top_lines[:4])

    code_source_lines = [
        line
        for line in lines[:8]
        if not _is_garbage_line(line)
        and not _price_candidates(line)
        and not DISCOUNT_RE.search(line)
        and not BARCODE_RE.search(line)
    ]

    short_codes = re.findall(
        r"(?<!\d)(\d{3,7})(?!\d)",
        "\n".join(code_source_lines),
    )

    if short_codes:
        result["id_sku"] = short_codes[0]
        result["code"] = short_codes[-1]

    return result
