"""Разбор ценника по расположению строк OCR на метке.

PP-OCRv5 читает строки по отдельности, поэтому смысл значения задаёт его место: крупное число - цена по карте,
двузначное число справа от него - копейки, число помельче с подходящим отношением - обычная цена,
текст над ценой - название. Каждая копия кропа (вариант обработки) разбирается отдельно: у них разный масштаб.
"""

from __future__ import annotations

import re
from typing import Any

WHOLE_RE = re.compile(r"\d{2,4}")
NAME_STOP_RE = re.compile(r"карт|цен|без|руб|штрих|скидк|%", re.IGNORECASE)
# Латинские буквы, неотличимые от кириллических (и то, во что OCR превращает часть кириллицы)
HOMOGLYPHS = str.maketrans("ABCEHKMOPTXaceopxyunmkr", "АВСЕНКМОРТХасеорхуипмкг")


def fix_homoglyphs(text: str) -> str:
    """В словах, где есть кириллица, латинские двойники заменяются; чисто латинские слова (бренды) не меняются."""
    words = []
    for word in text.split():
        cyrillic = len(re.findall(r"[А-Яа-яЁё]", word))
        latin = len(re.findall(r"[A-Za-z]", word))
        if cyrillic and cyrillic * 2 >= latin:
            word = word.translate(HOMOGLYPHS)
        words.append(word)
    return " ".join(words)


def variants(ocr_result: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Строки с рамками по вариантам обработки; вертикально прочитанные метки поворачиваются."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for line in ocr_result.get("raw_lines", []):
        box = line.get("boxes") or []
        text = str(line.get("text", "")).strip()
        if len(box) == 4 and text:
            grouped.setdefault(str(line.get("variant", "")), []).append(
                {"text": text, "box": [float(v) for v in box], "score": float(line.get("score", 0) or 0)}
            )
    return [_upright(lines) for lines in grouped.values()]


def _upright(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    long_lines = [x for x in lines if len(x["text"]) >= 4]
    vertical = [x for x in long_lines if (x["box"][3] - x["box"][1]) > 1.3 * (x["box"][2] - x["box"][0])]
    if not long_lines or len(vertical) * 2 <= len(long_lines):
        return lines
    # Верх букв смотрит вправо: поворот против часовой, (x, y) -> (y, -x)
    turned = []
    for x in lines:
        x1, y1, x2, y2 = x["box"]
        turned.append({**x, "box": [y1, -x2, y2, -x1]})
    return turned


def _height(line: dict[str, Any]) -> float:
    return line["box"][3] - line["box"][1]


def _center(line: dict[str, Any]) -> tuple[float, float]:
    x1, y1, x2, y2 = line["box"]
    return (x1 + x2) / 2, (y1 + y2) / 2


def big_number(lines: list[dict[str, Any]]) -> dict[str, Any] | None:
    numbers = [x for x in lines if WHOLE_RE.fullmatch(x["text"]) and len(x["text"]) >= 3]
    return max(numbers, key=_height, default=None)


def kopecks(lines: list[dict[str, Any]], big: dict[str, Any]) -> str:
    """Двузначное число правее середины крупной цены, на её высоте и заметно мельче."""
    bx, _ = _center(big)
    top, bottom, height = big["box"][1], big["box"][3], _height(big)
    found = []
    for x in lines:
        if x is big or not re.fullmatch(r"\d{2}", x["text"]):
            continue
        cx, cy = _center(x)
        if cx >= bx and top - 0.25 * height <= cy <= bottom + 0.1 * height and _height(x) < 0.7 * height:
            found.append((abs(x["box"][0] - big["box"][2]), x["text"]))
    return min(found)[1] if found else ""


def regular_price(lines: list[dict[str, Any]], big: dict[str, Any], discount: str) -> str:
    """Обычная цена: число мельче крупного, больше него в 1,03-1,9 раза; при известной скидке - ближайшее к расчётному."""
    card = int(big["text"])
    candidates = []
    for x in lines:
        match = re.fullmatch(r"(\d{3,4})(?:[.,]\d{2})?", x["text"])
        if x is big or not match or _height(x) >= 0.75 * _height(big):
            continue
        value = int(match.group(1))
        if card * 1.03 <= value <= card * 1.9:
            candidates.append(value)
    percent = re.search(r"\d+", discount or "")
    if percent and candidates:
        expected = card / max(1 - int(percent.group(0)) / 100, 0.1)
        best = min(candidates, key=lambda v: abs(v - expected))
        return str(best) if abs(best - expected) <= expected * 0.04 else ""
    return str(candidates[0]) if len(candidates) == 1 else ""


def name_lines(lines: list[dict[str, Any]], big: dict[str, Any] | None) -> list[dict[str, Any]]:
    chosen = []
    for x in lines:
        letters = len(re.findall(r"[A-Za-zА-Яа-яЁё]", x["text"]))
        if letters < 3 or x["score"] < 0.5 or NAME_STOP_RE.search(x["text"]) or letters * 2 < len(x["text"].replace(" ", "")):
            continue
        if big is not None and _center(x)[1] > big["box"][1] + 0.15 * _height(big):
            continue
        chosen.append(x)
    if not chosen:
        return []
    # Порядок чтения: строки сверху вниз, внутри строки слева направо
    row = sorted(_height(x) for x in chosen)[len(chosen) // 2] * 0.6
    chosen.sort(key=lambda x: _center(x)[1])
    rows: list[list[dict[str, Any]]] = []
    for x in chosen:
        if rows and _center(x)[1] - _center(rows[-1][0])[1] <= row:
            rows[-1].append(x)
        else:
            rows.append([x])
    return [x for group in rows[:5] for x in sorted(group, key=lambda item: item["box"][0])]


def product_name(ocr_result: dict[str, Any]) -> str:
    """Название из той копии кропа, где текст над ценой прочитан увереннее и полнее."""
    best, best_weight = "", 0.0
    for lines in variants(ocr_result):
        chosen = name_lines(lines, big_number(lines))
        weight = sum(x["score"] ** 3 * len(x["text"]) for x in chosen)
        if weight > best_weight:
            best, best_weight = " ".join(x["text"] for x in chosen), weight
    return fix_homoglyphs(best)


def prices(ocr_result: dict[str, Any], discount: str) -> tuple[str, str]:
    """Цена по карте и обычная цена голосованием по копиям кропа."""
    wholes: list[tuple[str, float]] = []
    kops: list[str] = []
    regular: list[str] = []
    for lines in variants(ocr_result):
        big = big_number(lines)
        if big is None:
            continue
        wholes.append((big["text"], _height(big)))
        kop = kopecks(lines, big)
        if kop:
            kops.append(kop)
        value = regular_price(lines, big, discount)
        if value:
            regular.append(value)
    if not wholes:
        return "", ""
    texts = [t.lstrip("0") or t for t, _ in wholes]
    whole = max(texts, key=texts.count)
    if len(whole) == 4:
        # К крупной цене часто прилипает соседний знак («2259» вместо «259»). Верим трём последним цифрам,
        # только если их отдельно прочитали не реже, чем все четыре: настоящие цены тоже бывают четырёхзначными
        shorter = [t for t in texts if len(t) == 3 and whole.endswith(t) and texts.count(t) >= texts.count(whole)]
        if shorter:
            whole = shorter[0]
    kop = max(kops, key=kops.count) if kops else ""
    return (f"{whole}.{kop}" if kop else whole), (max(regular, key=regular.count) if regular else "")
