"""Объединение результатов чтения одной метки по нескольким кадрам и склейка дублей меток.

OCR на одном кадре ошибается: путает цифры, теряет копейки и слова. Для метки, снятой в нескольких кадрах,
значения поля выбираются голосованием, а названия - как наиболее похожее на остальные чтения.
"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any, Iterable

NAME_MERGE_SIMILARITY = 0.5


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-zа-я0-9]{3,}", str(text or "").lower().replace("ё", "е")))


def name_similarity(a: str, b: str) -> float:
    """Среднее из доли общих слов и посимвольного сходства без пробелов и регистра, 0..1."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    jaccard = len(wa & wb) / len(wa | wb)
    ca = re.sub(r"\W", "", str(a).lower().replace("ё", "е"))
    cb = re.sub(r"\W", "", str(b).lower().replace("ё", "е"))
    return (jaccard + SequenceMatcher(None, ca, cb).ratio()) / 2


def _vote(values: Iterable[str]) -> str:
    """Самое частое непустое значение; при равенстве - встреченное раньше (кадры идут от лучшего)."""
    items = [v for v in values if v]
    if not items:
        return ""
    counts = Counter(items)
    top = max(counts.values())
    return next(v for v in items if counts[v] == top)


def consensus_price(values: Iterable[str]) -> str:
    """Рубли и копейки голосуются раздельно: копейки есть не на каждом кадре и не должны отменять рубли."""
    items = [str(v).strip() for v in values if str(v).strip()]
    if not items:
        return ""
    wholes = [v.split(".")[0] for v in items]
    whole = _vote(wholes)
    kopecks = [v.split(".")[1] for v in items if "." in v and v.split(".")[0] == whole]
    kop = _vote(kopecks)
    return f"{whole}.{kop}" if kop else whole


def consensus_name(names: list[str]) -> str:
    """Название, наиболее похожее на остальные чтения; на одном кадре возможен обрыв слов."""
    candidates = [n.strip() for n in names if n and n.strip()]
    if len(candidates) <= 2:
        return max(candidates, key=len, default="")
    best, best_score = candidates[0], -1.0
    for i, a in enumerate(candidates):
        score = sum(name_similarity(a, b) for j, b in enumerate(candidates) if i != j) + 0.001 * len(a)
        if score > best_score:
            best, best_score = a, score
    return best


def merge_frames(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Одно значение каждого поля по чтениям одной метки. Кадры идут от лучшего."""
    if not frames:
        return {}
    merged = {key: _vote(str(f.get(key, "") or "") for f in frames) for key in frames[0]}
    merged["price_card"] = consensus_price(f.get("price_card", "") for f in frames)
    merged["price_default"] = consensus_price(f.get("price_default", "") for f in frames)
    merged["price_discount"] = consensus_price(f.get("price_discount", "") for f in frames)
    merged["product_name"] = consensus_name([str(f.get("product_name", "") or "") for f in frames])
    return merged


def same_tag(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Два трека - одна физическая метка: тот же штрихкод либо та же цена и скидка при похожих названиях."""
    ba, bb = str(a.get("barcode", "")), str(b.get("barcode", ""))
    if ba and bb:
        return ba == bb

    def whole(d: dict) -> str:
        return str(d.get("price_card", "")).split(".")[0]

    if not whole(a) or whole(a) != whole(b):
        return False
    da, db = str(a.get("discount_amount", "")), str(b.get("discount_amount", ""))
    if da and db and da != db:
        return False
    na, nb = str(a.get("product_name", "")), str(b.get("product_name", ""))
    if na and nb:
        return name_similarity(na, nb) >= NAME_MERGE_SIMILARITY
    return False


def dedup_tracks(tracks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Склеивает треки одной метки (трек мог оборваться и начаться заново). Элемент трека: {"frames": [...], "parsed": {...}, ...}."""
    groups: list[list[dict[str, Any]]] = []
    for track in tracks:
        for group in groups:
            if any(same_tag(track["parsed"], other["parsed"]) for other in group):
                group.append(track)
                break
        else:
            groups.append([track])

    result = []
    for group in groups:
        if len(group) == 1:
            result.append(group[0])
            continue
        group.sort(key=lambda t: t.get("quality", 0), reverse=True)
        frames = [frame for t in group for frame in t["frames"]]
        merged = dict(group[0])
        merged["frames"] = frames
        merged["parsed"] = merge_frames(frames)
        merged["merged_tracks"] = len(group)
        result.append(merged)
    return result
