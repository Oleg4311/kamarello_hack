"""Сравнение отчёта распознавания с эталонной таблицей.

    python scripts/evaluate.py result.csv truth.csv [--json out.json]

Строки отчёта сопоставляются со строками разметки жадно по сумме совпадений: штрихкод, цена по карте,
скидка, обычная цена и сходство названий. Затем считаются полнота (сколько меток разметки найдено),
точность (сколько строк отчёта соответствуют метке) и доля верных значений каждого поля среди сопоставленных.
Каждая метка разметки может быть сопоставлена только одной строкой: дубли одной метки считаются лишними.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

MISSING = {"", "нет", "nan", "none"}
MATCH_THRESHOLD = 3.0


def _money(value: object) -> str:
    text = str(value or "").strip().replace(",", ".")
    if text.lower() in MISSING:
        return ""
    return re.sub(r"[^\d.]", "", text)


def _whole(value: object) -> str:
    return _money(value).split(".")[0]


def _percent(value: object) -> str:
    match = re.search(r"\d+", str(value or ""))
    return match.group(0) if match else ""


def _digits(value: object) -> str:
    return re.sub(r"\D", "", str(value or ""))


def _words(text: object) -> set[str]:
    return {w for w in re.findall(r"[a-zа-яё0-9]{3,}", str(text or "").lower().replace("ё", "е"))}


def name_similarity(a: object, b: object) -> float:
    """Сходство названий: среднее из доли общих слов и посимвольного сходства без пробелов и регистра."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    jaccard = len(wa & wb) / len(wa | wb)
    ca = re.sub(r"\W", "", str(a).lower().replace("ё", "е"))
    cb = re.sub(r"\W", "", str(b).lower().replace("ё", "е"))
    return (jaccard + SequenceMatcher(None, ca, cb).ratio()) / 2


def pair_score(pred: dict, truth: dict) -> float:
    score = 0.0
    pb, tb = _digits(pred.get("barcode")), _digits(truth.get("barcode"))
    if pb and tb and pb == tb:
        score += 6
    pc, tc = _whole(pred.get("price_card")), _whole(truth.get("price_card"))
    if pc and tc and pc == tc:
        score += 3
    pd, td = _percent(pred.get("discount_amount")), _percent(truth.get("discount_amount"))
    if pd and td and pd == td:
        score += 1.5
    pdef, tdef = _whole(pred.get("price_default")), _whole(truth.get("price_default"))
    if pdef and tdef and pdef == tdef:
        score += 1.5
    score += 3 * name_similarity(pred.get("product_name"), truth.get("product_name"))
    return score


def match(preds: list[dict], truths: list[dict]) -> list[tuple[int, int, float]]:
    pairs = sorted(((pair_score(p, t), i, j) for i, p in enumerate(preds) for j, t in enumerate(truths)), reverse=True)
    used_p: set[int] = set()
    used_t: set[int] = set()
    result = []
    for score, i, j in pairs:
        if score < MATCH_THRESHOLD:
            break
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        result.append((i, j, score))
    return result


def evaluate(preds: list[dict], truths: list[dict]) -> dict:
    pairs = match(preds, truths)
    n = len(pairs)

    def share(hit: int, total: int) -> float | None:
        return round(hit / total, 3) if total else None

    stats = {
        "строк в отчёте": len(preds),
        "меток в разметке": len(truths),
        "сопоставлено": n,
        "полнота (меток найдено)": share(n, len(truths)),
        "точность (строк по делу)": share(n, len(preds)),
    }
    fields = {
        "цена по карте (с копейками)": lambda p, t: _money(p.get("price_card")) != "" and _money(p.get("price_card")) == _money(t.get("price_card")),
        "цена по карте (целая часть)": lambda p, t: _whole(p.get("price_card")) != "" and _whole(p.get("price_card")) == _whole(t.get("price_card")),
        "обычная цена (целая часть)": lambda p, t: _whole(p.get("price_default")) != "" and _whole(p.get("price_default")) == _whole(t.get("price_default")),
        "скидка": lambda p, t: _percent(p.get("discount_amount")) != "" and _percent(p.get("discount_amount")) == _percent(t.get("discount_amount")),
        "штрихкод": lambda p, t: _digits(p.get("barcode")) != "" and _digits(p.get("barcode")) == _digits(t.get("barcode")),
    }
    by_field = {}
    for label, check in fields.items():
        truth_has = [(i, j) for i, j, _ in pairs if label_present(label, truths[j])]
        hit = sum(1 for i, j in truth_has if check(preds[i], truths[j]))
        by_field[label] = {"верно": hit, "из": len(truth_has), "доля": share(hit, len(truth_has))}
    sims = [name_similarity(preds[i].get("product_name"), truths[j].get("product_name")) for i, j, _ in pairs]
    by_field["название (среднее сходство)"] = {"доля": round(sum(sims) / len(sims), 3) if sims else None}
    by_field["название (сходство не ниже 0,8)"] = {"верно": sum(s >= 0.8 for s in sims), "из": len(sims), "доля": share(sum(s >= 0.8 for s in sims), len(sims))}
    stats["поля среди сопоставленных"] = by_field
    # Отдельно: сколько уникальных значений разметки вообще найдено в отчёте (не зависит от сопоставления)
    stats["уникальных цен по карте (целая часть) найдено в отчёте"] = {
        "верно": len({_whole(p.get("price_card")) for p in preds} & {_whole(t.get("price_card")) for t in truths} - {""}),
        "из": len({_whole(t.get("price_card")) for t in truths} - {""}),
    }
    return stats


def label_present(label: str, truth: dict) -> bool:
    key = {"цена": "price_card", "обыч": "price_default", "скид": "discount_amount", "штри": "barcode"}[label[:4]]
    return str(truth.get(key) or "").strip().lower() not in MISSING


def read_csv(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result")
    parser.add_argument("truth")
    parser.add_argument("--json", dest="json_path")
    args = parser.parse_args()
    stats = evaluate(read_csv(args.result), read_csv(args.truth))
    for key, value in stats.items():
        if isinstance(value, dict) and "из" not in value:
            print(f"{key}:")
            for name, v in value.items():
                print(f"  {name}: {v}")
        else:
            print(f"{key}: {value}")
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
