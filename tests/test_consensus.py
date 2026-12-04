"""Объединение чтений нескольких кадров, склейка дублей меток и оценочный скрипт. Данные синтетические."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from app.services.consensus import consensus_name, consensus_price, dedup_tracks, merge_frames, same_tag
from app.services.price_tag_parser import PRICE_FIELDS

ROOT = Path(__file__).resolve().parents[1]


def tag(**values: str) -> dict:
    return {**PRICE_FIELDS, **values}


def test_price_votes_rubles_and_kopecks_separately():
    assert consensus_price(["259", "255", "259.99", "2259"]) == "259.99"
    assert consensus_price(["259", "", "259"]) == "259"
    assert consensus_price(["", ""]) == ""


def test_name_closest_to_other_readings_wins():
    names = ["Мед ЧАСТНАЯ ПАСЕКА таежный 500г", "Мед ЧАСТНАЯ ПАСЕКА таежны 500г", "зы мосат"]
    assert consensus_name(names).startswith("Мед ЧАСТНАЯ")


def test_merge_frames_takes_majority_and_keeps_best_frame_on_tie():
    merged = merge_frames([tag(discount_amount="-25%", price_card="259"), tag(discount_amount="-26%", price_card="259.99")])
    assert merged["discount_amount"] == "-25%"
    assert merged["price_card"] == "259.99"


def test_same_price_with_different_names_stays_two_tags():
    first = tag(price_card="259.99", discount_amount="-25%", product_name="Десерт фруктовый апельсин 330г")
    second = tag(price_card="259.99", discount_amount="-25%", product_name="Варенье малиновое домашнее 250г")
    assert not same_tag(first, second)
    assert same_tag(first, tag(price_card="259", discount_amount="-25%", product_name="Десерт фруктовый апельсин 330"))


def test_barcode_decides_when_both_tracks_have_it():
    assert same_tag(tag(barcode="4006381333931"), tag(barcode="4006381333931"))
    assert not same_tag(tag(barcode="4006381333931", price_card="10"), tag(barcode="96385074", price_card="10"))


def test_broken_track_is_merged_into_one_row():
    parsed = tag(price_card="305.99", discount_amount="-16%", product_name="Мед горный 500г")
    tracks = [{"parsed": dict(parsed), "frames": [dict(parsed)], "quality": q} for q in (0.4, 0.9)]
    result = dedup_tracks(tracks)
    assert len(result) == 1
    assert result[0]["merged_tracks"] == 2
    assert result[0]["quality"] == 0.9
    assert len(result[0]["frames"]) == 2


def load_evaluate():
    spec = importlib.util.spec_from_file_location("evaluate_script", ROOT / "scripts" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluation_counts_duplicates_as_extra_rows():
    evaluate = load_evaluate()
    truth = [{"price_card": "259,99", "discount_amount": "-25%", "product_name": "Десерт апельсин", "barcode": "1",
              "price_default": "347,00"}]
    row = {"price_card": "259.99", "discount_amount": "-25%", "product_name": "", "barcode": "", "price_default": ""}
    stats = evaluate.evaluate([row, dict(row)], truth)
    assert stats["сопоставлено"] == 1
    assert stats["полнота (меток найдено)"] == 1.0
    assert stats["точность (строк по делу)"] == 0.5
    assert stats["поля среди сопоставленных"]["цена по карте (с копейками)"]["верно"] == 1
