"""Правила разбора OCR-текста. Строки ценников синтетические."""

from __future__ import annotations

import pytest

from app.services.price_tag_parser import (
    _ean_checksum_ok,
    _norm,
    parse_price_tag_ocr,
)


def parse(*lines: str) -> dict[str, str]:
    return parse_price_tag_ocr({"merged_rows": list(lines)})


@pytest.mark.parametrize("code", ["4006381333931", "96385074"])
def test_valid_ean_accepted(code):
    assert _ean_checksum_ok(code)


@pytest.mark.parametrize("code", ["4006381333932", "96385075", "40063813339310", "400638133393", "abcdefgh"])
def test_invalid_ean_rejected(code):
    assert not _ean_checksum_ok(code)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("МОЛОКО ОТБОРНОЕ", "МОЛОКО ОТБОРНОЕ"),
        ("OLIVE OIL", "OLIVE OIL"),
        ("1O9,99", "109,99"),
        ("1ОО руб", "100 руб"),
        ("99,OO", "99,00"),
        ("O5", "05"),
    ],
)
def test_letter_o_becomes_zero_only_next_to_digits(raw, expected):
    assert _norm(raw) == expected


def test_uppercase_product_name_survives():
    assert parse("МОЛОКО ДЕРЕВЕНСКОЕ", "Цена 89,99")["product_name"] == "МОЛОКО ДЕРЕВЕНСКОЕ"


def test_prices_discount_and_barcode():
    result = parse(
        "Печенье овсяное",
        "Без карты 129,90",
        "По карте 99 90",
        "-23 %",
        "4006381333931",
    )
    assert result["price_default"] == "129.90"
    assert result["price_card"] == "99.90"
    assert result["price_discount"] == "99.90"
    assert result["discount_amount"] == "-23%"
    assert result["barcode"] == "4006381333931"


def test_invalid_barcode_not_reported():
    assert parse("Печенье овсяное", "4006381333932")["barcode"] == ""


def test_print_date_is_not_a_price():
    result = parse("Печенье овсяное", "99,90", "12.05.2026 14:35")
    assert result["print_datetime"] == "12.05.2026 14:35"
    assert result["price_discount"] == "99.90"


def test_date_alone_gives_no_price():
    result = parse("Печенье овсяное", "12.05.2026")
    assert result["price_discount"] == ""
    assert result["price_default"] == ""


def test_empty_ocr_gives_empty_fields():
    assert set(parse_price_tag_ocr({}).values()) == {""}
