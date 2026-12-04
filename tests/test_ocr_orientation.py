"""Чтение ценников, снятых повёрнутыми на 90 градусов. Строки и рамки синтетические."""

from __future__ import annotations

import pytest

from app.config import OCR_PADDLE_LANG, OCR_TRY_ROTATIONS
from app.services.price_tag_parser import _big_price, parse_price_tag_ocr


def line(text: str, height: int, variant: str = "r90ccw:normalized_x2") -> dict:
    return {"text": text, "score": 0.95, "boxes": [0, 0, 40, height], "variant": variant}


def test_rotations_are_on_and_paddle_reads_latin_digits_by_default():
    assert OCR_TRY_ROTATIONS is True
    assert OCR_PADDLE_LANG == "en"


def test_big_price_with_kopecks_and_regular_price_from_discount():
    raw = [line("-25%", 30), line("259", 120), line("99", 40), line("347", 36)]
    assert _big_price({"raw_lines": raw}, "-25%") == ("259.99", "347")


def test_big_price_is_chosen_by_vote_across_variants():
    raw = [line("259", 120, "a"), line("99", 40, "a"), line("255", 120, "b"), line("99", 40, "b"),
           line("259", 118, "c"), line("99", 38, "c")]
    card, _ = _big_price({"raw_lines": raw}, "")
    assert card == "259.99"


def test_regular_price_must_match_the_discount():
    raw = [line("259", 120), line("99", 40), line("812", 36)]
    assert _big_price({"raw_lines": raw}, "-25%") == ("259.99", "")


def test_no_numbers_no_price():
    assert _big_price({"raw_lines": [line("Мёд", 30)]}, "-10%") == ("", "")


def test_parser_uses_big_price_when_no_card_marker_is_read():
    parsed = parse_price_tag_ocr({"raw_lines": [line("-36%", 30), line("234", 120), line("99", 40)],
                                  "merged_rows": ["-36%", "234", "99"]})
    assert parsed["price_card"] == "234.99"
    assert parsed["discount_amount"] == "-36%"


def test_marker_based_price_card_is_not_overridden():
    parsed = parse_price_tag_ocr({"merged_rows": ["С картой 99,99", "Без карты 120,00"],
                                  "raw_lines": [line("500", 200)]})
    assert parsed["price_card"] == "99.99"


@pytest.fixture
def ocr_service():
    pytest.importorskip("cv2")
    from app.services import ocr_service as module

    return module


@pytest.mark.parametrize("text, score, noise", [("259", 0.9, False), ("99", 0.9, False), ("99", 0.5, True),
                                                 ("ab", 0.9, True), ("7", 0.99, True)])
def test_standalone_numbers_are_not_noise(ocr_service, text, score, noise):
    assert ocr_service._line_is_probably_noise(text, score) is noise


def test_orientation_variants_cover_both_quarter_turns(ocr_service):
    import numpy as np

    variants = ocr_service.orientation_variants(np.zeros((20, 10, 3), dtype=np.uint8))
    assert set(variants) == {"r0", "r90cw", "r90ccw"}
    assert variants["r90cw"].shape[:2] == (10, 20)


def test_color_copy_is_added_for_ocr(ocr_service):
    import numpy as np

    variants = ocr_service.preprocess_variants(np.zeros((20, 10, 3), dtype=np.uint8))
    assert variants["color_x3"].shape == (60, 30, 3)


def test_glued_digit_is_dropped_only_when_the_short_reading_is_as_frequent():
    glued = [line("2259", 120, "a"), line("259", 120, "b")]
    assert _big_price({"raw_lines": glued}, "")[0] == "259"
    real = [line("1299", 120, "a"), line("1299", 120, "b"), line("299", 120, "c")]
    assert _big_price({"raw_lines": real}, "")[0] == "1299"


def test_name_is_taken_above_the_price_and_latin_lookalikes_are_fixed():
    raw = [{"text": "Мед ЧAСТНAЯ", "score": 0.9, "boxes": [0, 0, 300, 40], "variant": "v"},
           {"text": "ZUEGG", "score": 0.9, "boxes": [0, 50, 120, 90], "variant": "v"},
           {"text": "259", "score": 0.99, "boxes": [100, 200, 300, 340], "variant": "v"},
           {"text": "99", "score": 0.9, "boxes": [310, 200, 360, 240], "variant": "v"},
           {"text": "Без карты", "score": 0.9, "boxes": [320, 100, 460, 130], "variant": "v"}]
    parsed = parse_price_tag_ocr({"raw_lines": raw})
    assert parsed["product_name"] == "Мед ЧАСТНАЯ ZUEGG"
    assert parsed["price_card"] == "259.99"
