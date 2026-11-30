"""Примеры в репозитории должны оставаться выдуманными и совместимыми с демо-режимом."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from app.services import mock_model
from app.services.price_tag_parser import _ean_checksum_ok

SAMPLES = Path(__file__).resolve().parents[1] / "backend" / "sample_data"
FILES = sorted(SAMPLES.rglob("*.csv"))


def assert_internal_barcodes(values):
    for value in values:
        assert value.startswith("200") and _ean_checksum_ok(value), value


def test_samples_are_in_the_synthetic_folder():
    assert len(FILES) == 6
    assert all("synthetic" in path.parts for path in FILES)


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.stem)
def test_sample_uses_only_internal_barcodes(path):
    df = pd.read_csv(path, dtype=str)
    assert_internal_barcodes(df["barcode"])
    assert_internal_barcodes(df["qr_code_barcode"])
    assert df["filename"].str.fullmatch(r"demo_\d{2}\.mp4").all()


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.stem)
def test_sample_replay_keeps_report_columns(path, monkeypatch):
    monkeypatch.setattr(mock_model, "DETECTOR_ENABLED", False)
    monkeypatch.setattr(mock_model.time, "sleep", lambda _: None)
    df = mock_model.analyze_video(Path(f"{path.stem}.mp4"), SAMPLES)
    assert df.attrs["mode"] == "sample-csv-adapter"
    assert list(df.columns) == mock_model.REQUIRED_COLUMNS
    assert len(df) > 0


def test_generated_demo_uses_only_internal_barcodes():
    assert_internal_barcodes(item[1] for item in mock_model.DEMO_PRODUCTS)
