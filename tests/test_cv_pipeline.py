"""Лёгкая часть CV-цепочки на синтетических картинках: нужен только OpenCV.

YOLO, OCR-движки и веса не используются: их ответы заменены заглушками.
"""

from __future__ import annotations

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from app.services import cv_detector_adapter as adapter  # noqa: E402
from app.services import ocr_service  # noqa: E402
from app.services.image_io import read_image  # noqa: E402


def picture(height=60, width=90):
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    image[10:30, 10:50] = 0
    return image


def test_read_image_with_cyrillic_path(tmp_path):
    folder = tmp_path / "ценники"
    folder.mkdir()
    ok, encoded = cv2.imencode(".png", picture())
    assert ok
    (folder / "полка.png").write_bytes(encoded.tobytes())
    assert read_image(folder / "полка.png").shape == (60, 90, 3)


def test_read_image_missing_or_empty(tmp_path):
    (tmp_path / "empty.jpg").write_bytes(b"")
    assert read_image(tmp_path / "empty.jpg") is None
    assert read_image(tmp_path / "absent.jpg") is None


def test_ocr_payload_orders_lines_top_to_bottom():
    results = {
        "r0_x": [
            {"text": "99,90", "score": 0.9, "boxes": [0, 100, 50, 120]},
            {"text": "Печенье", "score": 0.9, "boxes": [0, 10, 50, 30]},
        ]
    }
    payload = ocr_service.ocr_result_to_payload(results)
    assert payload["merged_rows"] == ["Печенье", "99,90"]
    assert "Печенье" in payload["markdown_table"]


def test_ocr_lines_survive_without_tabulate(monkeypatch):
    def no_tabulate(self, *args, **kwargs):
        raise ImportError("tabulate")

    monkeypatch.setattr(ocr_service.pd.DataFrame, "to_markdown", no_tabulate)
    results = {"r0_x": [{"text": "Печенье", "score": 0.9, "boxes": [0, 10, 50, 30]}]}
    payload = ocr_service.ocr_result_to_payload(results)
    assert payload["merged_rows"] == ["Печенье"]
    assert payload["markdown_table"] == ""


@pytest.mark.parametrize(
    "text, score, noise",
    [("Печенье", 0.9, False), ("99,90", 0.9, False), ("-20%", 0.9, False), ("Печенье", 0.2, True), ("ab", 0.9, True)],
)
def test_noise_filter(text, score, noise):
    assert ocr_service._line_is_probably_noise(text, score) is noise


def make_records(tmp_path, monkeypatch, ocr_by_crop):
    monkeypatch.setattr(adapter, "REPORT_DIR", tmp_path)
    crops = tmp_path / "detector_video" / "crops"
    crops.mkdir(parents=True)
    records = []
    for index, name in enumerate(ocr_by_crop):
        (crops / name).write_bytes(b"x")
        records.append({"crop_file": name, "quality_score": index / 10, "frame_timestamp_ms": 100, "x_min": 5})
    monkeypatch.setattr(
        adapter,
        "extract_ocr_payload",
        lambda path, orientation=None: {"merged_rows": ocr_by_crop[path.name], "raw_lines": []},
    )
    monkeypatch.setattr(adapter, "read_codes_from_image", lambda path: {"qr": "", "barcode": ""})
    return records


def test_adapter_votes_across_frames_and_fixes_orientation(tmp_path, monkeypatch):
    texts = {"best.jpg": ["Цена 99,90"], "f1.jpg": ["Цена 99,99"], "f2.jpg": ["Цена 99,99"]}
    records = make_records(tmp_path, monkeypatch, texts)[:1]
    records[0]["extra_crops"] = "f1.jpg|f2.jpg|missing.jpg"
    seen = []

    def fake_ocr(path, orientation=None):
        seen.append((path.name, orientation))
        return {"merged_rows": texts[path.name], "raw_lines": [{"text": texts[path.name][0]}], "orientation": "r90ccw"}

    monkeypatch.setattr(adapter, "extract_ocr_payload", fake_ocr)
    df = adapter._records_to_result_frame(tmp_path / "video.mp4", records)
    assert df["price_discount"].tolist() == ["99.99"]
    assert seen == [("best.jpg", None), ("f1.jpg", "r90ccw"), ("f2.jpg", "r90ccw")]
    assert "frames=3" in df["additional_info"][0]


def test_adapter_keeps_only_rows_with_price_evidence(tmp_path, monkeypatch):
    records = make_records(tmp_path, monkeypatch, {"tag.jpg": ["Печенье овсяное", "Цена 99,90"], "noise.jpg": []})
    df = adapter._records_to_result_frame(tmp_path / "video.mp4", records)
    assert list(df.columns) == adapter.REQUIRED_COLUMNS
    assert len(df) == 1
    assert df["price_discount"][0] == "99.90"
    assert "crop=tag.jpg" in df["additional_info"][0]
    assert "rejected" not in df["additional_info"][0]


def test_adapter_marks_rows_when_nothing_passed_the_filter(tmp_path, monkeypatch):
    records = make_records(tmp_path, monkeypatch, {"a.jpg": [], "b.jpg": []})
    df = adapter._records_to_result_frame(tmp_path / "video.mp4", records)
    assert len(df) == 2
    assert all("rejected=no_price_tag_evidence" in value for value in df["additional_info"])
    # Первыми идут кропы с лучшей оценкой качества.
    assert "crop=b.jpg" in df["additional_info"][0]


def test_adapter_respects_crop_limit(tmp_path, monkeypatch):
    records = make_records(tmp_path, monkeypatch, {"a.jpg": ["Цена 10,00"], "b.jpg": ["Цена 20,00"]})
    monkeypatch.setattr(adapter, "MAX_CROPS_PER_VIDEO", 1)
    df = adapter._records_to_result_frame(tmp_path / "video.mp4", records)
    assert df["price_discount"].tolist() == ["20.00"]


@pytest.fixture
def detector_core(monkeypatch):
    """Модуль трекера с заглушкой вместо ultralytics."""
    import importlib
    import sys
    import types

    fake = types.ModuleType("ultralytics")
    fake.YOLO = object
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    sys.modules.pop("app.services.price_tag_detector_core", None)
    module = importlib.import_module("app.services.price_tag_detector_core")
    yield module
    sys.modules.pop("app.services.price_tag_detector_core", None)


def test_crop_saved_to_cyrillic_path(tmp_path, detector_core):
    target = tmp_path / "видео" / "кроп.jpg"
    target.parent.mkdir()
    assert detector_core.write_jpeg(target, picture())
    assert read_image(target).shape == (60, 90, 3)


def test_expand_bbox_is_clamped_to_frame(detector_core):
    assert detector_core.expand_bbox(0, 0, 100, 50, 105, 60, 0.1) == (0, 0, 105, 55)


def test_track_keeps_best_frames_spread_in_time(detector_core):
    track = detector_core.Track(track_id=1)
    for frame, (time_ms, quality) in enumerate([(0, 0.5), (50, 0.7), (400, 0.6), (800, 0.9), (1200, 0.1)]):
        track.update(detector_core.FrameSnapshot(time_ms, (0, 0, 1, 1), 0.5, 0, quality), frame, keep=3)
    assert [(s.frame_timestamp_ms, s.quality_score) for s in track.top] == [(800, 0.9), (50, 0.7), (400, 0.6)]


def test_track_keeps_best_snapshot(detector_core):
    track = detector_core.Track(track_id=1)
    for frame, quality in enumerate((0.2, 0.9, 0.5)):
        track.update(detector_core.FrameSnapshot(0, (0, 0, 1, 1), 0.5, 0, quality), frame)
    assert track.best.quality_score == 0.9
    assert track.last_seen_frame == 2
