"""Worker и выбор режима обработки. Сеть заменена заглушками, данные синтетические."""

from __future__ import annotations

import pandas as pd
import pytest
import requests

import worker
from app.services import mock_model


class FakeResponse:
    def __init__(self, status=200, payload=None, content=b"video"):
        self.status_code = status
        self._payload = payload
        self.content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self._payload

    def iter_content(self, chunk_size):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture
def demo_mode(monkeypatch):
    monkeypatch.setattr(mock_model, "DETECTOR_ENABLED", False)
    monkeypatch.setattr(mock_model.time, "sleep", lambda _: None)


def test_demo_without_samples_returns_synthetic_rows(tmp_path, demo_mode):
    df = mock_model.analyze_video(tmp_path / "shelf.mp4", tmp_path)
    assert df.attrs["mode"] == "generated-mock-adapter"
    assert list(df.columns) == mock_model.REQUIRED_COLUMNS
    assert 8 <= len(df) <= 16


def test_demo_with_sample_csv_replays_it(tmp_path, demo_mode):
    pd.DataFrame([{"product_name": "synthetic"}]).to_csv(tmp_path / "clip.csv", index=False)
    video = tmp_path / "12345678-1234-1234-1234-123456789012_clip.mp4"
    df = mock_model.analyze_video(video, tmp_path)
    assert df.attrs["mode"] == "sample-csv-adapter"
    assert df["filename"].tolist() == ["clip.mp4"]
    assert df["product_name"].tolist() == ["synthetic"]


def test_detector_mode_never_falls_back_to_fake_rows(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from app.services import cv_detector_adapter

    monkeypatch.setattr(mock_model, "DETECTOR_ENABLED", True)
    monkeypatch.setattr(cv_detector_adapter, "DETECTOR_MODEL_PATH", tmp_path / "absent.pt")
    with pytest.raises(FileNotFoundError):
        mock_model.analyze_video(tmp_path / "shelf.mp4", tmp_path)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("shelf.mp4", "shelf.mp4"),
        ("../../etc/passwd", "passwd"),
        ("..\\..\\run.bat", "run.bat"),
        ("C:evil.mp4", "C_evil.mp4"),
        ("..", "input.mp4"),
        ("", "input.mp4"),
    ],
)
def test_input_name_stays_inside_job_dir(raw, expected):
    assert worker.safe_input_name(raw) == expected


def run_job(monkeypatch, tmp_path, analyze, post_status=lambda url: 200):
    posts = []

    def fake_post(url, json=None, **kwargs):
        posts.append((url.rsplit("/", 1)[-1], json))
        return FakeResponse(post_status(url))

    monkeypatch.setattr(worker, "TMP_DIR", tmp_path)
    monkeypatch.setattr(worker, "analyze_video", analyze)
    monkeypatch.setattr(worker.requests, "post", fake_post)
    monkeypatch.setattr(worker.requests, "get", lambda *a, **k: FakeResponse())
    worker.process_job({"job_id": "job-1", "filename": "a.mp4", "download_url": "/api/x"})
    return posts


def ok_analyze(path, sample_dir, progress):
    assert path.read_bytes() == b"video"
    progress(50)
    df = pd.DataFrame([{"barcode": "1", "x": None}, {"barcode": "1", "x": 2}, {"barcode": "", "x": 3}])
    df.attrs["mode"] = "test-mode"
    return df


def test_result_is_uploaded_and_input_removed(monkeypatch, tmp_path):
    posts = run_job(monkeypatch, tmp_path, ok_analyze)
    name, body = posts[-1]
    assert name == "result"
    assert body["metrics"] == {"mode": "test-mode", "price_tags": 3, "unique_barcodes": 1}
    assert body["rows"][0]["x"] == ""
    assert not (tmp_path / "job-1").exists()


def test_progress_errors_do_not_fail_the_job(monkeypatch, tmp_path):
    posts = run_job(monkeypatch, tmp_path, ok_analyze, lambda url: 502 if url.endswith("progress") else 200)
    assert posts[-1][0] == "result"


def test_processing_error_is_reported_and_does_not_raise(monkeypatch, tmp_path):
    def broken(*args):
        raise RuntimeError("no model")

    posts = run_job(monkeypatch, tmp_path, broken)
    assert posts[-1] == ("failed", {"error": "no model"})


def test_unreachable_backend_during_failure_report_does_not_raise(monkeypatch, tmp_path):
    def broken(*args):
        raise RuntimeError("no model")

    posts = run_job(monkeypatch, tmp_path, broken, lambda url: 503)
    assert posts[-1][0] == "failed"


def test_polling_survives_network_errors(monkeypatch):
    def offline(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(worker.requests, "get", offline)
    assert worker.fetch_next_job() is None
    monkeypatch.setattr(worker.requests, "get", lambda *a, **k: FakeResponse(502))
    assert worker.fetch_next_job() is None


def test_polling_stops_on_wrong_token(monkeypatch):
    monkeypatch.setattr(worker.requests, "get", lambda *a, **k: FakeResponse(401))
    with pytest.raises(SystemExit):
        worker.fetch_next_job()
