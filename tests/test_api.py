"""API: очередь задач, worker-протокол, отчёты. Видео и строки синтетические."""

from __future__ import annotations

import io
import threading

import pandas as pd
from openpyxl import load_workbook

from app import main, storage_service

FAKE_VIDEO = b"not a real video"


def upload(api, name="shelf.mp4", data=FAKE_VIDEO):
    return api.post("/api/jobs", files={"file": (name, data, "video/mp4")})


def test_health_and_root(api):
    assert api.get("/api/health").json() == {"status": "ok", "service": "kamarello-backend"}
    assert api.get("/").json()["health"] == "/api/health"


def test_full_job_cycle(api):
    job_id = upload(api).json()["job_id"]
    assert api.get(f"/api/jobs/{job_id}").json()["status"] == "queued"
    assert api.get(f"/api/jobs/{job_id}/download.csv").status_code == 404

    claimed = api.get("/api/worker/jobs/next").json()["job"]
    assert claimed["job_id"] == job_id
    assert api.get("/api/worker/jobs/next").json() == {"job": None}
    assert api.get(claimed["download_url"]).content == FAKE_VIDEO

    api.post(f"/api/worker/jobs/{job_id}/progress", json={"progress": 40, "message": "x"})
    assert api.get(f"/api/jobs/{job_id}").json()["progress"] == 40

    rows = [{"product_name": "Тестовый товар", "price_card": "10.00", "x_min": 1}]
    assert api.post(f"/api/worker/jobs/{job_id}/result", json={"rows": rows}).json()["rows_count"] == 1

    job = api.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done"
    assert job["preview_rows"] == rows
    assert job["metrics"] == {"mode": "external-worker", "price_tags": 1}

    csv_bytes = api.get(job["csv_url"]).content
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    assert pd.read_csv(io.BytesIO(csv_bytes), encoding="utf-8-sig")["product_name"][0] == "Тестовый товар"
    sheet = load_workbook(io.BytesIO(api.get(job["xlsx_url"]).content))["price_tags"]
    assert sheet["A2"].value == "Тестовый товар"
    assert api.get("/api/history").json()[0]["csv_url"] == job["csv_url"]


def test_jobs_are_claimed_oldest_first(api):
    first = upload(api, "a.mp4").json()["job_id"]
    second = upload(api, "b.mp4").json()["job_id"]
    main.JOBS[first]["created_at"] = "2026-01-01T00:00:00"
    main.JOBS[second]["created_at"] = "2026-01-02T00:00:00"
    assert api.get("/api/worker/jobs/next").json()["job"]["job_id"] == first


def test_one_job_is_claimed_once_under_concurrency(api):
    job_id = upload(api).json()["job_id"]
    barrier = threading.Barrier(2)

    class SlowJob(dict):
        # Пауза между выбором задачи и её захватом: без блокировки оба потока окажутся здесь.
        def __setitem__(self, key, value):
            if key == "status":
                try:
                    barrier.wait(timeout=0.5)
                except threading.BrokenBarrierError:
                    pass
            super().__setitem__(key, value)

    main.JOBS[job_id] = SlowJob(main.JOBS[job_id])
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(main.worker_next_job(x_worker_token=None)))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert sorted(item["job"] is not None for item in results) == [False, True]


def test_worker_endpoints_require_token(api, monkeypatch):
    monkeypatch.setattr(main, "WORKER_TOKEN", "test-token")
    job_id = upload(api).json()["job_id"]
    assert api.get("/api/worker/jobs/next").status_code == 401
    assert api.get(f"/api/worker/jobs/{job_id}/input").status_code == 401
    for action, body in (("progress", {"progress": 1}), ("result", {"rows": []}), ("failed", {})):
        assert api.post(f"/api/worker/jobs/{job_id}/{action}", json=body).status_code == 401
    ok = api.get("/api/worker/jobs/next", headers={"X-Worker-Token": "test-token"})
    assert ok.json()["job"]["job_id"] == job_id


def test_failed_job(api):
    job_id = upload(api).json()["job_id"]
    api.post(f"/api/worker/jobs/{job_id}/failed", json={"error": "boom"})
    job = api.get(f"/api/jobs/{job_id}").json()
    assert (job["status"], job["error"], job["csv_url"]) == ("failed", "boom", None)


def test_rejects_non_video_and_unknown_job(api):
    assert upload(api, "notes.txt").status_code == 400
    assert api.get("/api/jobs/missing").status_code == 404
    assert api.post("/api/worker/jobs/missing/result", json={"rows": []}).status_code == 404


def test_upload_limit_removes_partial_file(api, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 4)
    assert upload(api).status_code == 413
    assert list(main.UPLOAD_DIR.iterdir()) == []
    assert main.JOBS == {}


def test_filename_is_sanitized(api):
    job_id = upload(api, "..\\..\\evil.mp4").json()["job_id"]
    assert main.JOBS[job_id]["filename"] == "evil.mp4"


def test_very_long_filename_is_accepted(api):
    response = upload(api, "полка" * 80 + ".mp4")
    assert response.status_code == 200
    name = main.JOBS[response.json()["job_id"]]["filename"]
    assert name.endswith(".mp4") and len(name.encode("utf-8")) <= main.MAX_FILENAME_BYTES


def test_report_text_is_not_a_formula_and_control_chars_are_removed(api):
    job_id = upload(api).json()["job_id"]
    rows = [{"product_name": "=1+1", "additional_info": "a\u0001b"}]
    assert api.post(f"/api/worker/jobs/{job_id}/result", json={"rows": rows}).status_code == 200
    content = api.get(f"/api/jobs/{job_id}/download.xlsx").content
    sheet = load_workbook(io.BytesIO(content))["price_tags"]
    assert (sheet["A2"].value, sheet["A2"].data_type) == ("=1+1", "s")
    assert sheet["B2"].value == "ab"


def test_empty_result_is_saved(api):
    job_id = upload(api).json()["job_id"]
    assert api.post(f"/api/worker/jobs/{job_id}/result", json={"rows": []}).status_code == 200
    assert api.get(f"/api/jobs/{job_id}/download.xlsx").status_code == 200


def test_missing_report_file_is_404(api):
    job_id = upload(api).json()["job_id"]
    api.post(f"/api/worker/jobs/{job_id}/result", json={"rows": [{"a": 1}]})
    (main.REPORT_DIR / f"{job_id}.csv").unlink()
    assert api.get(f"/api/jobs/{job_id}/download.csv").status_code == 404


def test_local_frontend_and_production_origins_allowed(api):
    for origin in ("http://localhost:5174", "https://kamarello-hack.vercel.app"):
        response = api.get("/api/health", headers={"Origin": origin})
        assert response.headers.get("access-control-allow-origin") == origin
    foreign = api.get("/api/health", headers={"Origin": "https://example.com"})
    assert "access-control-allow-origin" not in foreign.headers


def test_history_is_persisted_in_storage_dir(api):
    from app.config import STORAGE_DIR

    job_id = upload(api).json()["job_id"]
    assert job_id in storage_service.load_jobs()
    # Путь по умолчанию лежит рядом с uploads/ и reports/.
    import importlib.util

    spec = importlib.util.spec_from_file_location("fresh_storage", storage_service.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert fresh.STORAGE_FILE == STORAGE_DIR / "jobs.json"


def test_broken_history_file_does_not_crash(tmp_path, monkeypatch):
    broken = tmp_path / "jobs.json"
    broken.write_text("{oops", encoding="utf-8")
    monkeypatch.setattr(storage_service, "STORAGE_FILE", broken)
    assert storage_service.load_jobs() == {}
