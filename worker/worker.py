from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.config import DETECTOR_ENABLED, SAMPLE_DATA_DIR  # noqa: E402
from app.services.mock_model import analyze_video  # noqa: E402

BACKEND_URL = os.getenv("BACKEND_URL", "https://kamarello-backend.onrender.com").rstrip("/")
WORKER_TOKEN = os.getenv("WORKER_TOKEN", "")
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "5"))
TMP_DIR = PROJECT_ROOT / "worker" / "tmp"


def headers() -> dict[str, str]:
    return {"X-Worker-Token": WORKER_TOKEN} if WORKER_TOKEN else {}


def post_progress(job_id: str, progress: int, message: str) -> None:
    requests.post(
        f"{BACKEND_URL}/api/worker/jobs/{job_id}/progress",
        json={"progress": progress, "message": message},
        headers=headers(),
        timeout=30,
    ).raise_for_status()


def report_progress(job_id: str, progress: int, message: str) -> None:
    """Прогресс необязателен: сбой сети не должен прерывать обработку видео."""
    try:
        post_progress(job_id, progress, message)
    except requests.RequestException as exc:
        print(f"progress update skipped for {job_id}: {exc}")


def safe_input_name(filename: str) -> str:
    """Имя файла от сервера не должно уводить запись за пределы каталога задачи."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].replace(":", "_")
    return name if name not in {"", ".", ".."} else "input.mp4"


def dataframe_to_rows(df: pd.DataFrame) -> list[dict]:
    clean = df.astype(object).where(pd.notna(df), "")
    return clean.to_dict(orient="records")


def process_job(job: dict) -> None:
    job_id = job["job_id"]
    filename = job["filename"]
    job_dir = TMP_DIR / safe_input_name(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / safe_input_name(filename)

    try:
        report_progress(job_id, 3, "Downloading input video")
        download_url = urljoin(f"{BACKEND_URL}/", job["download_url"].lstrip("/"))
        with requests.get(download_url, headers=headers(), stream=True, timeout=120) as response:
            response.raise_for_status()
            with input_path.open("wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file.write(chunk)

        report_progress(job_id, 10, "Running YOLO/OCR pipeline")
        df = analyze_video(
            input_path,
            SAMPLE_DATA_DIR,
            lambda p: report_progress(job_id, max(10, min(95, p)), "Processing"),
        )
        rows = dataframe_to_rows(df)
        metrics = {
            "mode": df.attrs.get("mode", "external-worker-yolo11-ocr"),
            "price_tags": len(rows),
            "unique_barcodes": int(df["barcode"].astype(str).replace("", pd.NA).nunique()) if "barcode" in df.columns else 0,
        }

        report_progress(job_id, 97, "Uploading result")
        requests.post(
            f"{BACKEND_URL}/api/worker/jobs/{job_id}/result",
            json={"rows": rows, "metrics": metrics},
            headers=headers(),
            timeout=120,
        ).raise_for_status()
        print(f"done {job_id}: {len(rows)} rows")

    except Exception as exc:
        print(f"failed {job_id}: {exc}")
        try:
            requests.post(
                f"{BACKEND_URL}/api/worker/jobs/{job_id}/failed",
                json={"error": str(exc)},
                headers=headers(),
                timeout=30,
            ).raise_for_status()
        except requests.RequestException as report_exc:
            print(f"could not report failure for {job_id}: {report_exc}")

    finally:
        # Скачанные видео не накапливаются на диске worker'а.
        shutil.rmtree(job_dir, ignore_errors=True)


def fetch_next_job() -> dict | None:
    """Следующая задача или None. Временные сбои сети не останавливают worker."""
    try:
        response = requests.get(f"{BACKEND_URL}/api/worker/jobs/next", headers=headers(), timeout=30)
        if response.status_code in {401, 403}:
            raise SystemExit("backend rejected the worker token: check WORKER_TOKEN")
        response.raise_for_status()
        return response.json().get("job")
    except (requests.RequestException, ValueError) as exc:
        print(f"backend is unavailable, will retry: {exc}")
        return None


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    print(f"worker connected to {BACKEND_URL}")
    if not DETECTOR_ENABLED:
        print("WARNING: LENTA_USE_CV_DETECTOR=0 - demo mode, videos are NOT analyzed, rows are not real results")
    while True:
        job = fetch_next_job()
        if not job:
            time.sleep(POLL_INTERVAL_SECONDS)
            continue
        process_job(job)


if __name__ == "__main__":
    main()
