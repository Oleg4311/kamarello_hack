from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from backend.app.services.mock_model import analyze_video  # noqa: E402

BACKEND_URL = os.getenv("BACKEND_URL", "https://kamarello-backend.onrender.com").rstrip("/")
WORKER_TOKEN = os.getenv("WORKER_TOKEN", "")
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "5"))
TMP_DIR = PROJECT_ROOT / "worker" / "tmp"
SAMPLE_DATA_DIR = PROJECT_ROOT / "backend" / "sample_data"


def headers() -> dict[str, str]:
    return {"X-Worker-Token": WORKER_TOKEN} if WORKER_TOKEN else {}


def post_progress(job_id: str, progress: int, message: str) -> None:
    requests.post(
        f"{BACKEND_URL}/api/worker/jobs/{job_id}/progress",
        json={"progress": progress, "message": message},
        headers=headers(),
        timeout=30,
    ).raise_for_status()


def dataframe_to_rows(df: pd.DataFrame) -> list[dict]:
    clean = df.astype(object).where(pd.notna(df), "")
    return clean.to_dict(orient="records")


def process_job(job: dict) -> None:
    job_id = job["job_id"]
    filename = job["filename"]
    job_dir = TMP_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / filename

    try:
        post_progress(job_id, 3, "Downloading input video")
        download_url = urljoin(f"{BACKEND_URL}/", job["download_url"].lstrip("/"))
        with requests.get(download_url, headers=headers(), stream=True, timeout=120) as response:
            response.raise_for_status()
            with input_path.open("wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file.write(chunk)

        post_progress(job_id, 10, "Running YOLO/OCR pipeline")
        df = analyze_video(input_path, SAMPLE_DATA_DIR, lambda p: post_progress(job_id, max(10, min(95, p)), "Processing"))
        rows = dataframe_to_rows(df)
        metrics = {
            "mode": df.attrs.get("mode", "external-worker-yolo11-ocr"),
            "price_tags": len(rows),
            "unique_barcodes": int(df["barcode"].astype(str).replace("", pd.NA).nunique()) if "barcode" in df.columns else 0,
        }

        post_progress(job_id, 97, "Uploading result")
        requests.post(
            f"{BACKEND_URL}/api/worker/jobs/{job_id}/result",
            json={"rows": rows, "metrics": metrics},
            headers=headers(),
            timeout=120,
        ).raise_for_status()
        print(f"done {job_id}: {len(rows)} rows")

    except Exception as exc:
        requests.post(
            f"{BACKEND_URL}/api/worker/jobs/{job_id}/failed",
            json={"error": str(exc)},
            headers=headers(),
            timeout=30,
        )
        print(f"failed {job_id}: {exc}")


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    print(f"worker connected to {BACKEND_URL}")
    while True:
        response = requests.get(f"{BACKEND_URL}/api/worker/jobs/next", headers=headers(), timeout=30)
        response.raise_for_status()
        job = response.json().get("job")
        if not job:
            time.sleep(POLL_INTERVAL_SECONDS)
            continue
        process_job(job)


if __name__ == "__main__":
    main()
