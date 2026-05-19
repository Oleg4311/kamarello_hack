from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import (
    DETECTOR_ENABLED,
    DETECTOR_MODEL_PATH,
    LLM_MODEL_PATH,
    LLM_REFINER_ENABLED,
    MAX_UPLOAD_MB,
    OCR_ENABLED,
    REPORT_DIR,
    UPLOAD_DIR,
    WORKER_TOKEN,
)
from app.schemas import JobCreateResponse, JobHistoryResponse, JobStatusResponse
from app.storage_service import load_jobs, save_jobs

app = FastAPI(title="Lenta ShelfVision API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://kamarello-hack.vercel.app",
        "https://kamarello-hack-git-main-olegs-projects-4acc0c1b.vercel.app",
        "http://localhost:5173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: Dict[str, Dict[str, Any]] = load_jobs()
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


class WorkerProgressRequest(BaseModel):
    progress: int = Field(ge=0, le=100)
    message: str = ""


class WorkerResultRequest(BaseModel):
    rows: list[dict[str, Any]]
    metrics: dict[str, Any] = Field(default_factory=dict)


class WorkerFailedRequest(BaseModel):
    error: str = "External worker failed"


def _now_iso() -> str:
    return datetime.utcnow().isoformat()


def _persist() -> None:
    save_jobs(JOBS)


def _require_worker(token: str | None) -> None:
    if WORKER_TOKEN and token != WORKER_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid worker token")


def save_report_for_job(job_id: str, rows: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    df = pd.DataFrame(rows)
    preview_df = df.head(20).astype(object).where(pd.notna(df.head(20)), None)
    csv_path = REPORT_DIR / f"{job_id}.csv"
    xlsx_path = REPORT_DIR / f"{job_id}.xlsx"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="price_tags")
        ws = writer.book["price_tags"]
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.font = cell.font.copy(bold=True)
        for column in ws.columns:
            letter = column[0].column_letter
            max_len = max(len(str(c.value)) if c.value is not None else 0 for c in column[:60])
            ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 42)

    job.update(
        {
            "status": "done",
            "progress": 100,
            "rows_count": len(df),
            "csv_path": str(csv_path),
            "xlsx_path": str(xlsx_path),
            "preview_rows": preview_df.to_dict(orient="records"),
            "metrics": metrics,
            "updated_at": _now_iso(),
            "finished_at": _now_iso(),
        }
    )
    _persist()


@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs", "health": "/api/health"}


@app.get("/api/health")
def api_health():
    return {"status": "ok", "service": "kamarello-backend"}


@app.get("/health")
def health():
    return {"status": "ok", "service": "kamarello-backend"}


@app.get("/api/runtime")
def api_runtime():
    return {
        "status": "ok",
        "service": "kamarello-backend",
        "processing_mode": "external-worker",
        "detector_enabled": DETECTOR_ENABLED,
        "detector_model_exists": DETECTOR_MODEL_PATH.exists(),
        "ocr_enabled": OCR_ENABLED,
        "llm_refiner_enabled": LLM_REFINER_ENABLED,
        "llm_model_exists": bool(LLM_MODEL_PATH) and Path(LLM_MODEL_PATH).exists(),
        "worker_token_required": bool(WORKER_TOKEN),
    }


@app.post("/api/jobs", response_model=JobCreateResponse)
async def create_job(file: UploadFile = File(...)):
    allowed = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail="Upload a video file: mp4, mov, avi, mkv or webm")

    job_id = str(uuid.uuid4())
    safe_name = Path(file.filename or f"video{suffix}").name
    upload_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
    written = 0

    with upload_path.open("wb") as buffer:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                upload_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"File too large. Limit: {MAX_UPLOAD_MB} MB")
            buffer.write(chunk)

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "filename": safe_name,
        "upload_path": str(upload_path),
        "rows_count": 0,
        "metrics": {},
        "preview_rows": [],
        "worker_message": "",
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }
    _persist()
    return JobCreateResponse(job_id=job_id, status="queued", message="Video accepted, waiting for worker")


@app.get("/api/history", response_model=list[JobHistoryResponse])
def get_history():
    jobs = sorted(JOBS.values(), key=lambda item: item.get("created_at", ""), reverse=True)
    result = []
    for job in jobs:
        job_id = job["job_id"]
        is_done = job.get("status") == "done"
        result.append(
            JobHistoryResponse(
                job_id=job_id,
                status=job.get("status", "queued"),
                progress=job.get("progress", 0),
                filename=job.get("filename", "unknown"),
                rows_count=job.get("rows_count", 0),
                created_at=job.get("created_at"),
                updated_at=job.get("updated_at"),
                error=job.get("error"),
                csv_url=f"/api/jobs/{job_id}/download.csv" if is_done else None,
                xlsx_url=f"/api/jobs/{job_id}/download.xlsx" if is_done else None,
            )
        )
    return result


@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    base = f"/api/jobs/{job_id}"
    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        progress=job["progress"],
        filename=job["filename"],
        rows_count=job.get("rows_count", 0),
        metrics=job.get("metrics", {}),
        preview_rows=job.get("preview_rows", []),
        error=job.get("error"),
        created_at=job.get("created_at"),
        updated_at=job.get("updated_at"),
        csv_url=f"{base}/download.csv" if job["status"] == "done" else None,
        xlsx_url=f"{base}/download.xlsx" if job["status"] == "done" else None,
    )


@app.get("/api/jobs/{job_id}/download.csv")
def download_csv(job_id: str):
    job = JOBS.get(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(status_code=404, detail="Report is not ready")
    return FileResponse(job["csv_path"], filename=f"lenta_price_tags_{job_id}.csv", media_type="text/csv")


@app.get("/api/jobs/{job_id}/download.xlsx")
def download_xlsx(job_id: str):
    job = JOBS.get(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(status_code=404, detail="Report is not ready")
    return FileResponse(
        job["xlsx_path"],
        filename=f"lenta_price_tags_{job_id}.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.get("/api/worker/jobs/next")
def worker_next_job(x_worker_token: str | None = Header(default=None)):
    _require_worker(x_worker_token)
    queued = sorted(
        (job for job in JOBS.values() if job.get("status") == "queued"),
        key=lambda item: item.get("created_at", ""),
    )
    if not queued:
        return {"job": None}

    job = queued[0]
    job["status"] = "processing"
    job["progress"] = 1
    job["worker_message"] = "Claimed by external worker"
    job["updated_at"] = _now_iso()
    _persist()
    return {
        "job": {
            "job_id": job["job_id"],
            "filename": job["filename"],
            "download_url": f"/api/worker/jobs/{job['job_id']}/input",
        }
    }


@app.get("/api/worker/jobs/{job_id}/input")
def worker_input(job_id: str, x_worker_token: str | None = Header(default=None)):
    _require_worker(x_worker_token)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    path = Path(job["upload_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Input file not found")
    return FileResponse(path, filename=job.get("filename", path.name))


@app.post("/api/worker/jobs/{job_id}/progress")
def worker_progress(job_id: str, payload: WorkerProgressRequest, x_worker_token: str | None = Header(default=None)):
    _require_worker(x_worker_token)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job["progress"] = payload.progress
    job["worker_message"] = payload.message
    job["updated_at"] = _now_iso()
    _persist()
    return {"status": "ok"}


@app.post("/api/worker/jobs/{job_id}/result")
def worker_result(job_id: str, payload: WorkerResultRequest, x_worker_token: str | None = Header(default=None)):
    _require_worker(x_worker_token)
    metrics = dict(payload.metrics)
    metrics.setdefault("mode", "external-worker")
    metrics.setdefault("price_tags", len(payload.rows))
    save_report_for_job(job_id, payload.rows, metrics)
    return {"status": "ok", "rows_count": len(payload.rows)}


@app.post("/api/worker/jobs/{job_id}/failed")
def worker_failed(job_id: str, payload: WorkerFailedRequest, x_worker_token: str | None = Header(default=None)):
    _require_worker(x_worker_token)
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job.update(
        {
            "status": "failed",
            "progress": 100,
            "error": payload.error,
            "updated_at": _now_iso(),
            "finished_at": _now_iso(),
        }
    )
    _persist()
    return {"status": "ok"}
