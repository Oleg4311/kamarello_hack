from __future__ import annotations

import re
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from pydantic import BaseModel, Field

from app.config import (
    CORS_ORIGINS,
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
        # dev-сервер Vite и docker compose из этого репозитория
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        *CORS_ORIGINS,
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: Dict[str, Dict[str, Any]] = load_jobs()
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
# Эндпоинты выполняются в пуле потоков: все изменения JOBS идут под этой блокировкой.
JOBS_LOCK = threading.RLock()
# Запас под префикс "<uuid>_" в пределах 255 байт на имя файла.
MAX_FILENAME_BYTES = 180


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
    with JOBS_LOCK:
        save_jobs(JOBS)


def _safe_filename(filename: str) -> str:
    """Имя без каталогов и запрещённых символов, не длиннее лимита файловой системы."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r'[\x00-\x1f<>:"|?*]', "_", name)
    suffix = Path(name).suffix
    stem = name[: len(name) - len(suffix)]
    limit = MAX_FILENAME_BYTES - len(suffix.encode("utf-8"))
    stem = stem.encode("utf-8")[:limit].decode("utf-8", errors="ignore")
    return f"{stem}{suffix}"


def _excel_safe(value: Any) -> Any:
    return ILLEGAL_CHARACTERS_RE.sub("", value) if isinstance(value, str) else value


def _report_response(job_id: str, key: str, extension: str, media_type: str) -> FileResponse:
    job = JOBS.get(job_id)
    if not job or job.get("status") != "done" or not Path(job.get(key, "")).is_file():
        raise HTTPException(status_code=404, detail="Report is not ready")
    return FileResponse(job[key], filename=f"lenta_price_tags_{job_id}.{extension}", media_type=media_type)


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
        df.apply(lambda column: column.map(_excel_safe)).to_excel(writer, index=False, sheet_name="price_tags")
        ws = writer.book["price_tags"]
        # Распознанный текст, начинающийся с "=", остаётся текстом, а не формулой.
        for sheet_row in ws.iter_rows():
            for cell in sheet_row:
                if cell.data_type == "f":
                    cell.data_type = "s"
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.font = cell.font.copy(bold=True)
        for column in ws.columns:
            letter = column[0].column_letter
            max_len = max(len(str(c.value)) if c.value is not None else 0 for c in column[:60])
            ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 42)

    with JOBS_LOCK:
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
    safe_name = _safe_filename(file.filename or f"video{suffix}")
    upload_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
    written = 0

    with upload_path.open("wb") as buffer:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                break
            buffer.write(chunk)

    if written > MAX_UPLOAD_BYTES:
        # Удаляем после закрытия: Windows не даёт удалить открытый файл.
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail=f"File too large. Limit: {MAX_UPLOAD_MB} MB")

    with JOBS_LOCK:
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
    with JOBS_LOCK:
        snapshot = list(JOBS.values())
    jobs = sorted(snapshot, key=lambda item: item.get("created_at", ""), reverse=True)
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
    return _report_response(job_id, "csv_path", "csv", "text/csv")


@app.get("/api/jobs/{job_id}/download.xlsx")
def download_xlsx(job_id: str):
    return _report_response(
        job_id,
        "xlsx_path",
        "xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.get("/api/worker/jobs/next")
def worker_next_job(x_worker_token: str | None = Header(default=None)):
    _require_worker(x_worker_token)
    # Выбор и захват задачи атомарны, чтобы два worker'а не получили одно видео.
    with JOBS_LOCK:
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
    with JOBS_LOCK:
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
    with JOBS_LOCK:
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
