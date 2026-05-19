# Kamarello external worker

Render backend is now a light API/job storage. This worker does the heavy YOLO/OCR work locally or in Colab.

## Env

```bash
BACKEND_URL=https://kamarello-backend.onrender.com
WORKER_TOKEN=the-same-token-as-render
POLL_INTERVAL_SECONDS=5
LENTA_DETECTOR_MODEL_PATH=/path/to/best.pt
LENTA_USE_CV_DETECTOR=1
LENTA_USE_OCR=1
LENTA_OCR_ENGINE=auto
LENTA_USE_LLM_REFINER=0
LENTA_MAX_CROPS_PER_VIDEO=80
```

## Local run

```bash
pip install -r worker/requirements.txt
python worker/worker.py
```

`LENTA_OCR_ENGINE=auto` uses PaddleOCR first. If PaddleOCR fails at runtime, the worker falls back to EasyOCR instead of returning empty OCR rows.

## Flow

1. Frontend uploads video to Render.
2. Render creates a queued job.
3. Worker polls `/api/worker/jobs/next`.
4. Worker downloads input video.
5. Worker runs `backend.app.services.mock_model.analyze_video`.
6. Worker posts rows to `/api/worker/jobs/{job_id}/result`.
7. Render creates CSV/XLSX for frontend download.
