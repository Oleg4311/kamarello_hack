# Kamarello Hack

Prototype for Lenta Tech Life Hack: Vercel React frontend uploads shelf videos, Render FastAPI stores jobs and reports, and an external Colab/local worker runs YOLO11/OCR/LLM processing.

## Architecture

Current deployed scheme:

`Vercel frontend -> Render lightweight backend -> Colab/local worker -> CSV/XLSX download`

Frontend: https://kamarello-hack.vercel.app

Backend: https://kamarello-backend.onrender.com

Vercel only serves the React app. Render only stores uploads, job state, and CSV/XLSX reports. Heavy YOLO/OCR/LLM processing runs in `worker/worker.py` on a local machine or Colab.

## API

- `GET /` returns backend status and links.
- `GET /api/health` returns `{"status":"ok","service":"kamarello-backend"}`.
- `POST /api/jobs` accepts multipart video upload as `file`.
- `GET /api/jobs/{job_id}` returns status, progress, metrics, preview rows, and report URLs.
- `GET /api/jobs/{job_id}/download.csv` downloads CSV.
- `GET /api/jobs/{job_id}/download.xlsx` downloads XLSX.
- `GET /api/worker/jobs/next` is used by the external worker.

## Processing Pipeline

The primary path is computer vision plus OCR, not VLM:

1. Frontend uploads video to Render.
2. Render creates a queued job and does not start ML processing.
3. External worker polls `/api/worker/jobs/next`.
4. Worker downloads the video from Render.
5. YOLO11 detects price tags in video frames.
6. Tracking keeps the best crop for each detected tag.
7. PaddleOCR reads text from crop variants.
8. Rule-based parser extracts product, prices, discounts, barcode, SKU, color, and promo symbols.
9. Worker posts rows back to Render.
10. Render creates CSV/XLSX and frontend downloads them.

If OCR is disabled or unavailable, the backend does not crash. It still returns bbox/crop metadata and falls back to sample/mock output when needed.

## Local Run

Backend:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Worker:

```bash
pip install -r worker/requirements.txt
set BACKEND_URL=https://kamarello-backend.onrender.com
set WORKER_TOKEN=your-token
set LENTA_DETECTOR_MODEL_PATH=C:\path\to\best.pt
python worker/worker.py
```

Frontend:

```bash
cd frontend
npm install
VITE_API_URL=http://localhost:8000 npm run dev
```

## Deployment

### Frontend: Vercel

Project URL: https://kamarello-hack.vercel.app

Set this environment variable in Vercel:

```text
VITE_API_URL=https://kamarello-backend.onrender.com
```

Vercel path:

`Project Settings -> Environment Variables -> add VITE_API_URL -> Redeploy`

Vite embeds `VITE_API_URL` during build, so redeploy is required after changing it.

### Backend: Render

Backend public URL: https://kamarello-backend.onrender.com

Use the backend Docker service. Recommended Render environment:

```text
LENTA_USE_CV_DETECTOR=1
LENTA_DETECTOR_CPU=1
LENTA_USE_OCR=1
LENTA_USE_LLM_REFINER=0
LENTA_LLM_MODEL_PATH=
LENTA_OCR_LANG=ru
LENTA_MAX_CROPS_PER_VIDEO=300
```

Docker build args for optional heavy dependencies:

```text
INSTALL_OCR=1
INSTALL_LLM=1
DETECTOR_MODEL_URL=https://direct-link-to-trained-detector.pt
LLM_MODEL_URL=https://direct-link-to-model.gguf
```

Use `DETECTOR_MODEL_URL` to bake a trained price-tag model into `/app/models/detector.pt`. Then set `LENTA_DETECTOR_MODEL_PATH=/app/models/detector.pt`.

Use `INSTALL_LLM=1` and `LLM_MODEL_URL` only if you also provide a real `.gguf` model. The Dockerfile saves it as `/app/models/llm.gguf`, so set `LENTA_LLM_MODEL_PATH=/app/models/llm.gguf`.

If PaddleOCR does not fit into the free Render instance or crashes because of memory, set:

```text
LENTA_USE_OCR=0
```

The backend will keep running and will return detector metadata plus fallback fields.

Optional LLM mode:

```text
LENTA_USE_LLM_REFINER=1
LENTA_LLM_MODEL_PATH=/app/models/llm.gguf
```

Install optional LLM dependency in the backend image or shell:

```bash
pip install -r requirements-llm.txt
```

Use a small quantized text model such as Qwen2.5-3B-Instruct Q4_K_M. Do not use 7B on free Render. The CSV `additional_info` field includes runtime markers such as `pipeline=yolo_ocr_rules`, `ocr_lines=...`, and `llm=used/no_change_or_failed/disabled`.

## Frontend API URL

Frontend uses one API helper:

```ts
const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";
```

All requests go through it:

- `POST ${API_BASE_URL}/api/jobs`
- `GET ${API_BASE_URL}/api/jobs/${jobId}`
- `GET ${API_BASE_URL}/api/jobs/${jobId}/download.csv`
- `GET ${API_BASE_URL}/api/jobs/${jobId}/download.xlsx`

## Verification

After deployment check:

1. https://kamarello-backend.onrender.com/api/health opens.
2. https://kamarello-backend.onrender.com/docs opens.
3. Frontend posts videos to `https://kamarello-backend.onrender.com/api/jobs`, not localhost.
4. Browser console has no CORS errors.
5. CSV/XLSX downloads from the Render backend.
6. A sleeping free Render instance may need 50+ seconds for the first request.
