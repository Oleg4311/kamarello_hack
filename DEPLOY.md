# Deploy: Render Backend + Vercel Frontend

## Backend on Render

Create a Render Docker service from GitHub:

- Root Directory: `backend`
- Builder: Dockerfile
- Healthcheck Path: `/api/health`
- Public URL: `https://kamarello-backend.onrender.com`

Environment variables:

```env
LENTA_USE_CV_DETECTOR=1
LENTA_DETECTOR_CPU=1
LENTA_DETECTOR_CONF=0.35
LENTA_DETECTOR_IOU=0.45
LENTA_USE_OCR=1
LENTA_USE_LLM_REFINER=0
LENTA_LLM_MODEL_PATH=
LENTA_OCR_LANG=ru
LENTA_MAX_CROPS_PER_VIDEO=300
MAX_UPLOAD_MB=250
```

Optional Docker build args:

```env
INSTALL_OCR=1
INSTALL_LLM=1
DETECTOR_MODEL_URL=https://direct-link-to-trained-detector.pt
LLM_MODEL_URL=https://direct-link-to-model.gguf
```

Set `LENTA_DETECTOR_MODEL_PATH=/app/models/detector.pt` when `DETECTOR_MODEL_URL` is used. Leave `INSTALL_LLM=0` until a `.gguf` model is mounted or baked into the image.

If the free instance cannot handle PaddleOCR memory usage:

```env
LENTA_USE_OCR=0
```

For local GGUF LLM refinement, install `backend/requirements-llm.txt`, mount or bake a small `.gguf` model into the backend image, then set:

```env
LENTA_USE_LLM_REFINER=1
LENTA_LLM_MODEL_PATH=/app/models/llm.gguf
```

Keep `LENTA_USE_LLM_REFINER=0` until the model file is really present. Otherwise the backend will safely skip LLM refinement.

## Frontend on Vercel

Vercel project:

- Root Directory: `frontend`
- Build Command: `npm run build`
- Output Directory: `dist`
- Public URL: `https://kamarello-hack.vercel.app`

Environment variable:

```env
VITE_API_URL=https://kamarello-backend.onrender.com
```

Redeploy frontend after changing `VITE_API_URL`, because Vite embeds this variable during build.
