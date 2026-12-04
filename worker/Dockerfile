# Worker с настоящим распознаванием (CPU). Сборка из корня репозитория:
#   docker build -f worker/Dockerfile -t shelfvision-worker .
# Веса детектора в образ не входят: подключите их томом и задайте LENTA_DETECTOR_MODEL_PATH.
# Модели OCR скачиваются при сборке (с повторами при обрывах сети), поэтому при запуске интернет для них не нужен.
FROM python:3.10-slim
ENV PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 PADDLE_PDX_CACHE_HOME=/models
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip ok=0; for i in 1 2 3 4 5; do \
      pip install torch==2.14.1+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple && ok=1 && break; sleep 20; \
    done; [ "$ok" = 1 ]
WORKDIR /app
COPY worker/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip ok=0; for i in 1 2 3 4 5; do pip install -r /tmp/requirements.txt && ok=1 && break; sleep 20; done; [ "$ok" = 1 ]
# paddlex требует контрибную сборку OpenCV, а разные пакеты OpenCV делят один каталог cv2: оставляем только её
RUN --mount=type=cache,target=/root/.cache/pip pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python-headless; \
    ok=0; for i in 1 2 3 4 5; do pip install --force-reinstall --no-deps opencv-contrib-python==4.10.0.84 && ok=1 && break; sleep 20; done; [ "$ok" = 1 ]
COPY backend ./backend
COPY worker/worker.py ./worker/worker.py
RUN ok=0; for i in 1 2 3 4 5 6; do \
      python -c "import sys; sys.path.insert(0, '/app/backend'); from app.services.ocr_service import _create_paddle_engine; sys.exit(0 if _create_paddle_engine() else 1)" && ok=1 && break; sleep 30; \
    done; [ "$ok" = 1 ]
CMD ["python", "worker/worker.py"]
