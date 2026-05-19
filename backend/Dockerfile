FROM python:3.11-slim
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
ARG INSTALL_OCR=0
ARG INSTALL_LLM=0
ARG DETECTOR_MODEL_URL=
ARG LLM_MODEL_URL=
COPY requirements.txt requirements-ocr.txt requirements-llm.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN if [ "$INSTALL_OCR" = "1" ]; then pip install --no-cache-dir -r requirements-ocr.txt; fi
RUN if [ "$INSTALL_LLM" = "1" ]; then pip install --no-cache-dir -r requirements-llm.txt; fi
COPY app ./app
COPY sample_data ./sample_data
RUN mkdir -p storage/uploads storage/reports models
RUN if [ -n "$DETECTOR_MODEL_URL" ]; then curl -L "$DETECTOR_MODEL_URL" -o /app/models/detector.pt; fi
RUN if [ -n "$LLM_MODEL_URL" ]; then curl -L "$LLM_MODEL_URL" -o /app/models/llm.gguf; fi
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
