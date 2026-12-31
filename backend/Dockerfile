FROM python:3.12-slim

WORKDIR /app

# Install 100% open-source local dependencies for audio, PDF rendering, OCR (9 Indic langs), and offline TTS
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-noto-core \
    ffmpeg \
    poppler-utils \
    espeak-ng \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-hin \
    tesseract-ocr-tam \
    tesseract-ocr-tel \
    tesseract-ocr-kan \
    tesseract-ocr-ben \
    tesseract-ocr-mar \
    tesseract-ocr-guj \
    tesseract-ocr-pan \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt backend/requirements-ml.txt /app/backend/
RUN pip install --no-cache-dir -r /app/backend/requirements.txt \
    && pip install --no-cache-dir -r /app/backend/requirements-ml.txt

COPY backend /app/backend
COPY knowledge_base /app/knowledge_base

RUN mkdir -p /app/data/vector_store /app/data/uploads /app/data/tts_cache /app/data/models/piper /app/data/models/whisper /app/data/models/embeddings

WORKDIR /app/backend
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
