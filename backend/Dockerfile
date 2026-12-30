FROM python:3.12-slim

WORKDIR /app

# Install system dependencies for audio/PDF support
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-noto-core \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY backend /app/backend
COPY knowledge_base /app/knowledge_base

RUN mkdir -p /app/data/vector_store /app/data/uploads /app/data/tts_cache

WORKDIR /app/backend
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
