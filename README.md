# NAMI – Free, Open-Source, Self-Hosted, Multilingual AI Assistant

NAMI is a **100% local, voice-first, multilingual, strictly grounded** AI assistant and citizen service navigator.

- **Zero paid APIs**
- **Zero proprietary AI service dependencies**
- **Zero external cloud speech, embedding, OCR, or LLM calls**
- **Separate code, model-weight, and dataset license audit:** see [MODEL_LICENSES.md](MODEL_LICENSES.md)

---

## Local Open-Source Stack

| Layer | Technology | License |
|---|---|---|
| **LLM** | **Qwen3** (`qwen3:1.7b` / `qwen3:0.6b`) via **Ollama** (`think: false`, `num_ctx: 2048`) | Apache 2.0 (weights) / MIT (Ollama) |
| **STT** | **faster-whisper** (INT8 CPU) + optional **AI4Bharat IndicConformer** | MIT |
| **VAD** | **Silero VAD** (`silero_vad.onnx` via `onnxruntime`) | MIT |
| **TTS** | **Piper TTS** (local ONNX, `-NC` voices excluded by default) + `espeak-ng` fallback | GPL-3.0 (engine); per-voice card audit |
| **Embeddings** | **`intfloat/multilingual-e5-small`** (ONNX INT8 CPU, 384-dim) + local hash fallback | MIT |
| **Vector Store** | **PostgreSQL 18 + pgvector** (HNSW + FTS/BM25 RRF) + NumPy/FAISS fallback | PostgreSQL License / MIT |
| **OCR** | **Tesseract OCR** (9 Indic language packs + English, `tessdata_fast`) | Apache 2.0 |
| **Backend / UI** | **FastAPI** + **React 18 / Vite 6 / Tailwind v4** (zero CDN requests) | MIT |

---

## Quick Start (Local)

### 1. System Packages (Ubuntu / Debian)
```bash
sudo apt install -y ffmpeg poppler-utils espeak-ng postgresql-18-pgvector \
  tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin tesseract-ocr-tam \
  tesseract-ocr-tel tesseract-ocr-kan tesseract-ocr-ben tesseract-ocr-mar \
  tesseract-ocr-guj tesseract-ocr-pan
```

### 2. Local LLM (Ollama + Qwen3)
```bash
ollama pull qwen3:1.7b   # Default (~1.4 GB)
ollama pull qwen3:0.6b   # Ultra-low-RAM option (~523 MB)
```

### 3. Python Dependencies & Launch
```bash
cp .env.example .env
backend/.venv/bin/pip install -r backend/requirements.txt -r backend/requirements-ml.txt
./run.sh
```

Open:
- Assistant: `http://localhost:8000`
- Admin Portal: `http://localhost:8000/admin`
- Health / Local Stack Status: `http://localhost:8000/api/health`

### 4. Docker Compose (Includes PostgreSQL+pgvector + Ollama)
```bash
cp .env.example .env
docker compose up --build
```

---

## Tests & Evaluation

```bash
# 38 regression tests (dual-layer grounding, journey engine, security, doc intelligence)
EMBEDDING_PROVIDER=local LLM_PROVIDER=local_extractive backend/.venv/bin/python -m unittest discover -s backend/tests -v

# Comprehensive local evaluation suite (language/code-mix, retrieval, refusal, VAD, TTS licenses, LLM grounding)
backend/.venv/bin/python backend/tests/eval_suite.py

# Frontend type-check & production build
cd frontend && npx tsc --noEmit && npm run build
```

---

## Optional Local Model Assets

Use the license-checked provisioning helper (refuses `-NC` Piper voices by default):

```bash
# Quantized intfloat/multilingual-e5-small ONNX (MIT, 384-dim)
backend/.venv/bin/python scripts/download_models.py --embeddings

# Audited Piper TTS voices (en, ta, hi, ml, etc.)
backend/.venv/bin/python scripts/download_models.py --piper-lang en ta hi ml
```

- **Embeddings (`intfloat/multilingual-e5-small` ONNX):** stored in `data/models/embeddings/intfloat__multilingual-e5-small/`.
- **Piper TTS Voices:** stored in `data/models/piper/`. See [MODEL_LICENSES.md](MODEL_LICENSES.md) for per-voice license notes and the Punjabi (`pa`) status.
- **Silero VAD:** automatically reuses `faster-whisper`'s bundled `silero_vad_v6.onnx`, or place `silero_vad.onnx` in `data/models/silero/`.
- **Audio Normalization:** uses CLI `ffmpeg` when installed, or automatically falls back to in-process **PyAV (`av`)**.
- **Genuine-Audio ASR Eval:** `backend/.venv/bin/python backend/tests/eval_asr.py --manifest <path.jsonl>` (reports `PENDING_REAL_AUDIO` when real reference clips are absent).
- **Docker Profiles:** default `docker compose up --build` runs lightweight SQLite + FAISS/NumPy; enable optional PostgreSQL+pgvector or Ollama containers with `--profile pgvector --profile ollama`.
