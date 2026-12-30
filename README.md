# NAMI – AI-Powered Citizen Service Navigator

NAMI is a **voice-first, multilingual, strictly grounded** AI citizen service navigator built for ordinary Indian citizens — including elderly users, first-time smartphone users, and citizens who prefer speaking in regional Indian languages or Hinglish (code-mixing).

> **Core Principle**: Every answer is strictly grounded in your approved official knowledge base (`knowledge_base/` and admin uploads). NAMI never searches the open internet or invents facts. When information is missing, it clearly replies that the information is not present in the official documents.

---

## Features

- **Voice-First Citizen Interface**
  - One large centered microphone button with clear state animations (*Idle → Listening → Thinking → Speaking*)
  - Real-time Speech-to-Text (`Web Speech API` + backend `faster-whisper` / `openai-whisper` / OpenAI Whisper API `/api/stt`)
  - Natural Indian Text-to-Speech (`edge-tts` Indian neural voices + optional Bodhan AI webhook + browser fallback)
  - Smooth toggle between **Voice mode (बोलें)** and **Text mode (लिखें)**
- **9 Indian Languages + Code-Mixing (Hinglish)**
  - Hindi (`हिंदी`), English, Tamil (`தமிழ்`), Telugu (`తెలుగు`), Kannada (`ಕನ್ನಡ`), Bengali (`বাংলা`), Marathi (`मराठी`), Gujarati (`ગુજરાતી`), Punjabi (`ਪੰਜਾਬੀ`)
  - Handles code-mixed queries such as *"Mujhe ration card kaise banwana hai?"*
  - Entire UI switches cleanly into the selected language
- **Strictly Grounded RAG Pipeline**
  - Document ingestion for **PDF, DOCX, TXT, Markdown** with page/section tracking
  - Hybrid retrieval: **FAISS** (when `faiss-cpu` is installed) or **NumPy Cosine** + **BM25** lexical reranking
  - Pluggable embeddings: `intfloat/multilingual-e5-large` / `BAAI/bge-m3` → Gemini `text-embedding-004` → fast local multilingual hashed n-gram fallback
  - Pluggable LLMs: **Google Gemini** (`gemini-2.5-flash`) → **OpenAI** (`gpt-4o-mini`) → **Anthropic Claude** → strict zero-hallucination local extractive fallback
  - Grounding gate refuses out-of-scope questions cleanly
- **Accessible Citizen Features**
  - Large high-contrast text & buttons
  - Automatic read-aloud answers
  - Three prominent action buttons below every answer: **फिर से सुनें (Speak again)** | **सरल भाषा में बताओ (Explain simpler)** | **नई बातचीत (New conversation)**
  - Expandable **Official Source** citations with exact document/section/page & excerpt
  - Copy answer, thumbs up/down feedback, session history drawer, and **PDF / TXT export**
- **Admin Knowledge Base Portal (`/admin`)**
  - Upload new official PDF/DOCX/TXT/MD documents with automatic chunking & re-indexing
  - Inspect, delete, and re-index documents
  - Live grounding retrieval tester (shows exact hybrid vector + BM25 scores)

---

## Architecture

```text
Frontend (React + Vite + Tailwind)
        │  REST API (/api/*)
        ▼
Backend (FastAPI)
  ├── Speech Layer   (/api/stt Whisper, /api/tts edge-tts / Bodhan AI)
  ├── Session Store  (SQLite conversational memory & feedback)
  └── RAG Pipeline
        ├── Document Loader (PDF, DOCX, TXT, MD + page/section metadata)
        ├── Query Expansion (Indic & Hinglish civic term mapping)
        ├── Vector Store    (FAISS / NumPy Cosine + BM25 hybrid search)
        └── Grounded LLM    (Gemini / OpenAI / Anthropic / strict extractive)
```

---

## Folder Structure

```text
ey-project/
├── knowledge_base/              # Official approved documents (auto-indexed on startup)
│   ├── ration_card_guide_hi_en.md
│   ├── pm_kisan_scheme_guide.md
│   ├── ayushman_bharat_health_card.md
│   └── senior_citizen_pension_guide.txt
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI endpoints & SPA static serving
│   │   ├── config.py            # Environment settings
│   │   ├── languages.py         # 9-language registry, voices & refusal strings
│   │   ├── db.py                # SQLite session history & feedback
│   │   ├── export_pdf.py        # PDF / TXT conversation export
│   │   ├── rag/                 # loader, embeddings, vector_store, llm, pipeline
│   │   └── speech/              # stt.py (Whisper) & tts.py (Bodhan / edge-tts)
│   ├── requirements.txt         # Core lightweight deps (Python 3.10–3.14)
│   └── requirements-ml.txt      # Optional dense ML deps (FAISS, E5, faster-whisper)
├── frontend/
│   └── src/
│       ├── App.tsx              # Citizen voice-first UI & routing
│       ├── i18n.ts              # Localized UI copy for all 9 languages
│       ├── hooks/               # useVoiceRecorder & useAudioPlayer
│       └── components/          # MicButton, LanguagePicker, AnswerCard, HistoryDrawer, AdminPortal
├── .env.example
├── docker-compose.yml
└── run.sh                       # One-click local launcher
```

---

## Quick Start (One-Click Script)

```bash
chmod +x run.sh
./run.sh
```

Open:
- Citizen App: `http://localhost:8000`
- Admin Portal: `http://localhost:8000/admin`

> **Works out of the box without API keys!** When no LLM key is set, NAMI uses strict grounded extractive retrieval over the official documents. Add `GEMINI_API_KEY` in `.env` for full natural multilingual generation across all 9 languages and Hinglish.

---

## Configuration (`.env`)

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Key variables:
- `GEMINI_API_KEY` — Recommended LLM & multilingual embeddings (`gemini-2.5-flash` / `text-embedding-004`)
- `OPENAI_API_KEY` — Optional GPT fallback & Whisper API STT
- `ANTHROPIC_API_KEY` — Optional Claude fallback
- `BODHAN_TTS_URL` / `BODHAN_API_KEY` — Optional Bodhan AI TTS endpoint (otherwise uses `edge-tts` Indian neural voices)
- `ADMIN_TOKEN` — Optional token to protect `/api/admin/*` endpoints in production

---

## Optional Dense ML Stack (FAISS + Multilingual E5 + Local Whisper)

On Python 3.10–3.12 (with GPU or >=4 GB free RAM), install the full local neural stack:

```bash
backend/.venv/bin/pip install -r backend/requirements-ml.txt
```

NAMI automatically detects and switches to **FAISS + `intfloat/multilingual-e5-large` + `faster-whisper`**.

---

## Docker Deployment

```bash
cp .env.example .env
# (optional) add GEMINI_API_KEY to .env
docker compose up --build
```

- Frontend: `http://localhost:3000`
- Backend API: `http://localhost:8000/api/health`
- Admin Portal: `http://localhost:3000/admin`

---

## Adding Official Documents

1. **Via Admin UI**: Open `/admin` → click **Choose file to upload** (PDF, DOCX, TXT, or MD). It is automatically chunked, embedded, and indexed.
2. **Via Folder**: Drop files directly into `knowledge_base/` and click **Re-index all** in `/admin` (or restart the server).

*Note: The four sample documents in `knowledge_base/` are demonstration reference guides. Replace or supplement them with your officially approved government PDFs/DOCX before production rollout.*
# EY-TECHATHON
