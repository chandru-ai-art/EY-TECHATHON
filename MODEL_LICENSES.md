# Model, Software & Dataset License Ledger

This project enforces strict open-source, self-hosted, local-only AI inference:
- No paid APIs
- No proprietary AI service dependencies
- No mandatory external AI providers
- Software preferred under MIT, Apache 2.0, BSD, PostgreSQL, or GPL licenses
- **Code**, **model weights**, and **training datasets** are audited separately below

---

## 1. Active Local Stack

| Component | Role | Software / Code License | Model-Weight License | Training Dataset Provenance / License | Redistribution / Commercial Notes |
|---|---|---|---|---|---|
| **faster-whisper** + **CTranslate2** | Local Speech-to-Text (default) | MIT (`faster-whisper`), MIT (`ctranslate2`) | **MIT** (OpenAI Whisper weights) | **Closed / not publicly released** (~680k–1M hrs web-scraped audio; OpenAI did not release the training corpus) | Code & weights are permissive MIT. Note closed dataset provenance. |
| **AI4Bharat IndicConformer** *(optional pluggable)* | Indic Speech-to-Text | MIT | **MIT** (gated HF repo for some NeMo checkpoints) | **CC BY 4.0** (IndicVoices, KathBath, Shrutilipi; verify MUCS/Vistaar subsets per specific checkpoint card) | Requires accepting HF terms for gated repos; ~600M params (recommended for ≥8–16 GB RAM hosts). |
| **Silero VAD** (`silero_vad.onnx`) | Local Voice Activity Detection | MIT | **MIT** | Mixed multi-domain corpora (validation includes LibriSpeech, VoxConverse, AISHELL-4, etc.; full training set not released) | ~2 MB ONNX model running locally via `onnxruntime`. Zero telemetry. |
| **Piper TTS** (`OHF-Voice/piper1-gpl`) | Local Neural Text-to-Speech | **GPL-3.0-or-later** (bundles `espeak-ng`, GPL-3.0) | **Per-voice — NOT covered by engine license!** | **MUST verify per voice `MODEL_CARD` AND base-model fine-tuning lineage.** See Section 2 below. | Engine is GPL-3.0 compliant. Never bundle `-NC` voices in commercial distributions. |
| **Qwen3** via **Ollama** (`qwen3:0.6b`, `qwen3:1.7b`, `qwen3:4b`) | Local Grounded LLM | MIT (`ollama`) | **Apache 2.0** (Qwen3 weights) | **Closed / not publicly released** (Alibaba pre-training corpus) | Fully permissive code & weights. Replaces `llama3.2:1b` (*Meta Llama 3.2 Community License*, non-OSI). |
| **`intfloat/multilingual-e5-small`** | Local Multilingual Embeddings (384-dim, 100+ languages) | Apache 2.0 (`sentence-transformers`), MIT (`onnxruntime` / `tokenizers`) | **MIT** | Weakly-supervised multilingual contrastive web pairs + public retrieval datasets (see HF model card) | ~118M params; INT8 ONNX ~120 MB on disk. |
| **PostgreSQL 18 + pgvector** | Hybrid Vector (HNSW) + FTS/BM25 Storage | **PostgreSQL License** (permissive, BSD/MIT-like) | N/A | N/A | Self-hosted locally or via Docker `pgvector/pgvector:pg18`. |
| **FAISS CPU** *(optional fallback)* | Local In-Memory Vector Index | MIT | N/A | N/A | Used only when `VECTOR_STORE_BACKEND=numpy` fallback is active. |
| **Tesseract OCR** + `tessdata_fast` / `tessdata_best` | Local Multilingual OCR (9 Indic langs + EN) | **Apache 2.0** (`tesseract`, `pytesseract`) | **Apache 2.0** (`.traineddata` models) | Mixed public/synthetic/Google corpora (raw training images not all published) | All 9 Indic language packs installable via Ubuntu `apt`. |
| **FFmpeg** / **Poppler (`pdftoppm`)** | Audio normalization / PDF page rendering | LGPL 2.1+ / GPL 2+ (build-dependent) | N/A | N/A | Executed locally as CLI subprocesses. |
| **Noto Sans Indic Fonts** | Self-hosted multilingual UI typography | N/A | **SIL OFL 1.1** | N/A | Replaces Google Fonts CDN so frontend has zero external network requests. |

---

## 2. Piper TTS Voice-by-Voice License Status (Indic + English)

> **Important:** The Piper engine license does **not** grant rights to voice weights. Always inspect the individual `MODEL_CARD` and trace the base checkpoint it was fine-tuned from before shipping in production.

| Language | Code | Recommended Auditable Voice | Upstream Dataset / Lineage Note | Status |
|---|---|---|---|---|
| English (US) | `en` | `en_US-lessac-medium` | Blizzard 2013 Lessac license (trained from scratch; review commercial terms before redistribution) | **Allowlisted (review card)** |
| Hindi | `hi` | **`hi_IN-rasa_female-medium`** *(alt: `hi_IN-rohan-medium`)* | **CC BY 4.0** (`ai4bharat/Rasa`, 10-hr neutral subset) via `hifi_tts_92` base. `pratham`/`priyamvada` excluded (CC BY-NC-SA 4.0). | **Approved (CC BY 4.0)** |
| Tamil | `ta` | **`ta_IN-google-medium`** | **CC BY-SA 4.0** (`openslr.org/65/`, 40 speakers, 22,050 Hz) via `hifi_tts_92` base | **Approved (CC BY-SA 4.0)** |
| Telugu | `te` | `te_IN-padmavathi-medium` / `te_IN-venkatesh-medium` *(audit)* | `te_IN-maya-medium` cites IIT Madras IndicTTS license; verify commercial terms before bundling | **Conditional — verify card on download** |
| Kannada | `kn` | `kn_IN-google-medium` *(audit card)* | Google/OpenSLR Indic speech corpus — verify exact `MODEL_CARD` | **Conditional — verify card on download** |
| Malayalam | `ml` | **`ml_IN-google-medium`** | **CC BY-SA 4.0** (`openslr.org/63/`, 38 speakers, 22,050 Hz) via `hifi_tts_92` base (preferred over `arjun`/`meera` "See URL") | **Approved (CC BY-SA 4.0)** |
| Bengali | `bn` | `bn_BD-google-medium` *(audit card)* | Google/OpenSLR Bengali corpus (`bn_BD` locale) — verify exact `MODEL_CARD` | **Conditional — verify card on download** |
| Marathi | `mr` | `mr_IN-google-medium` *(audit card)* | Google/OpenSLR Marathi corpus (`hifi_tts_92` base) — verify exact `MODEL_CARD` | **Conditional — verify card on download** |
| Gujarati | `gu` | `gu_IN-google-medium` *(audit card)* | Google/OpenSLR Gujarati corpus — verify exact `MODEL_CARD` | **Conditional — verify card on download** |
| Punjabi | `pa` | *None in official `rhasspy/piper-voices`* | No standalone official `pa_IN` Piper voice yet. Optional future hook: **Indic-Parler-TTS** (Apache 2.0, Punjabi unofficial) or local `espeak-ng` fallback. | **Explicitly disclosed fallback** |

`backend/app/speech/tts.py` records each voice's license tag and **refuses `-NC` voices by default** unless `PIPER_ALLOW_NONCOMMERCIAL=true` is explicitly enabled for non-commercial local testing.

---

## 3. Removed Proprietary / External Dependencies

The following were removed from the default application architecture:
- Google Gemini API (`google-genai`, `generativelanguage.googleapis.com` LLM, embeddings, Vision OCR)
- OpenAI API (`openai`, `api.openai.com` Chat & Whisper API)
- Anthropic Claude API (`anthropic`, `api.anthropic.com`)
- `edge-tts` (Microsoft proprietary online Edge TTS endpoint)
- Bodhan AI external TTS webhook
- Browser Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`) as primary STT (streams audio to browser vendor cloud)
- Google Fonts CDN (`fonts.googleapis.com` / `fonts.gstatic.com`)
- `llama3.2:1b` (*Meta Llama 3.2 Community License* — not OSI-approved)
