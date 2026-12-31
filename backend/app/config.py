"""Application configuration for 100% local, open-source NAMI backend services."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Locate project root (ey-project/) regardless of current working directory
BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR / "backend" / ".env")


def _resolve_path(value: str | None, default: Path) -> Path:
    if not value:
        return default
    p = Path(value)
    if not p.is_absolute():
        p = (BASE_DIR / p).resolve()
    return p


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    """Typed local-only configuration for NAMI backend services."""

    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    environment: str = os.getenv("ENVIRONMENT", os.getenv("APP_ENV", "development")).strip().lower()
    cors_origins: list[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
            ).split(",")
            if o.strip()
        ]
    )

    knowledge_base_dir: Path = field(
        default_factory=lambda: _resolve_path(
            os.getenv("KNOWLEDGE_BASE_DIR"), BASE_DIR / "knowledge_base"
        )
    )
    data_dir: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("DATA_DIR"), BASE_DIR / "data")
    )
    models_dir: Path = field(
        default_factory=lambda: _resolve_path(
            os.getenv("MODELS_DIR"), BASE_DIR / "data" / "models"
        )
    )

    # --- LLM Routing (Gemini, OpenRouter, Groq, FreeLLMAPI, local Ollama) ---
    # 'auto' tries Gemini -> OpenRouter -> Groq -> FreeLLMAPI -> local Ollama -> extractive fallback
    # 'gemini' | 'openrouter' | 'groq' | 'freellmapi' | 'ollama' select a specific provider
    # 'local_extractive' skips LLM inference entirely (zero RAM overhead)
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").lower()
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
    ollama_fallback_model: str = os.getenv("OLLAMA_FALLBACK_MODEL", "qwen3:0.6b")
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
    ollama_num_predict: int = int(os.getenv("OLLAMA_NUM_PREDICT", "320"))
    ollama_keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "60s")
    ollama_timeout_s: float = float(os.getenv("OLLAMA_TIMEOUT_S", "90"))
    ollama_think: bool = _env_bool("OLLAMA_THINK", False)

    # --- Optional Cloud LLM: Google Gemini API (REST via httpx) ---
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    gemini_base_url: str = os.getenv(
        "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
    ).rstrip("/")
    gemini_timeout_s: float = float(os.getenv("GEMINI_TIMEOUT_S", "45"))
    gemini_max_tokens: int = int(os.getenv("GEMINI_MAX_TOKENS", "1024"))

    # --- Optional Cloud LLM: OpenRouter API (OpenAI-compatible REST via httpx) ---
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "").strip()
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "openrouter/auto").strip()
    openrouter_base_url: str = os.getenv(
        "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
    ).rstrip("/")
    openrouter_timeout_s: float = float(os.getenv("OPENROUTER_TIMEOUT_S", "45"))
    openrouter_max_tokens: int = int(os.getenv("OPENROUTER_MAX_TOKENS", "1024"))
    openrouter_site_url: str = os.getenv("OPENROUTER_SITE_URL", "").strip()
    openrouter_app_name: str = os.getenv("OPENROUTER_APP_NAME", "NAMI Assistant").strip()

    # --- Optional Cloud LLM: Groq API (OpenAI-compatible REST via httpx) ---
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    groq_base_url: str = os.getenv(
        "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
    ).rstrip("/")
    groq_timeout_s: float = float(os.getenv("GROQ_TIMEOUT_S", "45"))
    groq_max_tokens: int = int(os.getenv("GROQ_MAX_TOKENS", "1024"))

    # --- Optional Local Gateway: FreeLLMAPI (OpenAI-compatible REST via httpx) ---
    freellmapi_api_key: str = os.getenv("FREELLMAPI_API_KEY", "").strip()
    freellmapi_model: str = os.getenv("FREELLMAPI_MODEL", "auto").strip()
    freellmapi_base_url: str = os.getenv(
        "FREELLMAPI_BASE_URL", "http://localhost:3001/v1"
    ).rstrip("/")
    freellmapi_timeout_s: float = float(os.getenv("FREELLMAPI_TIMEOUT_S", "60"))
    freellmapi_max_tokens: int = int(os.getenv("FREELLMAPI_MAX_TOKENS", "1024"))

    # --- Local Embeddings ---
    # 'auto' tries ONNX multilingual-e5-small -> sentence-transformers -> local hashed n-gram
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "auto").lower()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    embedding_onnx_quantized: bool = _env_bool("EMBEDDING_ONNX_QUANTIZED", True)
    embedding_offline_only: bool = _env_bool("EMBEDDING_OFFLINE_ONLY", False)

    # --- Vector Store (auto | pgvector | numpy) ---
    vector_store_backend: str = os.getenv("VECTOR_STORE_BACKEND", "auto").lower()
    pg_dsn: str = os.getenv("PG_DSN", os.getenv("DATABASE_URL", ""))
    pg_schema: str = os.getenv("PG_SCHEMA", "nami_rag")

    rag_top_k: int = int(os.getenv("RAG_TOP_K", "5"))
    rag_chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "750"))
    rag_chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))
    rag_min_score: float = float(os.getenv("RAG_MIN_SCORE", "0.18"))
    rag_rrf_k: int = int(os.getenv("RAG_RRF_K", "60"))

    # --- Local Speech-to-Text (STT) & Silero VAD ---
    # 'auto' tries indic-conformer (if explicitly enabled) -> faster-whisper -> disabled
    stt_provider: str = os.getenv("STT_PROVIDER", "auto").lower()
    whisper_model: str = os.getenv("WHISPER_MODEL", "base")
    whisper_compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    whisper_beam_size: int = max(1, int(os.getenv("WHISPER_BEAM_SIZE", "1")))
    whisper_cpu_threads: int = max(1, int(os.getenv("WHISPER_CPU_THREADS", "4")))
    indic_conformer_model: str = os.getenv("INDIC_CONFORMER_MODEL", "")
    vad_enabled: bool = _env_bool("VAD_ENABLED", True)
    vad_threshold: float = float(os.getenv("VAD_THRESHOLD", "0.45"))
    vad_min_speech_ms: int = int(os.getenv("VAD_MIN_SPEECH_MS", "250"))
    vad_model_path: str = os.getenv("VAD_MODEL_PATH", "")

    # --- Local Text-to-Speech (TTS) via Piper ONNX ---
    # 'auto' tries local Piper TTS -> local espeak-ng -> client local fallback
    tts_provider: str = os.getenv("TTS_PROVIDER", "auto").lower()
    piper_voices_dir: Path = field(
        default_factory=lambda: _resolve_path(
            os.getenv("PIPER_VOICES_DIR"), BASE_DIR / "data" / "models" / "piper"
        )
    )
    piper_allow_noncommercial: bool = _env_bool("PIPER_ALLOW_NONCOMMERCIAL", False)
    piper_max_cached_voices: int = max(1, int(os.getenv("PIPER_MAX_CACHED_VOICES", "1")))

    # --- Local OCR via Tesseract ---
    ocr_langs: str = os.getenv("OCR_LANGS", "eng+hin+tam+tel+kan+mal+ben+mar+guj+pan")
    ocr_min_confidence: float = float(os.getenv("OCR_MIN_CONFIDENCE", "0.35"))

    # --- Memory & Lifecycle Management ---
    model_idle_ttl_s: int = int(os.getenv("MODEL_IDLE_TTL_S", "120"))
    low_memory_mb_threshold: int = int(os.getenv("LOW_MEMORY_MB_THRESHOLD", "1800"))
    sequential_heavy_models: bool = _env_bool("SEQUENTIAL_HEAVY_MODELS", True)

    # --- Security & Operational Controls ---
    admin_token: str = os.getenv("ADMIN_TOKEN", "")
    max_upload_mb: int = max(1, int(os.getenv("MAX_UPLOAD_MB", "25")))
    max_stt_mb: int = max(1, int(os.getenv("MAX_STT_MB", "10")))
    rate_limit_rpm: int = max(0, int(os.getenv("RATE_LIMIT_RPM", "120")))
    session_cookie_name: str = os.getenv("SESSION_COOKIE_NAME", "nami_owner")
    session_cookie_secure_override: str = os.getenv("SESSION_COOKIE_SECURE", "").strip().lower()

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_stt_bytes(self) -> int:
        return self.max_stt_mb * 1024 * 1024

    @property
    def is_production(self) -> bool:
        return self.environment in ("production", "prod")

    @property
    def session_cookie_secure(self) -> bool:
        if self.session_cookie_secure_override in ("1", "true", "yes"):
            return True
        if self.session_cookie_secure_override in ("0", "false", "no"):
            return False
        return self.is_production

    @property
    def vector_store_dir(self) -> Path:
        return self.data_dir / "vector_store"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def tts_cache_dir(self) -> Path:
        return self.data_dir / "tts_cache"

    @property
    def sessions_db_path(self) -> Path:
        return self.data_dir / "sessions.db"

    def ensure_directories(self) -> None:
        self.knowledge_base_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.tts_cache_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.piper_voices_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
