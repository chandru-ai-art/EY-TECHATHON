"""Application configuration loaded from environment variables and .env file."""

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


@dataclass
class Settings:
    """Typed configuration for NAMI backend services."""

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

    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").lower()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "auto").lower()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")
    gemini_embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

    rag_top_k: int = int(os.getenv("RAG_TOP_K", "5"))
    rag_chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "750"))
    rag_chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))
    rag_min_score: float = float(os.getenv("RAG_MIN_SCORE", "0.18"))

    stt_provider: str = os.getenv("STT_PROVIDER", "auto").lower()
    whisper_model: str = os.getenv("WHISPER_MODEL", "small")

    tts_provider: str = os.getenv("TTS_PROVIDER", "auto").lower()
    bodhan_tts_url: str = os.getenv("BODHAN_TTS_URL", "")
    bodhan_api_key: str = os.getenv("BODHAN_API_KEY", "")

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


settings = Settings()
settings.ensure_directories()
