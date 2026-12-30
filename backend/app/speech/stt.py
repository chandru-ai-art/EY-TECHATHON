"""Speech-to-Text (STT) service supporting faster-whisper, openai-whisper, and OpenAI Whisper API.

If no backend Whisper engine is installed/configured, the API returns a clean signal so
the frontend seamlessly falls back to browser Web Speech API real-time transcription.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import httpx

from ..config import settings

logger = logging.getLogger(__name__)

_LOCAL_WHISPER_MODEL: Any = None
_LOCAL_WHISPER_KIND: str | None = None


def _get_local_whisper() -> tuple[str | None, Any]:
    global _LOCAL_WHISPER_MODEL, _LOCAL_WHISPER_KIND
    if _LOCAL_WHISPER_MODEL is not None:
        return _LOCAL_WHISPER_KIND, _LOCAL_WHISPER_MODEL

    # Prefer faster-whisper for CPU efficiency
    try:
        from faster_whisper import WhisperModel  # type: ignore

        _LOCAL_WHISPER_MODEL = WhisperModel(
            settings.whisper_model, device="cpu", compute_type="int8"
        )
        _LOCAL_WHISPER_KIND = "faster-whisper"
        return _LOCAL_WHISPER_KIND, _LOCAL_WHISPER_MODEL
    except Exception:
        pass

    # Fallback to openai-whisper if installed
    try:
        import whisper  # type: ignore

        _LOCAL_WHISPER_MODEL = whisper.load_model(settings.whisper_model)
        _LOCAL_WHISPER_KIND = "openai-whisper"
        return _LOCAL_WHISPER_KIND, _LOCAL_WHISPER_MODEL
    except Exception:
        pass

    return None, None


def get_stt_status() -> str:
    pref = settings.stt_provider
    if pref == "browser":
        return "browser-web-speech"
    if pref in ("auto", "faster-whisper", "whisper"):
        try:
            import faster_whisper  # noqa: F401

            return f"faster-whisper:{settings.whisper_model}"
        except Exception:
            pass
        try:
            import whisper  # noqa: F401

            return f"openai-whisper:{settings.whisper_model}"
        except Exception:
            pass
    if pref in ("auto", "openai") and settings.openai_api_key:
        return "openai-whisper-api"
    return "browser-web-speech (install faster-whisper or set OPENAI_API_KEY for server STT)"


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "audio.webm",
    language: str | None = None,
) -> dict[str, Any]:
    """Transcribe uploaded audio clip and return {text, language, provider}."""
    if not audio_bytes:
        raise ValueError("Empty audio recording received.")

    suffix = Path(filename).suffix or ".webm"
    lang_hint = language.split("-")[0].lower() if language else None

    pref = settings.stt_provider
    if pref in ("auto", "faster-whisper", "whisper"):
        kind, model = _get_local_whisper()
        if model is not None:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
                tmp.write(audio_bytes)
                tmp.flush()
                if kind == "faster-whisper":
                    segments, info = model.transcribe(
                        tmp.name, language=lang_hint if lang_hint != "auto" else None, vad_filter=True
                    )
                    text = " ".join(s.text.strip() for s in segments).strip()
                    return {
                        "text": text,
                        "language": info.language or lang_hint or "hi",
                        "provider": f"faster-whisper:{settings.whisper_model}",
                    }
                result = model.transcribe(
                    tmp.name, language=lang_hint if lang_hint != "auto" else None
                )
                return {
                    "text": (result.get("text") or "").strip(),
                    "language": result.get("language") or lang_hint or "hi",
                    "provider": f"openai-whisper:{settings.whisper_model}",
                }

    if pref in ("auto", "openai") and settings.openai_api_key:
        files = {"file": (filename, audio_bytes, "audio/webm")}
        data: dict[str, str] = {"model": "whisper-1"}
        if lang_hint and lang_hint != "auto":
            data["language"] = lang_hint
        resp = httpx.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            data=data,
            files=files,
            timeout=45.0,
        )
        resp.raise_for_status()
        text = (resp.json().get("text") or "").strip()
        return {"text": text, "language": lang_hint or "hi", "provider": "openai-whisper-api"}

    raise RuntimeError(
        "Server-side Whisper STT is not configured. Using browser Web Speech API fallback."
    )
