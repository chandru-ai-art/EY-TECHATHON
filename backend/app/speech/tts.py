"""Text-to-Speech (TTS) service supporting Bodhan AI hook and edge-tts natural Indian voices."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

import edge_tts
import httpx

from ..config import settings
from ..languages import get_language

logger = logging.getLogger(__name__)


def _clean_for_speech(text: str) -> str:
    """Strip markdown symbols and raw URLs so spoken output sounds warm and natural."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"[*_`#>]+", " ", text)
    text = re.sub(r"•|–|—", ", ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_tts_status() -> str:
    pref = settings.tts_provider
    if pref in ("auto", "bodhan") and settings.bodhan_tts_url:
        return "bodhan-ai"
    if pref in ("auto", "edge-tts", "edge"):
        return "edge-tts (natural Indian neural voices)"
    return "browser-speech-synthesis"


async def _synthesize_bodhan(text: str, language: str) -> bytes:
    """Optional Bodhan AI TTS webhook integration."""
    headers = {"Content-Type": "application/json"}
    if settings.bodhan_api_key:
        headers["Authorization"] = f"Bearer {settings.bodhan_api_key}"
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            settings.bodhan_tts_url,
            headers=headers,
            json={"text": text, "language": language},
        )
        resp.raise_for_status()
        return resp.content


async def _synthesize_edge_tts(text: str, voice: str, slow: bool) -> bytes:
    rate = "-12%" if slow else "-3%"
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    chunks: list[bytes] = []
    async for msg in communicate.stream():
        if msg["type"] == "audio":
            chunks.append(msg["data"])
    return b"".join(chunks)


async def synthesize_speech(
    text: str, language: str = "hi", slow: bool = False
) -> tuple[bytes, str, str]:
    """Return (mp3_bytes, media_type, provider_name) with on-disk caching."""
    spoken_text = _clean_for_speech(text)[:1800]
    if not spoken_text:
        raise ValueError("No speakable text provided.")

    lang_cfg = get_language(language)
    cache_key = hashlib.sha256(
        f"{lang_cfg.code}|{slow}|{spoken_text}".encode("utf-8")
    ).hexdigest()[:24]
    cache_path = Path(settings.tts_cache_dir) / f"{cache_key}.mp3"

    if cache_path.exists() and cache_path.stat().st_size > 200:
        return cache_path.read_bytes(), "audio/mpeg", "edge-tts-cache"

    pref = settings.tts_provider
    if pref in ("auto", "bodhan") and settings.bodhan_tts_url:
        try:
            audio = await _synthesize_bodhan(spoken_text, lang_cfg.code)
            if audio:
                cache_path.write_bytes(audio)
                return audio, "audio/mpeg", "bodhan-ai"
        except Exception as exc:
            logger.warning("Bodhan AI TTS failed (%s); falling back to edge-tts.", exc)

    if pref in ("auto", "edge-tts", "edge"):
        last_exc: Exception | None = None
        for voice in (lang_cfg.edge_voice, lang_cfg.edge_voice_alt, "hi-IN-SwaraNeural"):
            try:
                audio = await _synthesize_edge_tts(spoken_text, voice=voice, slow=slow)
                if audio and len(audio) > 200:
                    cache_path.write_bytes(audio)
                    return audio, "audio/mpeg", f"edge-tts:{voice}"
            except Exception as exc:
                last_exc = exc
                logger.warning("edge-tts voice %s failed (%s)", voice, exc)
        if last_exc:
            raise RuntimeError(f"TTS synthesis failed: {last_exc}") from last_exc

    raise RuntimeError("No TTS provider available on backend.")
