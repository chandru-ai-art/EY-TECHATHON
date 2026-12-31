"""100% local Text-to-Speech (TTS) service using Piper TTS (ONNX Runtime, GPL-3.0).

Zero cloud TTS APIs (no `edge-tts`, no Bodhan external webhook).
Enforces per-voice license auditing (`MODEL_LICENSES.md`): `-NC` voices are refused
by default unless `PIPER_ALLOW_NONCOMMERCIAL=true`.
Falls back transparently to local `espeak-ng` if installed when a voice `.onnx` file
is not yet downloaded, or returns a clean error so the frontend can use local device TTS.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import shutil
import subprocess
import threading
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any

from ..config import settings
from ..languages import LANGUAGES, get_language
from ..runtime.model_manager import model_manager

logger = logging.getLogger(__name__)

_TTS_LOCK = threading.RLock()
_VOICE_CACHE: OrderedDict[str, Any] = OrderedDict()

# Known non-commercial voice identifiers to reject unless explicitly opted in.
_NONCOMMERCIAL_VOICES = {
    "hi_IN-pratham-medium",
    "hi_IN-priyamvada-medium",
    "en_GB-alba-medium",
}


def _unload_piper_voices() -> None:
    with _TTS_LOCK:
        _VOICE_CACHE.clear()


model_manager.register("piper_tts", _unload_piper_voices)


def _clean_for_speech(text: str) -> str:
    """Strip markdown symbols and raw URLs so spoken output sounds natural."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"[*_`#>]+", " ", text)
    text = re.sub(r"•|–|—", ", ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _resolve_voice_path(voice_name: str | None) -> Path | None:
    if not voice_name:
        return None
    if voice_name in _NONCOMMERCIAL_VOICES and not settings.piper_allow_noncommercial:
        logger.warning(
            "Skipping Piper voice '%s' (non-commercial dataset license). "
            "Set PIPER_ALLOW_NONCOMMERCIAL=true only for non-commercial local testing.",
            voice_name,
        )
        return None
    voices_dir = settings.piper_voices_dir
    for candidate in (
        voices_dir / f"{voice_name}.onnx",
        voices_dir / voice_name / f"{voice_name}.onnx",
    ):
        if candidate.exists() and candidate.with_suffix(".onnx.json").exists():
            return candidate
    return None


def list_installed_voices() -> list[dict[str, Any]]:
    """List installed and configured local Piper voice models with license audit metadata."""
    out: list[dict[str, Any]] = []
    for code, cfg in LANGUAGES.items():
        path = _resolve_voice_path(cfg.piper_voice) or _resolve_voice_path(cfg.piper_voice_alt)
        out.append(
            {
                "language": code,
                "name": cfg.name_en,
                "piper_voice": cfg.piper_voice,
                "installed": path is not None,
                "model_file": path.name if path else None,
                "license_note": cfg.piper_license_note,
                "commercial_safe": cfg.piper_commercial_safe,
                "espeak_fallback_available": bool(shutil.which("espeak-ng") or shutil.which("espeak")),
            }
        )
    return out


def get_tts_status() -> str:
    pref = settings.tts_provider
    if pref in ("none", "disabled", "browser"):
        return "client-local-synthesis"
    installed = [v for v in list_installed_voices() if v["installed"]]
    if installed:
        return f"piper-tts ({len(installed)}/{len(LANGUAGES)} local voices installed)"
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return "espeak-ng (local fallback; download Piper .onnx voices for neural speech)"
    try:
        import piper  # noqa: F401

        return "piper-tts (engine ready; download .onnx voices into data/models/piper/)"
    except Exception:
        return "unavailable (install piper-tts and download local .onnx voices)"


def _get_piper_voice(model_path: Path) -> Any:
    key = str(model_path)
    with _TTS_LOCK:
        if key in _VOICE_CACHE:
            _VOICE_CACHE.move_to_end(key)
            model_manager.mark_used("piper_tts", True)
            return _VOICE_CACHE[key]

        from piper import PiperVoice  # type: ignore

        while len(_VOICE_CACHE) >= settings.piper_max_cached_voices:
            _VOICE_CACHE.popitem(last=False)

        logger.info("Loading local Piper voice: %s", model_path.name)
        voice = PiperVoice.load(str(model_path))
        _VOICE_CACHE[key] = voice
        model_manager.mark_used("piper_tts", True)
        return voice


def _synthesize_piper_wav(text: str, model_path: Path, slow: bool) -> bytes:
    """Synthesize WAV audio locally via piper-tts Python API."""
    voice = _get_piper_voice(model_path)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        # Piper 1.3+ uses SynthesisConfig; older releases accept length_scale kwarg.
        try:
            from piper.config import SynthesisConfig  # type: ignore

            syn_cfg = SynthesisConfig(length_scale=1.18 if slow else 1.0)
            voice.synthesize_wav(text, wav_file, syn_config=syn_cfg)
        except Exception:
            voice.synthesize(text, wav_file, length_scale=1.18 if slow else 1.0)
    return buf.getvalue()


def _synthesize_espeak_wav(text: str, espeak_voice: str, slow: bool) -> bytes:
    """Offline fallback using local espeak-ng binary (GPL-3.0) if installed."""
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        raise RuntimeError("espeak-ng is not installed.")
    speed = "135" if slow else "160"
    proc = subprocess.run(
        [exe, "-v", espeak_voice, "-s", speed, "--stdout", text],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
    )
    return proc.stdout


def _convert_wav_to_mp3_if_available(wav_bytes: bytes) -> tuple[bytes, str]:
    """Optional compact MP3 transcoding via local ffmpeg; otherwise serve lossless WAV."""
    if not shutil.which("ffmpeg"):
        return wav_bytes, "audio/wav"
    try:
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", "pipe:0", "-codec:a", "libmp3lame", "-qscale:a", "5", "-f", "mp3", "pipe:1"],
            input=wav_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=20,
            check=True,
        )
        if len(proc.stdout) > 200:
            return proc.stdout, "audio/mpeg"
    except Exception:
        pass
    return wav_bytes, "audio/wav"


async def synthesize_speech(
    text: str, language: str = "hi", slow: bool = False
) -> tuple[bytes, str, str]:
    """Synthesize speech 100% locally and return (audio_bytes, media_type, provider_name)."""
    spoken_text = _clean_for_speech(text)[:1800]
    if not spoken_text:
        raise ValueError("No speakable text provided.")

    pref = settings.tts_provider
    if pref in ("none", "disabled", "browser"):
        raise RuntimeError("Server-side TTS disabled; use local client playback.")

    lang_cfg = get_language(language)
    voice_name = lang_cfg.piper_voice or lang_cfg.piper_voice_alt or lang_cfg.espeak_voice
    cache_key = hashlib.sha256(
        f"local|{lang_cfg.code}|{voice_name}|{slow}|{spoken_text}".encode("utf-8")
    ).hexdigest()[:24]

    cache_dir = Path(settings.tts_cache_dir)
    for ext, mime in ((".wav", "audio/wav"), (".mp3", "audio/mpeg")):
        cpath = cache_dir / f"{cache_key}{ext}"
        if cpath.exists() and cpath.stat().st_size > 200:
            return cpath.read_bytes(), mime, "local-tts-cache"

    # 1. Primary: Local Piper TTS ONNX
    if pref in ("auto", "piper", "piper-tts"):
        candidates: list[str] = []
        if lang_cfg.piper_voice:
            candidates.append(lang_cfg.piper_voice)
        if lang_cfg.piper_voice_alt:
            candidates.append(lang_cfg.piper_voice_alt)
        for vname in candidates:
            model_path = _resolve_voice_path(vname)
            if model_path is None:
                continue
            try:
                wav_bytes = _synthesize_piper_wav(spoken_text, model_path, slow=slow)
                if len(wav_bytes) > 200:
                    audio, mime = _convert_wav_to_mp3_if_available(wav_bytes)
                    ext = ".mp3" if mime == "audio/mpeg" else ".wav"
                    (cache_dir / f"{cache_key}{ext}").write_bytes(audio)
                    return audio, mime, f"piper:{vname}"
            except Exception as exc:
                logger.warning("Local Piper voice %s failed (%s)", vname, exc)

    # 2. Secondary local offline fallback: espeak-ng
    if pref in ("auto", "espeak", "espeak-ng"):
        try:
            wav_bytes = _synthesize_espeak_wav(spoken_text, lang_cfg.espeak_voice, slow=slow)
            if len(wav_bytes) > 200:
                (cache_dir / f"{cache_key}.wav").write_bytes(wav_bytes)
                return wav_bytes, "audio/wav", f"espeak-ng:{lang_cfg.espeak_voice}"
        except Exception as exc:
            logger.debug("espeak-ng fallback unavailable: %s", exc)

    raise RuntimeError(
        f"No local TTS voice installed for '{lang_cfg.code}'. "
        f"Download '{lang_cfg.piper_voice or 'compatible voice'}' into {settings.piper_voices_dir} "
        "or install espeak-ng."
    )
