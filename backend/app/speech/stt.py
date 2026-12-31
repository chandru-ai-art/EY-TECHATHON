"""100% local Speech-to-Text (STT) service.

Primary engine: `faster-whisper` (MIT, CTranslate2 INT8 CPU) with Silero VAD ONNX
preprocessing and automatic multilingual language detection.
Optional engine: AI4Bharat `IndicConformer` (MIT, opt-in via `INDIC_CONFORMER_MODEL`).
Zero cloud or proprietary speech APIs.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..config import settings
from ..runtime.model_manager import model_manager
from .vad import detect_speech_segments, get_vad_status, read_wav_pcm16_mono

logger = logging.getLogger(__name__)

_STT_LOCK = threading.RLock()
_LOCAL_WHISPER_MODEL: Any = None
_INDIC_MODEL: Any = None


def _unload_whisper() -> None:
    global _LOCAL_WHISPER_MODEL
    _LOCAL_WHISPER_MODEL = None


def _unload_indic() -> None:
    global _INDIC_MODEL
    _INDIC_MODEL = None


model_manager.register("faster_whisper", _unload_whisper)
model_manager.register("indic_conformer", _unload_indic)


def _get_faster_whisper() -> Any:
    global _LOCAL_WHISPER_MODEL
    with _STT_LOCK:
        if _LOCAL_WHISPER_MODEL is not None:
            model_manager.mark_used("faster_whisper", True)
            return _LOCAL_WHISPER_MODEL
        from faster_whisper import WhisperModel  # type: ignore

        model_manager.prepare_for_heavy_model("faster_whisper", exclude={"embedder"})
        logger.info(
            "Loading faster-whisper model '%s' (device=cpu, compute_type=%s, threads=%d)...",
            settings.whisper_model,
            settings.whisper_compute_type,
            settings.whisper_cpu_threads,
        )
        _LOCAL_WHISPER_MODEL = WhisperModel(
            settings.whisper_model,
            device="cpu",
            compute_type=settings.whisper_compute_type,
            cpu_threads=settings.whisper_cpu_threads,
            download_root=str(settings.models_dir / "whisper"),
        )
        model_manager.mark_used("faster_whisper", True)
        return _LOCAL_WHISPER_MODEL


def _get_indic_conformer() -> Any:
    """Optional AI4Bharat IndicConformer loader (MIT weights; requires HF transformers + torch)."""
    global _INDIC_MODEL
    if not settings.indic_conformer_model:
        return None
    with _STT_LOCK:
        if _INDIC_MODEL is not None:
            model_manager.mark_used("indic_conformer", True)
            return _INDIC_MODEL
        from transformers import AutoModel  # type: ignore

        model_manager.prepare_for_heavy_model("indic_conformer", exclude={"embedder"})
        logger.info("Loading IndicConformer model '%s'...", settings.indic_conformer_model)
        _INDIC_MODEL = AutoModel.from_pretrained(
            settings.indic_conformer_model,
            trust_remote_code=True,
        )
        model_manager.mark_used("indic_conformer", True)
        return _INDIC_MODEL


def _normalize_with_pyav(input_path: Path, output_path: Path) -> bool:
    """Decode & resample any audio/video container to 16 kHz mono PCM16 WAV using PyAV (zero CLI ffmpeg needed)."""
    try:
        import wave

        import av  # type: ignore
        import numpy as np

        with av.open(str(input_path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                return False
            stream = audio_streams[0]
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            chunks: list[bytes] = []
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(arr.astype(np.int16).tobytes())
            # Flush remaining buffered samples
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                chunks.append(arr.astype(np.int16).tobytes())
            pcm = b"".join(chunks)
            if len(pcm) < 640:
                return False
            with wave.open(str(output_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm)
        return output_path.exists() and output_path.stat().st_size > 44
    except Exception as exc:
        logger.debug("PyAV audio normalization failed (%s).", exc)
        return False


def _normalize_to_wav_16k(input_path: Path, output_path: Path) -> bool:
    """Convert any browser audio/video container to 16 kHz mono 16-bit PCM WAV (ffmpeg CLI or PyAV)."""
    if shutil.which("ffmpeg"):
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(input_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-sample_fmt",
                    "s16",
                    str(output_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=30,
            )
            if output_path.exists() and output_path.stat().st_size > 44:
                return True
        except Exception as exc:
            logger.warning("ffmpeg normalization failed (%s); trying PyAV.", exc)
    return _normalize_with_pyav(input_path, output_path)


def get_stt_status() -> str:
    pref = settings.stt_provider
    if pref == "disabled":
        return "disabled"
    if pref in ("auto", "indic-conformer", "indic") and settings.indic_conformer_model:
        try:
            import transformers  # noqa: F401

            return f"indic-conformer:{settings.indic_conformer_model}"
        except Exception:
            pass
    if pref in ("auto", "faster-whisper", "whisper"):
        try:
            import faster_whisper  # noqa: F401

            return f"faster-whisper:{settings.whisper_model} ({settings.whisper_compute_type}, vad={get_vad_status()})"
        except Exception:
            pass
    return "unavailable (install faster-whisper for local offline STT)"


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "audio.webm",
    language: str | None = None,
) -> dict[str, Any]:
    """Transcribe audio locally and return {text, language, confidence, provider, vad, latency_ms}."""
    if not audio_bytes:
        raise ValueError("Empty audio recording received.")

    t0 = time.perf_counter()
    suffix = Path(filename).suffix.lower() or ".webm"
    raw_hint = (language or "").split("-")[0].lower().strip()
    lang_hint = raw_hint if raw_hint and raw_hint != "auto" else None

    pref = settings.stt_provider
    if pref == "disabled":
        raise RuntimeError("Local STT is disabled by configuration.")

    with tempfile.TemporaryDirectory(prefix="nami_stt_") as tmpdir:
        in_path = Path(tmpdir) / f"input{suffix}"
        in_path.write_bytes(audio_bytes)

        wav_path = Path(tmpdir) / "normalized.wav"
        is_wav_16k = False
        if suffix == ".wav":
            try:
                _arr, sr = read_wav_pcm16_mono(in_path)
                if sr == 16000:
                    wav_path = in_path
                    is_wav_16k = True
            except Exception:
                pass
        if not is_wav_16k:
            is_wav_16k = _normalize_to_wav_16k(in_path, wav_path)

        audio_target = wav_path if is_wav_16k else in_path
        pcm_audio: Any = None
        vad_info: dict[str, Any] = {"has_speech": True, "speech_ratio": 1.0, "backend": "skipped"}

        if is_wav_16k:
            try:
                pcm_audio, sr = read_wav_pcm16_mono(wav_path)
                if settings.vad_enabled:
                    vad_info = detect_speech_segments(pcm_audio, sr)
                    if not vad_info["has_speech"]:
                        return {
                            "text": "",
                            "language": lang_hint or "auto",
                            "confidence": 0.0,
                            "provider": f"vad:{vad_info['backend']}",
                            "vad": {k: v for k, v in vad_info.items() if k != "segments"},
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        }
            except Exception as exc:
                logger.warning("WAV PCM read / VAD preprocessing skipped: %s", exc)
                pcm_audio = None

        if not is_wav_16k:
            raise ValueError("Could not decode audio recording. Please send a valid audio file.")

        # 1. Optional AI4Bharat IndicConformer (explicitly configured only)
        if pref in ("auto", "indic-conformer", "indic") and settings.indic_conformer_model:
            try:
                model = _get_indic_conformer()
                if model is not None:
                    import torchaudio  # type: ignore

                    wav, sr = torchaudio.load(str(audio_target))
                    if sr != 16000:
                        wav = torchaudio.functional.resample(wav, sr, 16000)
                    if wav.shape[0] > 1:
                        wav = wav.mean(dim=0, keepdim=True)
                    text = str(model(wav, lang_hint or "hi", "ctc")).strip()
                    return {
                        "text": text,
                        "language": lang_hint or "hi",
                        "confidence": 0.85 if text else 0.0,
                        "provider": f"indic-conformer:{settings.indic_conformer_model}",
                        "vad": {k: v for k, v in vad_info.items() if k != "segments"},
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    }
            except Exception as exc:
                logger.warning("IndicConformer STT failed (%s); falling back to faster-whisper.", exc)

        # 2. Primary: faster-whisper (MIT, local CTranslate2 INT8 CPU)
        if pref in ("auto", "faster-whisper", "whisper"):
            try:
                with model_manager.inference_slot("faster_whisper", required_mb=350.0, timeout_s=45.0):
                    model = _get_faster_whisper()
                    initial_prompt = (
                        "NAMI, Aadhaar, PAN, PM-KISAN, Ayushman Bharat, Ration Card, OTP, CSC, e-KYC, "
                        "வணக்கம், நன்றி, எப்படி, விண்ணப்பம், नमस्ते, आवेदन, योजना."
                        if lang_hint in (None, "ta", "hi", "ml", "te", "kn")
                        else None
                    )
                    # Pass pre-decoded float32 PCM array when available to avoid PyAV 19+
                    # incompatibilities inside faster_whisper.audio.decode_audio(metadata_errors=...).
                    whisper_input = pcm_audio if pcm_audio is not None else str(audio_target)
                    segments, info = model.transcribe(
                        whisper_input,
                        language=lang_hint,
                        beam_size=settings.whisper_beam_size,
                        vad_filter=False if settings.vad_enabled and is_wav_16k else settings.vad_enabled,
                        condition_on_previous_text=False,
                        initial_prompt=initial_prompt,
                    )
                    seg_list = [s.text.strip() for s in segments if s.text]
                    text = " ".join(seg_list).strip()
                    detected_lang = (getattr(info, "language", None) or lang_hint or "en").lower()
                    lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
                    return {
                        "text": text,
                        "language": detected_lang,
                        "confidence": round(lang_prob, 3),
                        "provider": f"faster-whisper:{settings.whisper_model}",
                        "streaming_mode": "chunked-upload",
                        "vad": {k: v for k, v in vad_info.items() if k != "segments"},
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    }
            except ImportError as exc:
                raise RuntimeError(
                    "faster-whisper is not installed. Run: backend/.venv/bin/pip install -r backend/requirements-ml.txt"
                ) from exc

    raise RuntimeError("No local STT engine available.")
