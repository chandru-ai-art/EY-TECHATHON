"""Local Voice Activity Detection (Silero VAD ONNX via onnxruntime, MIT License).

Avoids PyTorch entirely (~2 MB ONNX weight, ~25 MB RAM on CPU).
If the ONNX weight is not yet cached locally, falls back cleanly to a deterministic
RMS energy VAD so offline voice capture always degrades gracefully.
"""

from __future__ import annotations

import logging
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np

from ..config import settings

logger = logging.getLogger(__name__)

_VAD_LOCK = threading.RLock()
_VAD_SESSION: Any = None
_VAD_LOAD_FAILED = False


def _find_silero_onnx() -> Path | None:
    if settings.vad_model_path:
        p = Path(settings.vad_model_path)
        if p.exists():
            return p
    candidates = [
        settings.models_dir / "silero" / "silero_vad.onnx",
        settings.models_dir / "silero_vad.onnx",
    ]
    for c in candidates:
        if c.exists():
            return c
    # Also reuse faster-whisper's bundled silero_vad.onnx if present
    try:
        import faster_whisper  # type: ignore

        bundled = Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"
        if bundled.exists():
            return bundled
        bundled_legacy = Path(faster_whisper.__file__).parent / "assets" / "silero_vad.onnx"
        if bundled_legacy.exists():
            return bundled_legacy
    except Exception:
        pass
    return None


def _get_vad_session() -> Any:
    global _VAD_SESSION, _VAD_LOAD_FAILED
    with _VAD_LOCK:
        if _VAD_SESSION is not None:
            return _VAD_SESSION
        if _VAD_LOAD_FAILED or not settings.vad_enabled:
            return None
        onnx_path = _find_silero_onnx()
        if onnx_path is None:
            _VAD_LOAD_FAILED = True
            return None
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            _VAD_SESSION = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            logger.info("Loaded Silero VAD ONNX model from %s", onnx_path)
            return _VAD_SESSION
        except Exception as exc:
            logger.warning("Silero VAD ONNX unavailable (%s); using RMS fallback.", exc)
            _VAD_LOAD_FAILED = True
            return None


def get_vad_status() -> str:
    if not settings.vad_enabled:
        return "disabled"
    p = _find_silero_onnx()
    if p is not None:
        return f"silero-vad-onnx ({p.name})"
    return "rms-energy-fallback (place silero_vad.onnx in data/models/silero/)"


def read_wav_pcm16_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into float32 array in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth}")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    return audio, sr


def _detect_rms_segments(
    audio: np.ndarray, sample_rate: int, threshold_rms: float = 0.012
) -> list[tuple[int, int]]:
    frame_len = max(1, int(sample_rate * 0.03))
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return []
    rms = np.sqrt(np.mean(audio[: n_frames * frame_len].reshape(n_frames, frame_len) ** 2, axis=1))
    speech_flags = rms >= threshold_rms
    return _flags_to_segments(speech_flags, frame_len, len(audio), sample_rate)


def _flags_to_segments(
    flags: np.ndarray, frame_len: int, total_samples: int, sample_rate: int
) -> list[tuple[int, int]]:
    min_speech_frames = max(1, int((settings.vad_min_speech_ms / 1000.0) * sample_rate / frame_len))
    pad_samples = int(0.18 * sample_rate)
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for i, active in enumerate(flags):
        if active and start is None:
            start = i
        elif not active and start is not None:
            if (i - start) >= min_speech_frames:
                s = max(0, start * frame_len - pad_samples)
                e = min(total_samples, i * frame_len + pad_samples)
                segments.append((s, e))
            start = None
    if start is not None and (len(flags) - start) >= min_speech_frames:
        s = max(0, start * frame_len - pad_samples)
        segments.append((s, total_samples))
    # Merge overlapping segments
    merged: list[tuple[int, int]] = []
    for s, e in segments:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def detect_speech_segments(audio: np.ndarray, sample_rate: int = 16000) -> dict[str, Any]:
    """Return speech segments, ratio, and backend used for 16 kHz mono float32 audio."""
    if len(audio) == 0:
        return {"has_speech": False, "segments": [], "speech_ratio": 0.0, "backend": "empty"}

    session = _get_vad_session()
    if session is None or sample_rate != 16000:
        segs = _detect_rms_segments(audio, sample_rate)
        speech_samples = sum(e - s for s, e in segs)
        return {
            "has_speech": bool(segs),
            "segments": segs,
            "speech_ratio": round(speech_samples / max(1, len(audio)), 3),
            "backend": "rms-energy-fallback",
        }

    try:
        frame_len = 512  # Silero 16 kHz hop size (32 ms)
        n_frames = len(audio) // frame_len
        if n_frames == 0:
            return {"has_speech": False, "segments": [], "speech_ratio": 0.0, "backend": "silero-vad-onnx"}

        input_names = {inp.name for inp in session.get_inputs()}
        is_v6 = "h" in input_names and "c" in input_names
        probs: list[float] = []

        if is_v6:
            h = np.zeros((1, 1, 128), dtype=np.float32)
            c = np.zeros((1, 1, 128), dtype=np.float32)
            ctx = np.zeros(64, dtype=np.float32)
            for i in range(n_frames):
                frame = audio[i * frame_len : (i + 1) * frame_len].astype(np.float32)
                window = np.concatenate([ctx, frame], axis=0).reshape(1, 576)
                ctx = frame[-64:]
                out = session.run(None, {"input": window, "h": h, "c": c})
                prob = float(np.asarray(out[0]).reshape(-1)[0])
                h = np.asarray(out[1], dtype=np.float32)
                c = np.asarray(out[2], dtype=np.float32)
                probs.append(prob)
        else:
            state = np.zeros((2, 1, 128), dtype=np.float32)
            sr_tensor = np.array(sample_rate, dtype=np.int64)
            for i in range(n_frames):
                chunk = audio[i * frame_len : (i + 1) * frame_len].reshape(1, frame_len).astype(np.float32)
                feed: dict[str, Any] = {"input": chunk}
                if "state" in input_names:
                    feed["state"] = state
                if "sr" in input_names:
                    feed["sr"] = sr_tensor
                out = session.run(None, feed)
                prob = float(np.asarray(out[0]).reshape(-1)[0])
                if len(out) > 1 and "state" in input_names:
                    state = np.asarray(out[1], dtype=np.float32)
                probs.append(prob)

        flags = np.asarray(probs, dtype=np.float32) >= settings.vad_threshold
        segs = _flags_to_segments(flags, frame_len, len(audio), sample_rate)
        speech_samples = sum(e - s for s, e in segs)
        return {
            "has_speech": bool(segs),
            "segments": segs,
            "speech_ratio": round(speech_samples / max(1, len(audio)), 3),
            "backend": "silero-vad-onnx",
        }
    except Exception as exc:
        logger.warning("Silero VAD inference failed (%s); falling back to RMS.", exc)
        segs = _detect_rms_segments(audio, sample_rate)
        speech_samples = sum(e - s for s, e in segs)
        return {
            "has_speech": bool(segs),
            "segments": segs,
            "speech_ratio": round(speech_samples / max(1, len(audio)), 3),
            "backend": "rms-energy-fallback",
        }
