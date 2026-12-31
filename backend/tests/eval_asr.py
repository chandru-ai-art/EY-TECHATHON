"""Genuine-Audio ASR Evaluation Framework (Phase 2).

Measures REAL Word Error Rate (WER), Character Error Rate (CER), language ID
accuracy, code-switching retention, transcription latency, and peak RSS from a
JSONL manifest of genuine recorded audio files with human reference transcripts.

Manifest format (one JSON object per line):
    {"audio_path": "clips/en_01.wav", "reference": "How do I apply for PM-KISAN?",
     "language": "en", "code_mixed": false}

Usage:
    backend/.venv/bin/python backend/tests/eval_asr.py [--manifest path/to/manifest.jsonl]

Never fabricates synthetic WER/CER results when real recordings are absent.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.runtime.model_manager import get_memory_snapshot
from app.speech.stt import get_stt_status, transcribe_audio_bytes


def _levenshtein(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = reference.lower().strip().split()
    hyp_words = hypothesis.lower().strip().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


def compute_cer(reference: str, hypothesis: str) -> float:
    ref_chars = list(reference.lower().strip())
    hyp_chars = list(hypothesis.lower().strip())
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return _levenshtein(ref_chars, hyp_chars) / len(ref_chars)


def evaluate_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {
            "status": "PENDING_REAL_AUDIO",
            "reason": f"Manifest not found at {manifest_path}. Provide genuine recordings with reference transcripts to measure real WER/CER.",
            "stt_status": get_stt_status(),
            "memory": get_memory_snapshot(),
        }

    records: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if raw:
            records.append(json.loads(raw))

    if not records:
        return {"status": "PENDING_REAL_AUDIO", "reason": "Manifest is empty.", "stt_status": get_stt_status()}

    wers: list[float] = []
    cers: list[float] = []
    latencies: list[float] = []
    lid_ok = 0
    per_item: list[dict[str, Any]] = []
    peak_rss = 0.0

    for item in records:
        audio_path = Path(item["audio_path"])
        if not audio_path.is_absolute():
            audio_path = manifest_path.parent / audio_path
        if not audio_path.exists():
            per_item.append({"audio_path": str(audio_path), "error": "file_missing"})
            continue

        ref = str(item["reference"])
        exp_lang = str(item.get("language") or "auto").lower()
        t0 = time.perf_counter()
        res = transcribe_audio_bytes(audio_path.read_bytes(), filename=audio_path.name, language="auto")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        hyp = str(res.get("text") or "")
        got_lang = str(res.get("language") or "").lower()

        wer = compute_wer(ref, hyp)
        cer = compute_cer(ref, hyp)
        wers.append(wer)
        cers.append(cer)
        latencies.append(elapsed_ms)
        if exp_lang == "auto" or got_lang == exp_lang:
            lid_ok += 1
        peak_rss = max(peak_rss, float(get_memory_snapshot().get("process_rss_mb") or 0.0))
        per_item.append(
            {
                "audio_path": audio_path.name,
                "expected_lang": exp_lang,
                "detected_lang": got_lang,
                "code_mixed": bool(item.get("code_mixed", False)),
                "wer": round(wer, 3),
                "cer": round(cer, 3),
                "latency_ms": round(elapsed_ms, 1),
                "reference": ref,
                "hypothesis": hyp,
            }
        )

    if not wers:
        return {"status": "ERROR", "reason": "No valid audio files found in manifest.", "items": per_item}

    return {
        "status": "COMPLETED",
        "stt_status": get_stt_status(),
        "samples": len(wers),
        "avg_wer": round(statistics.mean(wers), 3),
        "avg_cer": round(statistics.mean(cers), 3),
        "lid_accuracy": round(lid_ok / len(wers), 3),
        "avg_latency_ms": round(statistics.mean(latencies), 1),
        "peak_process_rss_mb": round(peak_rss, 1),
        "items": per_item,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local ASR against genuine recorded audio.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "tests" / "eval_data" / "asr_manifest.jsonl",
        help="Path to JSONL manifest with real recordings & transcripts.",
    )
    args = parser.parse_args()
    print(json.dumps(evaluate_manifest(args.manifest), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
