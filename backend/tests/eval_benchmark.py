"""Phase E Benchmark & Latency / Resource Measurement Script (Real Measured Numbers).

Run with:
    backend/.venv/bin/python backend/tests/eval_benchmark.py
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.export_pdf import build_case_file_pdf
from app.journey import (
    JourneyDefinition,
    JourneyOrchestrator,
    JourneyStateStore,
    build_case_file,
    classify_intent,
)
from app.rag.llm import generate_grounded_answer, get_active_llm_name
from app.rag.pipeline import RAGPipeline
from app.speech.stt import get_stt_status
from app.speech.tts import get_tts_status, synthesize_speech


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _process_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def main() -> None:
    print("=== NAMI PHASE E MEASURED BENCHMARK ===")
    print(f"Configured LLM: {get_active_llm_name()}")
    print(f"Configured STT: {get_stt_status()}")
    print(f"Configured TTS: {get_tts_status()}")

    rag = RAGPipeline()
    print(f"Embedding backend: {rag.store.embedder.name}")
    print(f"Vector store backend: {rag.store.backend_name}")

    # 1. Intent classification latency (20 representative samples)
    queries = [
        "Help me apply for this service",
        "मुझे राशन कार्ड बनवाना है",
        "இந்த ஆவணத்தில் என்ன எழுதி இருக்கிறது?",
        "Am I officially eligible?",
        "What documents are required?",
        "Who won the cricket match?",
        "Give me a summary",
        "28",
        "ஆம்",
        "Actually change it to 30",
    ] * 2

    intent_ms: list[float] = []
    for q in queries:
        t0 = time.perf_counter()
        classify_intent(q)
        intent_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Retrieval latency against existing vector store (10 queries)
    ret_ms: list[float] = []
    for q in queries[:10]:
        t0 = time.perf_counter()
        rag.retrieve(q, top_k=5)
        ret_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Answer generation latency (live LLM provider vs local fallback)
    sample_chunks = rag.retrieve("Mujhe ration card kaise banwana hai?", top_k=3)
    gen_ms: list[float] = []
    providers_used: list[str] = []
    for q in ("How to apply?", "Documents needed?", "Fees and time?"):
        t0 = time.perf_counter()
        _ans, prov = generate_grounded_answer(
            question=q,
            chunks=sample_chunks,
            history=[],
            reply_lang="en",
            is_hinglish=False,
        )
        gen_ms.append((time.perf_counter() - t0) * 1000.0)
        providers_used.append(prov)

    # 4. TTS latency (edge-tts live synthesis across 3 languages; skips gracefully if offline)
    tts_ms: list[float] = []
    tts_failures = 0
    for lang, phrase in (
        ("hi", "दस्तावेज़ अपलोड हो गया है।"),
        ("ta", "ஆவணம் பதிவேற்றம் ஆனது."),
        ("en", "Document uploaded."),
    ):
        t0 = time.perf_counter()
        try:
            asyncio.run(synthesize_speech(phrase, language=lang))
            tts_ms.append((time.perf_counter() - t0) * 1000.0)
        except Exception as exc:
            tts_failures += 1
            print(f"TTS error ({lang}): {exc}")

    # 5. CaseFile + PDF generation latency
    pdf_ms: list[float] = []
    j = JourneyDefinition(
        journey_id="bench_j",
        journey_name="Synthetic Benchmark Journey",
        version="1.0",
        approval_status="APPROVED",
        is_synthetic_fixture=True,
        source_document_ids=["bench_doc"],
    )
    with tempfile.TemporaryDirectory() as tmp:
        st = JourneyStateStore(Path(tmp) / "b.db").get_or_create("b1", journey_id="bench_j")
        for _ in range(3):
            t0 = time.perf_counter()
            cf = build_case_file("b1", j, st, [], [], original_request="Benchmark", allow_synthetic_for_testing=True)
            build_case_file_pdf(cf.model_dump())
            pdf_ms.append((time.perf_counter() - t0) * 1000.0)

    print("\n--- LATENCY SUMMARY (ms) ---")
    for name, vals in (
        ("Intent classification", intent_ms),
        ("Hybrid retrieval", ret_ms),
        (f"Answer generation ({set(providers_used)})", gen_ms),
        ("TTS synthesis (cached/live)", tts_ms),
        ("CaseFile JSON + PDF", pdf_ms),
    ):
        if vals:
            print(
                f"{name:38s} | avg={statistics.mean(vals):7.2f} | p50={_pct(vals, 50):7.2f} | p95={_pct(vals, 95):7.2f}"
            )
        else:
            print(f"{name:38s} | no successful samples")
    print(f"TTS failures: {tts_failures}/3")

    print("\n--- RESOURCE FOOTPRINT ---")
    print(f"Backend RSS memory: {_process_rss_mb():.2f} MB")
    print(f"SQLite DB size:     {(settings.sessions_db_path.stat().st_size / 1024.0):.1f} KB")
    print(f"Vector store size:  {(_dir_size_bytes(settings.vector_store_dir) / 1024.0):.1f} KB")
    print(f"TTS cache size:     {(_dir_size_bytes(settings.tts_cache_dir) / 1024.0):.1f} KB")


if __name__ == "__main__":
    main()
