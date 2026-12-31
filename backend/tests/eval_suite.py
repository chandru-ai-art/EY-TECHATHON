"""Comprehensive Local Open-Source Evaluation Suite (Priority G).

Evaluates across all 6 core axes using strictly local inference:
1. Multilingual & code-mixed language detection accuracy (9 scripts + Romanized code-mix).
2. Retrieval quality (Recall@5, MRR@5) on multilingual/cross-lingual civic queries.
3. Grounding gate precision/recall (in-KB vs. out-of-KB refusal + numeric fidelity).
4. Speech stack readiness & VAD check (Silero VAD ONNX on synthetic silence/tone).
5. Local TTS readiness & license safety check (verifies -NC voices excluded by default).
6. Local LLM generation latency & grounding fidelity (Qwen3 via Ollama when available).

Run with:
    backend/.venv/bin/python backend/tests/eval_suite.py
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.document_intelligence.ocr_engine import get_ocr_status
from app.language_detect import detect_language_detailed
from app.rag.embeddings import get_embedding_status
from app.rag.llm import generate_grounded_answer, get_active_llm_name, verify_answer_grounding
from app.rag.ollama_client import get_ollama_status
from app.rag.pgvector_store import check_pgvector_available
from app.rag.pipeline import RAGPipeline
from app.runtime.model_manager import get_memory_snapshot
from app.speech.stt import get_stt_status
from app.speech.tts import _NONCOMMERCIAL_VOICES, get_tts_status, list_installed_voices
from app.speech.vad import detect_speech_segments, get_vad_status

LANG_TEST_CASES: list[tuple[str, str, bool]] = [
    ("मुझे राशन कार्ड कैसे बनवाना है?", "hi", False),
    ("How do I apply for PM-KISAN scheme?", "en", False),
    ("ஆயுஷ்மான் கார்டு எப்படி வாங்குவது?", "ta", False),
    ("పెన్షన్ కోసం ఏ పత్రాలు కావాలి?", "te", False),
    ("ಪಿಂಚಣಿ ಪಡೆಯಲು ಅರ್ಜಿ ಹೇಗೆ ಸಲ್ಲಿಸಬೇಕು?", "kn", False),
    ("রেশন কার্ডের জন্য কী কাগজ লাগবে?", "bn", False),
    ("मला वृद्धापकाळ पेन्शन योजना कशी मिळेल?", "mr", False),
    ("આયુષ્માન કાર્ડ કેવી રીતે બનાવવું?", "gu", False),
    ("ਪੈਨਸ਼ਨ ਲਈ ਕਿਹੜੇ ਕਾਗਜ਼ ਚਾਹੀਦੇ ਹਨ?", "pa", False),
    ("എനിക്ക് റേഷൻ കാർഡ് എങ്ങനെ അപേക്ഷിക്കാം?", "ml", False),
    # Romanized code-mix
    ("Mujhe ration card kaise banwana hai?", "hi", True),
    ("Enakku pension eppadi vaanganum?", "ta", True),
    ("Naaku PM-KISAN ela apply cheyali?", "te", True),
    ("Nanage ration card hege sigutte?", "kn", True),
    ("Amar ration card kivabe korbo?", "bn", True),
    ("Mala pension arj kasa karaycha?", "mr", True),
    ("Mane ayushman card kevi rite malse?", "gu", True),
    ("Mainu kisan yojana kiven milega?", "pa", True),
    ("Enikku ration card engane kittum?", "ml", True),
]

RETRIEVAL_CASES: list[tuple[str, str]] = [
    ("How to apply for Ration Card?", "ration"),
    ("Mujhe ration card kaise banwana hai?", "ration"),
    ("PM-KISAN e-KYC kaise karein?", "kisan"),
    ("farmer 6000 installment eligibility", "kisan"),
    ("Ayushman Bharat 5 lakh hospital cashless", "ayushman"),
    ("आयुष्मान कार्ड अस्पताल इलाज", "ayushman"),
    ("Senior citizen old age pension 60 years BPL", "pension"),
    ("jeevan pramaan life certificate november", "pension"),
]

OUT_OF_KB_CASES: list[str] = [
    "Who won the cricket world cup in 2023?",
    "How do I apply for a US tourist visa?",
    "What is the fee for passport renewal?",
    "Tell me the stock price of Infosys today.",
]


def eval_language_detection() -> dict[str, Any]:
    lang_ok = 0
    mix_ok = 0
    details: list[dict[str, Any]] = []
    for text, exp_lang, exp_mix in LANG_TEST_CASES:
        res = detect_language_detailed(text, selected_lang="auto")
        l_match = res.language == exp_lang
        m_match = res.code_mixed == exp_mix
        if l_match:
            lang_ok += 1
        if m_match:
            mix_ok += 1
        details.append(
            {
                "text": text,
                "expected_lang": exp_lang,
                "got_lang": res.language,
                "expected_mix": exp_mix,
                "got_mix": res.code_mixed,
                "ok": l_match and m_match,
            }
        )
    n = len(LANG_TEST_CASES)
    return {
        "total": n,
        "language_accuracy": round(lang_ok / n, 3),
        "codemix_accuracy": round(mix_ok / n, 3),
        "failures": [d for d in details if not d["ok"]],
    }


def eval_retrieval_and_grounding(rag: RAGPipeline) -> dict[str, Any]:
    recalls: list[float] = []
    mrrs: list[float] = []
    lat_ms: list[float] = []
    for query, keyword in RETRIEVAL_CASES:
        t0 = time.perf_counter()
        hits = rag.retrieve(query, top_k=5)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        rank = None
        for i, h in enumerate(hits, start=1):
            if keyword in str(h.get("document_name", "")).lower():
                rank = i
                break
        recalls.append(1.0 if rank is not None else 0.0)
        mrrs.append((1.0 / rank) if rank is not None else 0.0)

    # Out-of-KB refusal precision
    refused = 0
    for q in OUT_OF_KB_CASES:
        res = rag.answer_question(q, selected_language="en")
        if not res["grounded"]:
            refused += 1

    return {
        "backend": rag.store.backend_name,
        "recall_at_5": round(statistics.mean(recalls), 3),
        "mrr_at_5": round(statistics.mean(mrrs), 3),
        "avg_latency_ms": round(statistics.mean(lat_ms), 2),
        "out_of_kb_refusal_rate": round(refused / len(OUT_OF_KB_CASES), 3),
    }


def eval_vad() -> dict[str, Any]:
    sr = 16000
    silence = np.zeros(sr * 2, dtype=np.float32)
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2 * math.pi * 440.0 * t)
    s_res = detect_speech_segments(silence, sr)
    t_res = detect_speech_segments(tone, sr)
    return {
        "provider": get_vad_status(),
        "silence_rejected": not s_res["has_speech"],
        "tone_backend": t_res["backend"],
    }


def eval_tts_licenses() -> dict[str, Any]:
    voices = list_installed_voices()
    nc_leaked = [v for v in voices if v.get("piper_voice") in _NONCOMMERCIAL_VOICES]
    return {
        "provider": get_tts_status(),
        "voices_configured": len(voices),
        "voices_installed": sum(1 for v in voices if v["installed"]),
        "noncommercial_default_leaks": len(nc_leaked),
    }


def eval_llm_grounding(rag: RAGPipeline) -> dict[str, Any]:
    chunks = rag.retrieve("What is the PM-KISAN annual amount and installment?", top_k=3)
    t0 = time.perf_counter()
    answer, provider = generate_grounded_answer(
        question="How much money is given per year under PM-KISAN?",
        chunks=chunks,
        history=[],
        reply_lang="en",
        is_hinglish=False,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    fidelity = verify_answer_grounding(answer, chunks)
    return {
        "active_llm": get_active_llm_name(),
        "provider_used": provider,
        "latency_ms": elapsed_ms,
        "numbers_supported": fidelity["numbers_supported"],
        "unsupported_numbers": fidelity["unsupported_numbers"],
        "answer_preview": answer[:220],
    }


def main() -> None:
    rag = RAGPipeline()
    pg_ok, pg_detail = check_pgvector_available()
    report = {
        "memory": get_memory_snapshot(),
        "components": {
            "ollama": get_ollama_status(),
            "stt": get_stt_status(),
            "vad": get_vad_status(),
            "tts": get_tts_status(),
            "embeddings": get_embedding_status(),
            "pgvector": {"available": pg_ok, "detail": pg_detail},
            "ocr": get_ocr_status(),
        },
        "language_detection": eval_language_detection(),
        "retrieval_and_grounding": eval_retrieval_and_grounding(rag),
        "vad": eval_vad(),
        "tts_licenses": eval_tts_licenses(),
        "llm_grounding": eval_llm_grounding(rag),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
