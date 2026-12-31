"""Tests for Phase 1–13 local open-source assistant upgrades."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.language_detect import detect_language_detailed
from app.main import app
from app.rag.document_loader import DocumentChunk
from app.rag.llm import (
    _is_degenerate_llm_output,
    classify_answer_source,
    compute_evidence_state,
)
from app.rag.vector_store import HybridVectorStore
from app.speech.tts import _NONCOMMERCIAL_VOICES, list_installed_voices
from app.speech.vad import detect_speech_segments


class LocalAssistantUpgradeTests(unittest.TestCase):
    def test_vector_dimension_validation_backup_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            store = HybridVectorStore(store_dir=p)
            store.build_index(
                [
                    DocumentChunk(
                        chunk_id="c1",
                        document_name="doc1.txt",
                        source_folder="test",
                        page=1,
                        section="Intro",
                        text="Ration card provides subsidized food grain under NFSA.",
                    )
                ]
            )
            h1 = store.get_index_health()
            self.assertTrue(h1["consistent"])
            self.assertEqual(h1["stored_dimension"], 384)

            # Corrupt meta.json dimension to 1024 -> reload must REJECT incompatible vectors
            meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
            meta["dimension"] = 1024
            (p / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

            reloaded = HybridVectorStore(store_dir=p)
            self.assertIsNotNone(reloaded.dimension_mismatch)
            self.assertEqual(reloaded.dimension_mismatch["reason"], "dimension_mismatch")

            # Rebuild creates versioned backup and restores consistency
            reloaded.build_index(
                [
                    DocumentChunk(
                        chunk_id="c2",
                        document_name="doc2.txt",
                        source_folder="test",
                        page=1,
                        section="PM-KISAN",
                        text="PM-KISAN transfers Rs. 6000 per year.",
                    )
                ]
            )
            h2 = reloaded.get_index_health()
            self.assertTrue(h2["consistent"])
            self.assertEqual(len(h2["backups"]), 1)

            # Query vector dimension mismatch raises ValueError instead of silent disable
            reloaded.vectors = np.zeros((1, 1024), dtype=np.float32)
            with self.assertRaises(ValueError):
                reloaded.search("PM-KISAN")

    def test_silero_vad_v6_rejects_silence_noise_and_sine(self) -> None:
        sr = 16000
        silence = np.zeros(sr * 2, dtype=np.float32)
        noise = np.random.RandomState(42).normal(0, 0.002, sr * 2).astype(np.float32)
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        tone = 0.25 * np.sin(2 * math.pi * 440.0 * t)
        for sample in (silence, noise, tone):
            res = detect_speech_segments(sample, sr)
            self.assertFalse(res["has_speech"])
            self.assertIn(res["backend"], ("silero-vad-onnx", "rms-energy-fallback"))

    def test_multilingual_malayalam_manglish_and_tanglish(self) -> None:
        cases = [
            ("Hello, how are you?", "en", False),
            ("வணக்கம், எப்படி இருக்கீங்க?", "ta", False),
            ("Indha application eppadi apply panradhu?", "ta", True),
            ("എനിക്ക് റേഷൻ കാർഡ് എങ്ങനെ അപേക്ഷിക്കാം?", "ml", False),
            ("Enikku ration card engane kittum?", "ml", True),
            ("Mujhe ration card kaise banwana hai?", "hi", True),
        ]
        for text, exp_lang, exp_mix in cases:
            det = detect_language_detailed(text, selected_lang="auto")
            self.assertEqual(det.language, exp_lang, f"Failed lang on: {text}")
            self.assertEqual(det.code_mixed, exp_mix, f"Failed code_mix on: {text}")

    def test_four_evidence_states_and_answer_source(self) -> None:
        self.assertEqual(classify_answer_source("ollama:qwen3:1.7b"), "llm")
        self.assertEqual(classify_answer_source("local-grounded-extractive"), "extractive_fallback")
        self.assertEqual(classify_answer_source("policy-guardrail"), "policy_guardrail")
        self.assertEqual(classify_answer_source("general:local-unavailable"), "unavailable")

        self.assertEqual(
            compute_evidence_state(grounded=False, grounding_layer="unavailable", sources=[]),
            "NOT_FOUND",
        )
        self.assertEqual(
            compute_evidence_state(grounded=True, grounding_layer="approved_pack", sources=[{"score": 0.65}]),
            "VERIFIED",
        )
        self.assertEqual(
            compute_evidence_state(grounded=True, grounding_layer="citizen_upload", sources=[{"score": 0.28}]),
            "PARTIALLY_SUPPORTED",
        )
        self.assertEqual(
            compute_evidence_state(
                grounded=True,
                grounding_layer="citizen_upload",
                sources=[{"score": 0.70}],
                answer_text="There are conflicting sources showing both sides.",
            ),
            "CONFLICTING_SOURCES",
        )
        self.assertTrue(_is_degenerate_llm_output("SOURCES: [SOURCE 1] x"))
        self.assertTrue(_is_degenerate_llm_output("Answer: /no_refusal."))

    def test_ocr_unicode_chillu_and_zwnj_normalization(self) -> None:
        from app.document_intelligence.ocr_engine import _normalize_ocr_text

        # Legacy Malayalam ZWJ chillu + stray ZWNJ emitted by Tesseract 5.5
        raw_ml = "റേഷന്\u200d കാര്\u200dഡ്\u200c അപേക്ഷ"
        self.assertEqual(_normalize_ocr_text(raw_ml), "റേഷൻ കാർഡ് അപേക്ഷ")
        # Stray Tamil ZWNJ after pulli
        raw_ta = "ரேஷன்\u200c கார்டு விண்ணப்பம்\u200c"
        self.assertEqual(_normalize_ocr_text(raw_ta), "ரேஷன் கார்டு விண்ணப்பம்")

    def test_tts_excludes_noncommercial_voices_by_default(self) -> None:
        voices = list_installed_voices()
        codes = {v["language"] for v in voices}
        self.assertIn("ml", codes)
        self.assertIn("ta", codes)
        self.assertIn("en", codes)
        for v in voices:
            self.assertNotIn(v["piper_voice"], _NONCOMMERCIAL_VOICES)

    def test_memory_crud_consent_isolation_delete_all_and_sse_stream(self) -> None:
        with TestClient(app) as client_a, TestClient(app) as client_b:
            # Consent gate
            denied = client_a.post(
                "/api/memory", json={"key": "name", "value": "Anand", "consent": False}
            )
            self.assertEqual(denied.status_code, 400)

            # Save + list + edit
            created = client_a.post(
                "/api/memory", json={"key": "preferred_tone", "value": "simple", "consent": True}
            )
            self.assertEqual(created.status_code, 200)
            mid = created.json()["id"]

            list_a = client_a.get("/api/memory").json()
            self.assertEqual(len(list_a), 1)

            # Cross-user isolation: client_b cannot see, edit, or delete client_a's memory
            self.assertEqual(client_b.get("/api/memory").json(), [])
            self.assertIn(
                client_b.patch(f"/api/memory/{mid}", json={"value": "hack"}).status_code, (403, 404)
            )
            self.assertIn(client_b.delete(f"/api/memory/{mid}").status_code, (403, 404))

            patched = client_a.patch(f"/api/memory/{mid}", json={"value": "very_simple"})
            self.assertEqual(patched.status_code, 200)
            self.assertEqual(patched.json()["value"], "very_simple")

            # SSE streaming endpoint emits meta -> token -> done
            with client_a.stream(
                "POST",
                "/api/chat/stream",
                json={"question": "What is an algorithm?", "language": "auto"},
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                body = "".join(resp.iter_text())
            self.assertIn('"type": "meta"', body)
            self.assertIn('"type": "token"', body)
            self.assertIn('"type": "done"', body)
            self.assertIn('"evidence_state":', body)
            self.assertIn('"answer_source":', body)

            # Delete all owner data clears sessions + memories
            cleared = client_a.delete("/api/privacy/data")
            self.assertEqual(cleared.status_code, 200)
            self.assertGreaterEqual(cleared.json()["memories_deleted"], 1)
            self.assertGreaterEqual(cleared.json()["sessions_deleted"], 1)
            self.assertEqual(client_a.get("/api/memory").json(), [])


if __name__ == "__main__":
    unittest.main()
