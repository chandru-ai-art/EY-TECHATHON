"""Regression tests for bugs identified during full QA & security audit."""

from __future__ import annotations

import gc
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.config import settings
from app.journey.audit import JourneyAuditStore
from app.journey.case_file import CaseFileStore
from app.journey.state import JourneyStateStore
from app.main import app


class QARegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="nami_reg_")
        self._tmp = Path(self._td.name)
        self._orig = {
            "data_dir": settings.data_dir,
            "knowledge_base_dir": settings.knowledge_base_dir,
            "admin_token": settings.admin_token,
            "llm_provider": settings.llm_provider,
        }
        settings.data_dir = self._tmp / "data"
        settings.knowledge_base_dir = self._tmp / "kb"
        settings.admin_token = "reg-admin-token"
        settings.llm_provider = "local_extractive"
        settings.ensure_directories()

    def tearDown(self) -> None:
        for k, v in self._orig.items():
            setattr(settings, k, v)
        self._td.cleanup()

    def test_admin_delete_clears_approved_store_and_metadata(self) -> None:
        headers = {"X-Admin-Token": "reg-admin-token"}
        with TestClient(app) as client:
            up = client.post(
                "/api/admin/documents/upload",
                headers=headers,
                files={"file": ("temp_scheme.txt", b"Official temp scheme grants Rs. 7777 subsidy grant.", "text/plain")},
            )
            self.assertEqual(up.status_code, 200)
            doc_id = up.json()["document_id"]

            appr = client.patch(
                f"/api/admin/documents/{doc_id}/approval",
                headers=headers,
                json={"approval_status": "APPROVED", "approval_authority": "QA", "version": "1.0"},
            )
            self.assertEqual(appr.status_code, 200)
            self.assertEqual(appr.json()["approved_documents_indexed"], 1)

            before = client.post(
                "/api/chat",
                json={"question": "What is the official temp scheme subsidy grant?", "language": "en"},
            )
            self.assertEqual(before.status_code, 200)
            self.assertIn("7777", before.json()["answer"])

            deleted = client.delete("/api/admin/documents/uploads/temp_scheme.txt", headers=headers)
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(deleted.json()["approved_documents_indexed"], 0)
            self.assertEqual(deleted.json()["approved_chunks_indexed"], 0)

            after = client.post(
                "/api/chat",
                json={"question": "What is the official temp scheme subsidy grant?", "language": "en"},
            )
            self.assertEqual(after.status_code, 200)
            self.assertNotIn("7777", after.json()["answer"])

    def test_security_headers_present_on_api_responses(self) -> None:
        with TestClient(app) as client:
            resp = client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(resp.headers.get("x-frame-options"), "DENY")
        self.assertEqual(resp.headers.get("referrer-policy"), "same-origin")

    def test_journey_sqlite_stores_close_connections_cleanly(self) -> None:
        db_file = self._tmp / "journey.db"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            audit = JourneyAuditStore(db_path=db_file)
            audit.record_event(
                session_id="s1",
                owner_id="o1",
                event_type="QUESTION_ASKED",
                source_layer="none",
            )
            self.assertEqual(len(audit.list_events("s1", owner_id="o1")), 1)

            states = JourneyStateStore(db_path=db_file)
            st = states.get_or_create("s1", owner_id="o1")
            states.save(st, owner_id="o1")
            self.assertIsNotNone(states.get("s1", owner_id="o1"))

            cases = CaseFileStore(db_path=db_file)
            self.assertIsNone(cases.get_latest("s1", owner_id="o1"))
            gc.collect()

        res_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(len(res_warnings), 0, f"Unexpected ResourceWarnings: {[str(w.message) for w in res_warnings]}")

    def test_stt_corrupt_audio_returns_400_and_wav_passes_pcm_array(self) -> None:
        import io
        import math
        import struct
        import wave
        from unittest.mock import MagicMock, patch

        import numpy as np

        from app.speech.stt import transcribe_audio_bytes

        with TestClient(app) as client:
            r_bad = client.post(
                "/api/stt",
                files={"audio": ("corrupt.wav", b"NOT_A_VALID_WAV_HEADER_123456", "audio/wav")},
                data={"language": "en"},
            )
        self.assertEqual(r_bad.status_code, 400)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            raw = b"".join(
                struct.pack("<h", int(0.4 * math.sin(2 * math.pi * 440 * i / 16000) * 32767))
                for i in range(16000)
            )
            wf.writeframes(raw)

        fake_model = MagicMock()
        seg = MagicMock()
        seg.text = "hello world"
        info = MagicMock()
        info.language = "en"
        info.language_probability = 0.99
        fake_model.transcribe.return_value = ([seg], info)

        orig_vad = settings.vad_enabled
        try:
            settings.vad_enabled = False
            with patch("app.speech.stt._get_faster_whisper", return_value=fake_model):
                res = transcribe_audio_bytes(buf.getvalue(), filename="test.wav", language="en")
        finally:
            settings.vad_enabled = orig_vad

        self.assertEqual(res["text"], "hello world")
        arg0 = fake_model.transcribe.call_args.args[0]
        self.assertIsInstance(arg0, np.ndarray)
        self.assertEqual(arg0.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
