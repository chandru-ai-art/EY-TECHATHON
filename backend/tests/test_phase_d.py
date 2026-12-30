"""Phase D Regression Tests: Checklist, Evidence Matching, Case File, Referral, PDF & Audit.

Run with:
    backend/.venv/bin/python -m unittest discover -s backend/tests -v
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.config import settings
from app.db import SessionStore
from app.export_pdf import build_case_file_pdf
from app.journey import (
    AUTHORITY_DISCLAIMER,
    DocumentRequirement,
    EvaluatedRequirement,
    ExtractedFact,
    FactDefinition,
    JourneyAuditStore,
    JourneyDefinition,
    JourneyState,
    build_case_file,
    build_personalized_checklist,
    match_session_documents,
)
from app.main import app


def _make_synthetic_journey(include_referral: bool = True) -> JourneyDefinition:
    from app.journey import EscalationCondition

    return JourneyDefinition(
        journey_id="synthetic_phase_d",
        journey_name="Synthetic Readiness Service (Test Fixture)",
        version="2.0",
        approval_status="APPROVED",
        is_synthetic_fixture=True,
        source_document_ids=["approved_fixture_v2"],
        required_facts=[
            FactDefinition(
                fact_id="applicant_age",
                label_en="Age",
                data_type="integer",
                required=True,
                question_en="What is your age?",
                source_document_id="approved_fixture_v2",
                source_version="2.0",
                source_page=1,
            ),
            FactDefinition(
                fact_id="is_student",
                label_en="Student Status",
                data_type="boolean",
                required=False,
                question_en="Are you currently a student?",
                source_document_id="approved_fixture_v2",
                source_version="2.0",
                source_page=2,
            ),
        ],
        document_requirements=[
            DocumentRequirement(
                doc_req_id="req_aadhaar",
                name_en="Aadhaar Identity Card",
                mandatory=True,
                source_document_id="approved_fixture_v2",
                source_version="2.0",
                source_page=1,
            ),
            DocumentRequirement(
                doc_req_id="req_optional_photo",
                name_en="Passport Photograph",
                mandatory=False,
                source_document_id="approved_fixture_v2",
                source_version="2.0",
                source_page=2,
            ),
            DocumentRequirement(
                doc_req_id="req_student_id",
                name_en="Student Enrollment Proof",
                mandatory=True,
                conditional_fact_id="is_student",
                conditional_expected=True,
                source_document_id="approved_fixture_v2",
                source_version="2.0",
                source_page=3,
            ),
        ],
        escalation_conditions=(
            [
                EscalationCondition(
                    condition_id="esc_ref",
                    description="Verify special exemption",
                    approved_channel="Synthetic Regional Counter",
                    source_document_id="approved_fixture_v2",
                    source_version="2.0",
                    source_page=4,
                )
            ]
            if include_referral
            else []
        ),
    )


class PhaseDUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "phase_d_test.db"
        self.db = SessionStore(db_path=self.db_path)
        self.audit = JourneyAuditStore(db_path=self.db_path)
        self.journey = _make_synthetic_journey(include_referral=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_checklist_required_optional_conditional_unknown(self) -> None:
        state = JourneyState(
            session_id="s1",
            journey_id=self.journey.journey_id,
            journey_version="2.0",
            current_stage="FACT_COLLECTION",
            collected_facts={
                "applicant_age": ExtractedFact(
                    fact_id="applicant_age",
                    value=25,
                    data_type="integer",
                    collection_status="CONFIRMED",
                    user_confirmed=True,
                    last_updated="2026-01-01",
                )
            },
            created_at="2026-01-01",
            updated_at="2026-01-01",
        )
        items, readiness = build_personalized_checklist(
            self.journey, state, [], allow_synthetic_for_testing=True
        )
        by_req = {i.requirement_id: i for i in items}
        self.assertEqual(by_req["req_aadhaar"].requirement_status, "REQUIRED")
        self.assertEqual(by_req["req_aadhaar"].evidence_status, "NOT_PROVIDED")
        self.assertEqual(by_req["req_aadhaar"].source_document_id, "approved_fixture_v2")
        self.assertEqual(by_req["req_aadhaar"].source_page, 1)
        self.assertEqual(by_req["req_optional_photo"].requirement_status, "OPTIONAL")
        # Conditional requirement stays UNKNOWN when condition fact is missing
        self.assertEqual(by_req["req_student_id"].requirement_status, "UNKNOWN")
        self.assertEqual(readiness.documents_missing, 1)

    def test_02_uploaded_and_ocr_docs_not_auto_verified(self) -> None:
        docs = [
            {
                "id": 1,
                "filename": "aadhaar_scan.png",
                "file_type": "png",
                "chunks_count": 1,
                "user_confirmed": 0,
                "verification_status": "UPLOADED",
            }
        ]
        matches = match_session_documents(
            self.journey,
            docs,
            collected_facts={},
            doc_excerpts={1: "Aadhaar Card Name: Priya Age: 25"},
        )
        self.assertEqual(len(matches), 1)
        self.assertFalse(matches[0].user_confirmed)
        self.assertEqual(matches[0].evidence_status, "OCR_EXTRACTED")

    def test_03_mismatch_triggers_review(self) -> None:
        docs = [
            {
                "id": 2,
                "filename": "aadhaar_card.txt",
                "file_type": "txt",
                "chunks_count": 1,
                "user_confirmed": 1,
                "verification_status": "UPLOADED",
            }
        ]
        facts = {
            "applicant_age": ExtractedFact(
                fact_id="applicant_age",
                value=30,
                data_type="integer",
                collection_status="CONFIRMED",
                user_confirmed=True,
                last_updated="2026-01-01",
            )
        }
        matches = match_session_documents(
            self.journey, docs, facts, doc_excerpts={2: "Aadhaar Age: 55"}
        )
        self.assertEqual(matches[0].evidence_status, "MISMATCH")
        self.assertIsNotNone(matches[0].mismatch_reason)

    def test_04_missing_approved_sources_no_fabricated_requirements(self) -> None:
        items, readiness = build_personalized_checklist(None, None, [])
        self.assertEqual(items, [])
        self.assertFalse(readiness.journey_available)

        cf = build_case_file("s_unavail", None, None, [], [], language="en")
        self.assertEqual(cf.case_status, "UNAVAILABLE")
        self.assertIn(AUTHORITY_DISCLAIMER, cf.authority_disclaimer)
        self.assertEqual(cf.mock_application.approved_referral_details, [])

    def test_05_referral_omitted_when_unsupported_and_indic_pdf_generated(self) -> None:
        no_ref_journey = _make_synthetic_journey(include_referral=False)
        state = JourneyState(
            session_id="s_pdf",
            journey_id=no_ref_journey.journey_id,
            journey_version="2.0",
            current_stage="REVIEW",
            evaluated_requirements=[
                EvaluatedRequirement(
                    requirement_id="req_1",
                    evaluated_status="SATISFIED",
                    relevant_fact_ids=["applicant_age"],
                    rule_id="r1",
                    source_document_id="approved_fixture_v2",
                    source_version="2.0",
                    source_page=1,
                    explanation="Age satisfied",
                )
            ],
            created_at="2026-01-01",
            updated_at="2026-01-01",
        )
        cf = build_case_file(
            "s_pdf",
            no_ref_journey,
            state,
            [],
            [],
            original_request="தமிழ் மற்றும் हिंदी சோதனை",
            language="ta",
            allow_synthetic_for_testing=True,
        )
        self.assertEqual(cf.mock_application.mock_banner, "MOCK / DRAFT — NOT OFFICIAL")
        self.assertEqual(cf.mock_application.approved_referral_details, [])
        self.assertIn("No approved referral contact", cf.mock_application.referral_disclosure)

        pdf_bytes = build_case_file_pdf(cf.model_dump())
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 1200)

    def test_06_audit_events_recorded_and_immutable_api(self) -> None:
        self.audit.record_event(
            session_id="aud_1",
            owner_id="owner_x",
            event_type="DOCUMENT_UPLOADED",
            source_layer="citizen_upload",
            source_ids=["session:aud_1:doc.txt"],
            new_status="UPLOADED",
        )
        events = self.audit.list_events("aud_1", owner_id="owner_x")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_type, "DOCUMENT_UPLOADED")
        # Cross-owner isolation on audit store
        self.assertEqual(self.audit.list_events("aud_1", owner_id="other_owner"), [])


class PhaseDApiSecurityTests(unittest.TestCase):
    def test_07_ownership_isolation_export_and_confirm_and_unsafe_filename(self) -> None:
        with TestClient(app) as client_a, TestClient(app) as client_b:
            sid = "phasedtest01"
            # Owner A uploads a file
            up = client_a.post(
                f"/api/sessions/{sid}/documents",
                data={"language": "en"},
                files={"files": ("../etc/passwd.txt", io.BytesIO(b"Aadhaar details for test"), "text/plain")},
            )
            self.assertEqual(up.status_code, 200)
            # Unsafe path traversal characters were sanitized out
            uploaded_name = up.json()["uploaded"][0]["filename"]
            self.assertNotIn("/", uploaded_name)
            self.assertNotIn("..", uploaded_name)
            doc_id = up.json()["uploaded"][0]["id"]

            # Owner B CANNOT access checklist, case-file, PDF export, audit, or confirm
            self.assertEqual(client_b.get(f"/api/journey/{sid}/checklist").status_code, 403)
            self.assertEqual(client_b.get(f"/api/journey/{sid}/case-file/export.pdf").status_code, 403)
            self.assertEqual(client_b.get(f"/api/journey/{sid}/case-file/export.json").status_code, 403)
            self.assertEqual(client_b.get(f"/api/journey/{sid}/audit").status_code, 403)
            self.assertEqual(
                client_b.post(
                    f"/api/journey/{sid}/documents/{doc_id}/confirm",
                    json={"confirmed": True},
                ).status_code,
                403,
            )

            # Owner A can confirm document, export JSON, export PDF, and inspect audit
            conf = client_a.post(
                f"/api/journey/{sid}/documents/{doc_id}/confirm",
                json={"confirmed": True},
            )
            self.assertEqual(conf.status_code, 200)
            self.assertEqual(conf.json()["document"]["verification_status"], "USER_CONFIRMED")

            exp_json = client_a.get(f"/api/journey/{sid}/case-file/export.json")
            self.assertEqual(exp_json.status_code, 200)
            parsed = json.loads(exp_json.text)
            self.assertEqual(parsed["authority_disclaimer"], AUTHORITY_DISCLAIMER)

            exp_pdf = client_a.get(f"/api/journey/{sid}/case-file/export.pdf")
            self.assertEqual(exp_pdf.status_code, 200)
            self.assertTrue(exp_pdf.content.startswith(b"%PDF"))

            aud = client_a.get(f"/api/journey/{sid}/audit")
            self.assertEqual(aud.status_code, 200)
            event_types = [e["event_type"] for e in aud.json()]
            self.assertIn("DOCUMENT_UPLOADED", event_types)
            self.assertIn("DOCUMENT_STATUS_CHANGED", event_types)

            # Citizen cannot delete or mutate audit history (no DELETE route exists)
            self.assertIn(
                client_a.delete(f"/api/journey/{sid}/audit").status_code,
                (404, 405),
            )

            # Cleanup test session
            client_a.delete(f"/api/sessions/{sid}")


if __name__ == "__main__":
    unittest.main()
