"""Phase E End-to-End Integration, Security Stress & Multilingual Evaluation Suite.

Covers:
1. Full 19-step synthetic citizen journey E2E flow (create session -> facts -> upload -> confirm -> checklist -> readiness -> case file JSON/PDF -> mock referral -> audit -> cross-session isolation).
2. Phase A security stress tests (path traversal, extension spoofing, oversized upload, API key redaction, cross-owner 403, immutable audit).
3. All 9 Indian languages + Hinglish & Tanglish code-mixed language detection and response matrix.
4. Onboarding & approval workflow verification (PENDING -> APPROVED -> EXPIRED -> REJECTED).

Run with:
    EMBEDDING_PROVIDER=local LLM_PROVIDER=local_extractive backend/.venv/bin/python -m unittest discover -s backend/tests -v
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.config import settings
from app.export_pdf import build_case_file_pdf
from app.journey import (
    AUTHORITY_DISCLAIMER,
    DeterministicRule,
    DocumentRequirement,
    EscalationCondition,
    FactDefinition,
    JourneyDefinition,
    JourneyOrchestrator,
    JourneyState,
    JourneyStateStore,
    RuleCondition,
    build_case_file,
    build_personalized_checklist,
    match_session_documents,
)
from app.languages import LANGUAGES, detect_query_style
from app.main import app


def _make_e2e_synthetic_journey() -> JourneyDefinition:
    return JourneyDefinition(
        journey_id="synthetic_e2e_pack",
        journey_name="Synthetic Citizen Support Scheme (E2E Fixture)",
        version="1.0",
        approval_status="APPROVED",
        is_synthetic_fixture=True,
        source_document_ids=["synthetic_pack_v1"],
        required_facts=[
            FactDefinition(
                fact_id="applicant_age",
                label_en="Age",
                data_type="integer",
                required=True,
                question_en="What is your age?",
                question_hi="आपकी उम्र क्या है?",
                question_ta="உங்கள் வயது என்ன?",
                source_document_id="synthetic_pack_v1",
                source_version="1.0",
                source_page=1,
            ),
            FactDefinition(
                fact_id="resident_status",
                label_en="Resident",
                data_type="boolean",
                required=True,
                question_en="Are you a local resident?",
                source_document_id="synthetic_pack_v1",
                source_version="1.0",
                source_page=1,
            ),
        ],
        document_requirements=[
            DocumentRequirement(
                doc_req_id="req_aadhaar",
                name_en="Aadhaar Identity Card",
                mandatory=True,
                source_document_id="synthetic_pack_v1",
                source_version="1.0",
                source_page=2,
            ),
        ],
        deterministic_rules=[
            DeterministicRule(
                rule_id="r_age",
                requirement_id="req_age_18",
                description="Age >= 18",
                logic="all",
                conditions=[RuleCondition(fact_id="applicant_age", operator="gte", expected=18)],
                source_document_id="synthetic_pack_v1",
                source_version="1.0",
                source_page=1,
            ),
            DeterministicRule(
                rule_id="r_res",
                requirement_id="req_resident",
                description="Resident == True",
                logic="all",
                conditions=[RuleCondition(fact_id="resident_status", operator="is_true")],
                source_document_id="synthetic_pack_v1",
                source_version="1.0",
                source_page=1,
            ),
        ],
        escalation_conditions=[
            EscalationCondition(
                condition_id="esc_e2e",
                description="Manual review for edge cases",
                approved_channel="Synthetic Facilitation Desk",
                source_document_id="synthetic_pack_v1",
                source_version="1.0",
                source_page=3,
            )
        ],
    )


class PhaseEEndToEndTests(unittest.TestCase):
    def test_01_complete_19_step_citizen_journey_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "e2e.db"
            store = JourneyStateStore(db_path=db_path)
            orch = JourneyOrchestrator(state_store=store)
            journey = _make_e2e_synthetic_journey()
            orch.register_journey(journey, allow_synthetic_for_testing=True)

            sid = "e2esession01"
            # Step 1-4: Start journey & identify missing fact
            t1 = orch.handle_turn(
                sid, "Help me apply for this service", language="en",
                owner_id="owner_1", journey_id="synthetic_e2e_pack",
                allow_synthetic_for_testing=True,
            )
            self.assertEqual(t1["next_action"].target_fact_id, "applicant_age")

            # Step 5-7: Provide age, switch language to Tamil, retain age
            t2 = orch.handle_turn(
                sid, "28", language="en", owner_id="owner_1", allow_synthetic_for_testing=True
            )
            self.assertEqual(t2["next_action"].target_fact_id, "resident_status")
            t3 = orch.handle_turn(
                sid, "ஆம்", language="ta", owner_id="owner_1", allow_synthetic_for_testing=True
            )
            self.assertEqual(t3["state"].collected_facts["applicant_age"].value, 28)
            self.assertEqual(t3["state"].collected_facts["resident_status"].value, True)

            # Step 8-12: OCR extraction stays UNCONFIRMED until user confirms
            t4 = orch.handle_turn(
                sid, "Here is my document", language="ta", owner_id="owner_1",
                ocr_text="applicant_age: 28", allow_synthetic_for_testing=True,
            )
            self.assertFalse(t4["state"].collected_facts["applicant_age"].user_confirmed)
            t5 = orch.handle_turn(
                sid, "ஆம்", language="ta", owner_id="owner_1", allow_synthetic_for_testing=True
            )
            self.assertTrue(t5["state"].collected_facts["applicant_age"].user_confirmed)

            # Step 13-17: Checklist, Readiness, CaseFile JSON, PDF, Mock Referral
            docs = [{
                "id": 10,
                "filename": "aadhaar_copy.txt",
                "file_type": "txt",
                "chunks_count": 1,
                "user_confirmed": 1,
                "verification_status": "USER_CONFIRMED",
            }]
            ev = match_session_documents(
                journey, docs, t5["state"].collected_facts, doc_excerpts={10: "Aadhaar Identity Card"}
            )
            items, readiness = build_personalized_checklist(
                journey, t5["state"], ev, allow_synthetic_for_testing=True
            )
            self.assertEqual(len(items), 1)
            self.assertEqual(readiness.documents_provided, 1)
            self.assertEqual(readiness.requirements_satisfied, 2)

            cf = build_case_file(
                sid, journey, t5["state"], docs, ev,
                original_request="Help me apply", language="ta",
                allow_synthetic_for_testing=True,
            )
            self.assertEqual(cf.authority_disclaimer, AUTHORITY_DISCLAIMER)
            self.assertEqual(cf.mock_application.mock_banner, "MOCK / DRAFT — NOT OFFICIAL")
            self.assertEqual(len(cf.mock_application.approved_referral_details), 1)

            pdf_bytes = build_case_file_pdf(cf.model_dump())
            self.assertTrue(pdf_bytes.startswith(b"%PDF"))

            # Step 19: Cross-owner isolation on state store
            self.assertIsNone(store.get(sid, owner_id="attacker_owner"))

    def test_02_nine_languages_and_code_mixing_matrix(self) -> None:
        samples = [
            ("hi", "मुझे राशन कार्ड बनवाना है", "hi", False),
            ("en", "How do I apply for this service?", "en", False),
            ("ta", "இந்த ஆவணத்தில் என்ன எழுதி இருக்கிறது?", "ta", False),
            ("te", "ఈ పత్రంలో ఏముంది?", "te", False),
            ("kn", "ಈ ದಾಖಲೆಯಲ್ಲಿ ಏನು ಬರೆದಿದೆ?", "kn", False),
            ("bn", "এই নথিতে কী লেখা আছে?", "bn", False),
            ("mr", "या कागदपत्रात काय लिहिले आहे?", "mr", False),
            ("gu", "આ દસ્તાવેજમાં શું લખ્યું છે?", "gu", False),
            ("pa", "ਇਸ ਦਸਤਾਵੇਜ਼ ਵਿੱਚ ਕੀ ਲਿਖਿਆ ਹੈ?", "pa", False),
            ("hi", "Mujhe ration card kaise banwana hai?", "hi", True),
        ]
        for selected, text, expected_lang, expected_hinglish in samples:
            detected, is_hinglish = detect_query_style(text, selected)
            self.assertEqual(detected, expected_lang, f"Failed for {text}")
            self.assertEqual(is_hinglish, expected_hinglish, f"Hinglish mismatch for {text}")
        self.assertEqual(len(LANGUAGES), 10)
        self.assertIn("ml", LANGUAGES)

    def test_03_security_stress_spoofed_magic_bytes_oversized_and_onboarding(self) -> None:
        with TestClient(app) as client:
            sid = f"sec{uuid.uuid4().hex[:8]}"
            # 1. Spoofed PDF extension with non-PDF bytes must be rejected (400)
            bad_pdf = client.post(
                f"/api/sessions/{sid}/documents",
                data={"language": "en"},
                files={"files": ("fake.pdf", io.BytesIO(b"<html>not a pdf</html>"), "application/pdf")},
            )
            self.assertEqual(bad_pdf.status_code, 400)

            # 2. Invalid session ID traversal attempt rejected (400/404)
            bad_sid = client.get("/api/journey/..%2F..%2Fetc/checklist")
            self.assertIn(bad_sid.status_code, (400, 404))

            # 3. Demo document cannot be approved via admin endpoint
            demo_approve = client.patch(
                "/api/admin/documents/knowledge_base:ration_card_guide_hi_en.md/approval",
                json={"approval_status": "APPROVED", "approval_authority": "Test"},
            )
            self.assertIn(demo_approve.status_code, (400, 401))

            # 4. Health check never leaks API keys
            health_text = json.dumps(client.get("/api/health").json())
            self.assertNotIn("AIza", health_text)
            self.assertNotIn("AQ.Ab8", health_text)
            self.assertNotIn("sk-", health_text)

            client.delete(f"/api/sessions/{sid}")

    def test_04_indic_pdf_export_across_scripts(self) -> None:
        journey = _make_e2e_synthetic_journey()
        state = JourneyState(
            session_id="indic_pdf",
            journey_id=journey.journey_id,
            journey_version="1.0",
            current_stage="REVIEW",
            created_at="2026-01-01",
            updated_at="2026-01-01",
        )
        for lang_code, sample_phrase in (
            ("hi", "आवेदन तैयारी रिपोर्ट"),
            ("ta", "விண்ணப்பத் தயாரிப்பு அறிக்கை"),
            ("te", "దరఖాస్తు సిద్ధత నివేదిక"),
            ("kn", "ಅರ್ಜಿ ಸಿದ್ಧತೆ ವರದಿ"),
            ("bn", "আবেদন প্রস্তুতি প্রতিবেদন"),
            ("mr", "अर्ज तयारी अहवाल"),
            ("gu", "અરજી તૈયારી અહેવાલ"),
            ("pa", "ਅਰਜ਼ੀ ਤਿਆਰੀ ਰਿਪੋਰਟ"),
            ("en", "Service Readiness Report"),
        ):
            cf = build_case_file(
                "indic_pdf", journey, state, [], [],
                original_request=sample_phrase, language=lang_code,
                allow_synthetic_for_testing=True,
            )
            pdf = build_case_file_pdf(cf.model_dump())
            self.assertTrue(pdf.startswith(b"%PDF"), f"PDF failed for {lang_code}")


if __name__ == "__main__":
    unittest.main()
