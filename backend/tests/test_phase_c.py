"""Phase C Regression Tests: Citizen Journey Engine (Synthetic Fixtures ONLY).

Run with:
    backend/.venv/bin/python -m unittest discover -s backend/tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.journey import (
    DeterministicRule,
    EscalationCondition,
    ExtractedFact,
    FactDefinition,
    JourneyDefinition,
    JourneyOrchestrator,
    JourneyStateStore,
    RuleCondition,
    classify_intent,
    evaluate_journey_requirements,
    extract_facts_from_text,
)


def _make_synthetic_journey(approval_status: str = "APPROVED") -> JourneyDefinition:
    """Explicitly synthetic test fixture — NOT a real government service."""
    return JourneyDefinition(
        journey_id="synthetic_service_alpha",
        journey_name="Synthetic Service Alpha (Test Fixture)",
        version="1.0",
        approval_status=approval_status,  # type: ignore[arg-type]
        is_synthetic_fixture=True,
        source_document_ids=["doc_alpha_v1"],
        required_facts=[
            FactDefinition(
                fact_id="applicant_age",
                label_en="Age",
                label_hi="उम्र",
                label_ta="வயது",
                data_type="integer",
                required=True,
                sensitive=False,
                question_en="What is your age?",
                question_hi="आपकी उम्र क्या है?",
                question_ta="உங்கள் வயது என்ன?",
                source_document_id="doc_alpha_v1",
                source_version="1.0",
                source_page=1,
            ),
            FactDefinition(
                fact_id="resident_status",
                label_en="Resident",
                data_type="boolean",
                required=True,
                sensitive=False,
                question_en="Are you a resident of the region?",
                question_hi="क्या आप इस क्षेत्र के निवासी हैं?",
                question_ta="நீங்கள் இந்தப் பகுதியின் குடியிருப்பாளரா?",
                source_document_id="doc_alpha_v1",
                source_version="1.0",
                source_page=2,
            ),
            FactDefinition(
                fact_id="id_number",
                label_en="ID Number",
                data_type="string",
                required=True,
                sensitive=True,
                question_en="What is your reference ID number?",
                source_document_id="doc_alpha_v1",
                source_version="1.0",
                source_page=2,
            ),
        ],
        deterministic_rules=[
            DeterministicRule(
                rule_id="rule_age_min",
                requirement_id="req_min_age",
                description="Synthetic rule: applicant_age >= 18",
                logic="all",
                conditions=[RuleCondition(fact_id="applicant_age", operator="gte", expected=18)],
                source_document_id="doc_alpha_v1",
                source_version="1.0",
                source_page=1,
            ),
            DeterministicRule(
                rule_id="rule_residency",
                requirement_id="req_residency",
                description="Synthetic rule: resident_status must be True",
                logic="all",
                conditions=[RuleCondition(fact_id="resident_status", operator="is_true")],
                source_document_id="doc_alpha_v1",
                source_version="1.0",
                source_page=2,
            ),
            DeterministicRule(
                rule_id="rule_ambiguous_case",
                requirement_id="req_special_case",
                description="Synthetic ambiguous rule requiring official review",
                is_ambiguous_rule=True,
                source_document_id="doc_alpha_v1",
                source_version="1.0",
                source_page=3,
            ),
        ],
        escalation_conditions=[
            EscalationCondition(
                condition_id="esc_1",
                description="Special case requires approved office review",
                approved_channel="Synthetic Test Office",
                source_document_id="doc_alpha_v1",
                source_version="1.0",
                source_page=3,
            )
        ],
    )


class PhaseCJourneyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "journey_test.db"
        self.store = JourneyStateStore(db_path=self.db_path)
        self.orch = JourneyOrchestrator(state_store=self.store)
        self.journey = _make_synthetic_journey()
        self.orch.register_journey(self.journey, allow_synthetic_for_testing=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_unapproved_journey_rejected_in_production(self) -> None:
        unapproved = _make_synthetic_journey(approval_status="PENDING")
        prod_orch = JourneyOrchestrator(state_store=self.store)
        with self.assertRaises(ValueError):
            prod_orch.register_journey(unapproved, allow_synthetic_for_testing=False)

    def test_02_intent_classification(self) -> None:
        self.assertEqual(classify_intent("Help me apply for this service"), "START_JOURNEY")
        self.assertEqual(classify_intent("Am I officially eligible?"), "REQUEST_OFFICIAL_DECISION")
        self.assertEqual(classify_intent("What is the weather today?"), "UNSUPPORTED_REQUEST")
        self.assertEqual(classify_intent("What documents are required?"), "ASK_DOCUMENT_REQUIREMENT")
        self.assertEqual(classify_intent("Give me a summary"), "REQUEST_SUMMARY")

    def test_03_multi_turn_fact_retention_and_no_repeated_questions(self) -> None:
        r1 = self.orch.handle_turn(
            "sess1", "Help me apply", language="en", journey_id="synthetic_service_alpha",
            allow_synthetic_for_testing=True,
        )
        self.assertEqual(r1["next_action"].target_fact_id, "applicant_age")

        r2 = self.orch.handle_turn(
            "sess1", "I am 25 years old", language="en", allow_synthetic_for_testing=True
        )
        self.assertEqual(r2["state"].collected_facts["applicant_age"].value, 25)
        self.assertEqual(r2["next_action"].target_fact_id, "resident_status")
        # Never repeats applicant_age question
        self.assertNotIn("applicant_age", r2["state"].missing_facts)

        # Mid-conversation language switch to Tamil retains collected age
        r3 = self.orch.handle_turn(
            "sess1", "ஆம்", language="ta", allow_synthetic_for_testing=True
        )
        self.assertEqual(r3["state"].collected_facts["applicant_age"].value, 25)
        self.assertEqual(r3["state"].collected_facts["resident_status"].value, True)
        self.assertEqual(r3["next_action"].target_fact_id, "id_number")

    def test_04_deterministic_evaluator_statuses(self) -> None:
        # Missing facts -> UNKNOWN (never NOT_SATISFIED)
        evals_empty = evaluate_journey_requirements(
            self.journey, {}, allow_synthetic_for_testing=True
        )
        by_req = {e.requirement_id: e for e in evals_empty}
        self.assertEqual(by_req["req_min_age"].evaluated_status, "UNKNOWN")
        self.assertEqual(by_req["req_residency"].evaluated_status, "UNKNOWN")
        self.assertEqual(by_req["req_special_case"].evaluated_status, "AMBIGUOUS")

        # Age 20 (SATISFIED), resident False (NOT_SATISFIED)
        facts = {
            "applicant_age": ExtractedFact(
                fact_id="applicant_age", value=20, data_type="integer",
                collection_status="CONFIRMED", user_confirmed=True, last_updated="2026-01-01",
            ),
            "resident_status": ExtractedFact(
                fact_id="resident_status", value=False, data_type="boolean",
                collection_status="CONFIRMED", user_confirmed=True, last_updated="2026-01-01",
            ),
        }
        evals = {
            e.requirement_id: e
            for e in evaluate_journey_requirements(self.journey, facts, allow_synthetic_for_testing=True)
        }
        self.assertEqual(evals["req_min_age"].evaluated_status, "SATISFIED")
        self.assertEqual(evals["req_min_age"].source_document_id, "doc_alpha_v1")
        self.assertEqual(evals["req_min_age"].source_page, 1)
        self.assertEqual(evals["req_residency"].evaluated_status, "NOT_SATISFIED")

    def test_05_ocr_fact_requires_confirmation_and_evaluates_ambiguous(self) -> None:
        fact_defs = self.journey.all_fact_definitions()
        ocr_facts = extract_facts_from_text(
            "applicant_age: 30", fact_defs, evidence_source="DOCUMENT_OCR"
        )
        self.assertEqual(len(ocr_facts), 1)
        self.assertFalse(ocr_facts[0].user_confirmed)
        self.assertEqual(ocr_facts[0].collection_status, "UNCONFIRMED")

        evals = {
            e.requirement_id: e
            for e in evaluate_journey_requirements(
                self.journey, {"applicant_age": ocr_facts[0]}, allow_synthetic_for_testing=True
            )
        }
        self.assertEqual(evals["req_min_age"].evaluated_status, "AMBIGUOUS")

    def test_06_state_persists_across_restart(self) -> None:
        self.orch.handle_turn(
            "persist_1", "Help me apply", language="en", journey_id="synthetic_service_alpha",
            allow_synthetic_for_testing=True,
        )
        self.orch.handle_turn(
            "persist_1", "42", language="en", allow_synthetic_for_testing=True
        )
        # Simulate fresh application restart
        restarted_store = JourneyStateStore(db_path=self.db_path)
        loaded = restarted_store.get("persist_1")
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.collected_facts["applicant_age"].value, 42)

    def test_07_session_isolation(self) -> None:
        self.orch.handle_turn(
            "iso_a", "Help me apply", journey_id="synthetic_service_alpha",
            owner_id="owner_a", allow_synthetic_for_testing=True,
        )
        self.assertIsNone(self.store.get("iso_a", owner_id="owner_b"))
        self.assertIsNotNone(self.store.get("iso_a", owner_id="owner_a"))

    def test_08_refuses_official_decision_and_unsupported(self) -> None:
        r_dec = self.orch.handle_turn(
            "guard_1", "Am I officially eligible? Approve my application.", language="en",
            allow_synthetic_for_testing=True,
        )
        self.assertEqual(r_dec["intent"], "REQUEST_OFFICIAL_DECISION")
        self.assertEqual(r_dec["next_action"].action_type, "REFUSE_OFFICIAL_DECISION")

        r_unsup = self.orch.handle_turn(
            "guard_1", "Who won the IPL cricket match?", language="en",
            allow_synthetic_for_testing=True,
        )
        self.assertEqual(r_unsup["intent"], "UNSUPPORTED_REQUEST")


if __name__ == "__main__":
    unittest.main()
