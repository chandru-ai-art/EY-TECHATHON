"""JourneyOrchestrator: coordinates intent, extraction, state, evaluator, and next action."""

from __future__ import annotations

from typing import Any

from .evaluator import evaluate_journey_requirements
from .extractor import extract_facts_from_text
from .intent import classify_intent
from .question_planner import compute_fact_buckets, plan_next_action
from .schema import JourneyDefinition, JourneyState, NextAction
from .state import JourneyStateStore

_REFUSE_DECISION_MESSAGES = {
    "en": (
        "I cannot make an official eligibility or approval decision. "
        "Only the authorized government office can officially approve or reject an application."
    ),
    "hi": (
        "मैं पात्रता या मंजूरी का आधिकारिक निर्णय नहीं ले सकता। "
        "आवेदन को स्वीकार या अस्वीकार करने का अधिकार केवल संबंधित सरकारी कार्यालय के पास है।"
    ),
    "ta": (
        "நான் அதிகாரப்பூர்வ தகுதி அல்லது ஒப்புதல் முடிவை எடுக்க முடியாது. "
        "விண்ணப்பத்தை அங்கீகரிக்கும் அதிகாரம் சம்பந்தப்பட்ட அரசு அலுவலகத்திற்கு மட்டுமே உள்ளது."
    ),
}

_UNSUPPORTED_MESSAGES = {
    "en": "I can only help with approved citizen service information and your uploaded documents.",
    "hi": "मैं केवल स्वीकृत नागरिक सेवा जानकारी और आपके अपलोड किए गए दस्तावेज़ों में मदद कर सकता हूँ।",
    "ta": "அங்கீகரிக்கப்பட்ட சேவைத் தகவல்கள் மற்றும் நீங்கள் பதிவேற்றிய ஆவணங்களில் மட்டுமே நான் உதவ முடியும்.",
}


class JourneyOrchestrator:
    """Stateful, deterministic Citizen Journey Engine.

    The production journey registry starts EMPTY until genuinely organizer-approved
    service journey definitions are registered.
    """

    def __init__(self, state_store: JourneyStateStore | None = None) -> None:
        self.state_store = state_store or JourneyStateStore()
        self._journeys: dict[str, JourneyDefinition] = {}

    def register_journey(
        self, journey: JourneyDefinition, allow_synthetic_for_testing: bool = False
    ) -> None:
        if not journey.is_approved_for_production():
            if not (allow_synthetic_for_testing and journey.is_synthetic_fixture):
                raise ValueError(
                    f"Refusing to register unapproved journey '{journey.journey_id}'."
                )
        self._journeys[journey.journey_id] = journey

    def get_journey(self, journey_id: str | None) -> JourneyDefinition | None:
        if not journey_id:
            return None
        return self._journeys.get(journey_id)

    def handle_turn(
        self,
        session_id: str,
        user_text: str,
        language: str = "en",
        owner_id: str | None = None,
        journey_id: str | None = None,
        ocr_text: str | None = None,
        allow_synthetic_for_testing: bool = False,
    ) -> dict[str, Any]:
        """Process one conversational turn and persist updated journey state."""
        state = self.state_store.get_or_create(
            session_id=session_id,
            owner_id=owner_id,
            journey_id=journey_id,
        )
        active_jid = journey_id or state.journey_id
        journey = self.get_journey(active_jid)

        intent = classify_intent(
            user_text,
            state=state,
            has_uploaded_document=bool(ocr_text),
        )

        # Always refuse official eligibility / approval decisions
        if intent == "REQUEST_OFFICIAL_DECISION":
            msg = _REFUSE_DECISION_MESSAGES.get(language, _REFUSE_DECISION_MESSAGES["en"])
            action = NextAction(action_type="REFUSE_OFFICIAL_DECISION", message=msg)
            self.state_store.save(state, owner_id=owner_id)
            return {"intent": intent, "state": state, "next_action": action, "message": msg}

        if intent == "UNSUPPORTED_REQUEST":
            msg = _UNSUPPORTED_MESSAGES.get(language, _UNSUPPORTED_MESSAGES["en"])
            action = NextAction(action_type="APPROVED_INFO_UNAVAILABLE", message=msg)
            return {"intent": intent, "state": state, "next_action": action, "message": msg}

        # If no approved journey is registered, stay safely disabled
        if journey is None:
            msg = "No organizer-approved service journey is active yet."
            action = NextAction(action_type="APPROVED_INFO_UNAVAILABLE", message=msg)
            return {"intent": intent, "state": state, "next_action": action, "message": msg}

        state.journey_id = journey.journey_id
        state.journey_version = journey.version
        fact_defs = journey.all_fact_definitions()

        # 1. Extract OCR facts as UNCONFIRMED (never auto-confirmed!)
        if ocr_text:
            ocr_facts = extract_facts_from_text(
                ocr_text, fact_defs, evidence_source="DOCUMENT_OCR", default_confidence=0.8
            )
            for f in ocr_facts:
                state.collected_facts[f.fact_id] = f

        # 2. Extract user-provided facts (or confirm a pending unconfirmed fact)
        target_fact_id = None
        if state.unresolved_facts and intent == "CLARIFY_INFORMATION":
            fid = state.unresolved_facts[0]
            lowered = user_text.strip().lower()
            if any(w in lowered for w in ("yes", "correct", "confirm", "haan", "हाँ", "ஆம்", "சரி")):
                existing = state.collected_facts.get(fid)
                if existing:
                    state.collected_facts[fid] = existing.model_copy(
                        update={"user_confirmed": True, "collection_status": "CONFIRMED"}
                    )
            else:
                corrected = extract_facts_from_text(
                    user_text,
                    fact_defs,
                    target_fact_id=fid,
                    evidence_source="USER_CORRECTED",
                )
                for f in corrected:
                    state.collected_facts[f.fact_id] = f
        elif state.missing_facts and intent in ("PROVIDE_INFORMATION", "CLARIFY_INFORMATION"):
            target_fact_id = state.missing_facts[0]
            new_facts = extract_facts_from_text(
                user_text,
                fact_defs,
                target_fact_id=target_fact_id,
                evidence_source="USER_EXPLICIT",
            )
            for f in new_facts:
                state.collected_facts[f.fact_id] = f

        # 3. Recompute fact buckets
        missing, confirmed, unresolved = compute_fact_buckets(journey, state.collected_facts)
        state.missing_facts = missing
        state.confirmed_facts = confirmed
        state.unresolved_facts = unresolved

        # 4. Deterministic rule evaluation (pure Python, zero LLM calls)
        evaluated = evaluate_journey_requirements(
            journey,
            state.collected_facts,
            allow_synthetic_for_testing=allow_synthetic_for_testing,
        )
        state.evaluated_requirements = evaluated

        # 5. Update stage
        if unresolved:
            state.current_stage = "NEEDS_CLARIFICATION"
        elif missing:
            state.current_stage = "FACT_COLLECTION"
        elif any(e.evaluated_status == "AMBIGUOUS" for e in evaluated):
            state.current_stage = "NEEDS_CLARIFICATION"
        else:
            state.current_stage = "REVIEW"

        # 6. Plan single clear next action & avoid repeating questions
        next_action = plan_next_action(journey, state, evaluated, language=language)
        if next_action.action_type in ("ASK_FACT", "CONFIRM_FACT"):
            if state.current_question and state.current_question not in state.previous_questions:
                state.previous_questions.append(state.current_question)
            state.current_question = next_action.message
        else:
            state.current_question = None

        self.state_store.save(state, owner_id=owner_id)
        return {
            "intent": intent,
            "state": state,
            "next_action": next_action,
            "evaluated_requirements": evaluated,
            "message": next_action.message,
        }
