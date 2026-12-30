"""Missing-fact detector and localized question / next-action planner."""

from __future__ import annotations

from .schema import (
    EvaluatedRequirement,
    ExtractedFact,
    FactDefinition,
    JourneyDefinition,
    JourneyState,
    NextAction,
)


def compute_fact_buckets(
    journey: JourneyDefinition,
    collected_facts: dict[str, ExtractedFact],
) -> tuple[list[str], list[str], list[str]]:
    """Return (missing_facts, confirmed_facts, unresolved_facts) for required facts."""
    missing: list[str] = []
    confirmed: list[str] = []
    unresolved: list[str] = []

    for fdef in journey.required_facts:
        fact = collected_facts.get(fdef.fact_id)
        if fact is None or fact.collection_status == "MISSING" or fact.value is None:
            missing.append(fdef.fact_id)
        elif fact.collection_status in ("UNCONFIRMED", "AMBIGUOUS"):
            unresolved.append(fdef.fact_id)
        elif fact.user_confirmed or fact.collection_status in ("CONFIRMED", "COLLECTED"):
            confirmed.append(fdef.fact_id)
        else:
            unresolved.append(fdef.fact_id)

    return missing, confirmed, unresolved


def _localized_question(fdef: FactDefinition, language: str) -> str:
    if language == "hi" and fdef.question_hi:
        return fdef.question_hi
    if language == "ta" and fdef.question_ta:
        return fdef.question_ta
    return fdef.question_en


def _localized_label(fdef: FactDefinition, language: str) -> str:
    if language == "hi" and fdef.label_hi:
        return fdef.label_hi
    if language == "ta" and fdef.label_ta:
        return fdef.label_ta
    return fdef.label_en


def plan_next_action(
    journey: JourneyDefinition,
    state: JourneyState,
    evaluated: list[EvaluatedRequirement],
    language: str = "en",
) -> NextAction:
    """Choose the single clearest, non-repeating next step for the citizen."""
    fact_defs = journey.all_fact_definitions()

    # 1. Confirm unconfirmed/ambiguous facts first (especially OCR or sensitive values)
    for fid in state.unresolved_facts:
        fact = state.collected_facts.get(fid)
        fdef = fact_defs.get(fid)
        if not fact or not fdef:
            continue
        label = _localized_label(fdef, language)
        if language == "ta":
            msg = f"தயவுசெய்து உறுதிப்படுத்தவும்: {label} = {fact.value}. இது சரியா?"
        elif language == "hi":
            msg = f"कृपया पुष्टि करें: {label} = {fact.value}। क्या यह सही है?"
        else:
            msg = f"Please confirm: {label} is {fact.value}. Is that correct?"
        return NextAction(action_type="CONFIRM_FACT", message=msg, target_fact_id=fid)

    # 2. Ask the next missing required fact (never repeat already-confirmed facts)
    for fid in state.missing_facts:
        fdef = fact_defs.get(fid)
        if not fdef:
            continue
        q = _localized_question(fdef, language)
        return NextAction(action_type="ASK_FACT", message=q, target_fact_id=fid)

    # 3. Escalate genuinely ambiguous rules using ONLY approved escalation channels
    ambiguous = [e for e in evaluated if e.evaluated_status == "AMBIGUOUS"]
    if ambiguous:
        if journey.escalation_conditions:
            esc = journey.escalation_conditions[0]
            return NextAction(
                action_type="ESCALATE_HUMAN",
                message=f"This condition needs official clarification: {esc.description}",
                approved_channel=esc.approved_channel,
            )
        return NextAction(
            action_type="CLARIFY_AMBIGUITY",
            message="This condition is ambiguous and requires clarification from an official authority.",
        )

    # 4. All required facts collected & evaluated — ready for review (never an official decision!)
    return NextAction(
        action_type="REVIEW_READY",
        message="All required information has been collected for review. This is not an official approval or eligibility decision.",
    )
