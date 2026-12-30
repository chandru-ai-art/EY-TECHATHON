"""Pure Python deterministic requirement evaluator for NAMI Citizen Journey Engine.

Rules:
- Zero LLM calls. Pure deterministic Python evaluation.
- Missing fact -> UNKNOWN (never NOT_SATISFIED).
- Unconfirmed OCR or ambiguous fact -> AMBIGUOUS.
- Unapproved journey -> refuses to evaluate official claims.
- NEVER returns official ELIGIBLE or INELIGIBLE decisions.
"""

from __future__ import annotations

from typing import Any

from .schema import (
    DeterministicRule,
    EvaluatedRequirement,
    ExtractedFact,
    JourneyDefinition,
    RequirementStatus,
    RuleCondition,
)


def _eval_condition(cond: RuleCondition, fact: ExtractedFact | None) -> RequirementStatus:
    """Evaluate a single deterministic condition against one fact."""
    if fact is None or fact.collection_status == "MISSING" or fact.value is None:
        return "UNKNOWN"
    if fact.collection_status == "AMBIGUOUS":
        return "AMBIGUOUS"
    if fact.collection_status == "UNCONFIRMED" or fact.evidence_source == "DOCUMENT_OCR" and not fact.user_confirmed:
        return "AMBIGUOUS"

    val: Any = fact.value
    exp: Any = cond.expected
    op = cond.operator

    if op == "exists":
        return "SATISFIED" if val is not None and str(val).strip() != "" else "NOT_SATISFIED"
    if op == "is_true":
        return "SATISFIED" if bool(val) is True else "NOT_SATISFIED"
    if op == "eq":
        return "SATISFIED" if val == exp else "NOT_SATISFIED"
    if op == "neq":
        return "SATISFIED" if val != exp else "NOT_SATISFIED"
    if op == "in":
        return "SATISFIED" if isinstance(exp, (list, tuple, set)) and val in exp else "NOT_SATISFIED"

    try:
        if op == "gte":
            return "SATISFIED" if val >= exp else "NOT_SATISFIED"
        if op == "lte":
            return "SATISFIED" if val <= exp else "NOT_SATISFIED"
        if op == "gt":
            return "SATISFIED" if val > exp else "NOT_SATISFIED"
        if op == "lt":
            return "SATISFIED" if val < exp else "NOT_SATISFIED"
    except TypeError:
        return "AMBIGUOUS"

    return "AMBIGUOUS"


def _evaluate_rule(
    rule: DeterministicRule,
    collected_facts: dict[str, ExtractedFact],
) -> EvaluatedRequirement:
    relevant_ids = [c.fact_id for c in rule.conditions]

    if rule.is_ambiguous_rule:
        return EvaluatedRequirement(
            requirement_id=rule.requirement_id,
            evaluated_status="AMBIGUOUS",
            relevant_fact_ids=relevant_ids,
            rule_id=rule.rule_id,
            source_document_id=rule.source_document_id,
            source_version=rule.source_version,
            source_page=rule.source_page,
            explanation=f"Rule requires human/official clarification: {rule.description}",
        )

    if not rule.conditions:
        return EvaluatedRequirement(
            requirement_id=rule.requirement_id,
            evaluated_status="UNKNOWN",
            relevant_fact_ids=[],
            rule_id=rule.rule_id,
            source_document_id=rule.source_document_id,
            source_version=rule.source_version,
            source_page=rule.source_page,
            explanation="No deterministic conditions defined for this requirement.",
        )

    statuses = [_eval_condition(c, collected_facts.get(c.fact_id)) for c in rule.conditions]

    if rule.logic == "all":
        if "NOT_SATISFIED" in statuses:
            final_status: RequirementStatus = "NOT_SATISFIED"
        elif "AMBIGUOUS" in statuses:
            final_status = "AMBIGUOUS"
        elif "UNKNOWN" in statuses:
            final_status = "UNKNOWN"
        else:
            final_status = "SATISFIED"
    else:  # "any"
        if "SATISFIED" in statuses:
            final_status = "SATISFIED"
        elif "AMBIGUOUS" in statuses:
            final_status = "AMBIGUOUS"
        elif "UNKNOWN" in statuses:
            final_status = "UNKNOWN"
        else:
            final_status = "NOT_SATISFIED"

    return EvaluatedRequirement(
        requirement_id=rule.requirement_id,
        evaluated_status=final_status,
        relevant_fact_ids=relevant_ids,
        rule_id=rule.rule_id,
        source_document_id=rule.source_document_id,
        source_version=rule.source_version,
        source_page=rule.source_page,
        explanation=f"{rule.description} -> {final_status}",
    )


def evaluate_journey_requirements(
    journey: JourneyDefinition,
    collected_facts: dict[str, ExtractedFact],
    allow_synthetic_for_testing: bool = False,
) -> list[EvaluatedRequirement]:
    """Evaluate all deterministic rules in a journey definition.

    Unapproved or synthetic journeys are strictly blocked unless
    `allow_synthetic_for_testing=True` is explicitly set in automated tests.
    """
    if not journey.is_approved_for_production():
        if not (allow_synthetic_for_testing and journey.is_synthetic_fixture):
            raise ValueError(
                f"Journey '{journey.journey_id}' is not approved for production evaluation."
            )

    return [
        _evaluate_rule(rule, collected_facts) for rule in journey.deterministic_rules
    ]
