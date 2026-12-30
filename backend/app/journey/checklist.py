"""Phase D: Personalized Document Checklist & Transparent Readiness Progress."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .document_matcher import DocumentEvidenceMatch, EvidenceStatus
from .schema import (
    DocumentRequirement,
    EvaluatedRequirement,
    ExtractedFact,
    JourneyDefinition,
    JourneyState,
)

DocRequirementStatus = Literal[
    "REQUIRED",
    "OPTIONAL",
    "CONDITIONAL",
    "NOT_APPLICABLE",
    "UNKNOWN",
]


class ChecklistItem(BaseModel):
    checklist_item_id: str
    requirement_id: str
    document_type: str
    document_description: str
    requirement_status: DocRequirementStatus
    evidence_status: EvidenceStatus
    user_confirmation_status: Literal["CONFIRMED", "UNCONFIRMED", "NOT_APPLICABLE"]
    source_document_id: str
    source_version: str
    source_page: int | None = None
    explanation: str
    next_action: str
    matched_filenames: list[str] = Field(default_factory=list)


class ReadinessProgress(BaseModel):
    """Transparent count-based preparation summary — NEVER official eligibility."""

    journey_available: bool = False
    requirements_known: int = 0
    requirements_satisfied: int = 0
    requirements_not_satisfied: int = 0
    requirements_unknown: int = 0
    requirements_ambiguous: int = 0
    documents_required: int = 0
    documents_provided: int = 0
    documents_missing: int = 0
    documents_needing_verification: int = 0
    facts_awaiting_confirmation: int = 0
    preparation_note: str = (
        "Counts show preparation progress only. They do NOT represent official eligibility or approval."
    )


def _resolve_doc_requirement_status(
    req: DocumentRequirement,
    collected_facts: dict[str, ExtractedFact],
) -> tuple[DocRequirementStatus, str]:
    if req.conditional_fact_id:
        fact = collected_facts.get(req.conditional_fact_id)
        if fact is None or fact.value is None or fact.collection_status in ("MISSING", "UNCONFIRMED", "AMBIGUOUS"):
            return (
                "UNKNOWN",
                f"Depends on '{req.conditional_fact_id}', which is not yet confirmed.",
            )
        if fact.value == req.conditional_expected:
            return (
                "CONDITIONAL",
                f"Applies because '{req.conditional_fact_id}' is {fact.value}.",
            )
        return (
            "NOT_APPLICABLE",
            f"Does not apply because '{req.conditional_fact_id}' is {fact.value}.",
        )
    if req.mandatory:
        return "REQUIRED", "Required by the approved service document."
    return "OPTIONAL", "Optional supporting document in the approved service document."


def build_personalized_checklist(
    journey: JourneyDefinition | None,
    state: JourneyState | None,
    evidence_matches: list[DocumentEvidenceMatch],
    allow_synthetic_for_testing: bool = False,
) -> tuple[list[ChecklistItem], ReadinessProgress]:
    """Build checklist strictly from an approved JourneyDefinition + session evidence."""
    collected = state.collected_facts if state else {}
    evaluated: list[EvaluatedRequirement] = state.evaluated_requirements if state else []
    awaiting_confirm = len(state.unresolved_facts) if state else 0

    if journey is None or (
        not journey.is_approved_for_production()
        and not (allow_synthetic_for_testing and journey.is_synthetic_fixture)
    ):
        return [], ReadinessProgress(
            journey_available=False,
            facts_awaiting_confirmation=awaiting_confirm,
            preparation_note=(
                "No organizer-approved service definition is active. "
                "Cannot generate official document requirements."
            ),
        )

    items: list[ChecklistItem] = []
    docs_required = 0
    docs_provided = 0
    docs_missing = 0
    docs_needing_ver = 0

    for idx, req in enumerate(journey.document_requirements, start=1):
        req_status, reason = _resolve_doc_requirement_status(req, collected)
        linked = [m for m in evidence_matches if m.matched_requirement_id == req.doc_req_id]
        filenames = [m.filename for m in linked]

        if not linked:
            ev_status: EvidenceStatus = "NOT_PROVIDED"
            conf_status: Literal["CONFIRMED", "UNCONFIRMED", "NOT_APPLICABLE"] = "NOT_APPLICABLE"
            next_act = (
                f"Upload {req.name_en}."
                if req_status in ("REQUIRED", "CONDITIONAL")
                else ("Confirm the conditional detail first." if req_status == "UNKNOWN" else "No action needed.")
            )
        else:
            if any(m.evidence_status == "MISMATCH" for m in linked):
                ev_status = "MISMATCH"
                conf_status = "UNCONFIRMED"
                next_act = "Review mismatch in uploaded document."
            elif any(m.evidence_status == "UNREADABLE" for m in linked):
                ev_status = "UNREADABLE"
                conf_status = "UNCONFIRMED"
                next_act = "Upload a clearer, readable copy."
            elif all(m.user_confirmed for m in linked):
                ev_status = "USER_CONFIRMED"
                conf_status = "CONFIRMED"
                next_act = "Confirmed by citizen (pending official verification at submission)."
            elif any(m.evidence_status == "OCR_EXTRACTED" for m in linked):
                ev_status = "OCR_EXTRACTED"
                conf_status = "UNCONFIRMED"
                next_act = "Please confirm the extracted document details."
            else:
                ev_status = "NEEDS_VERIFICATION"
                conf_status = "UNCONFIRMED"
                next_act = "Confirm document match before review."

        if req_status in ("REQUIRED", "CONDITIONAL"):
            docs_required += 1
            if ev_status == "NOT_PROVIDED":
                docs_missing += 1
            else:
                docs_provided += 1
                if ev_status in ("NEEDS_VERIFICATION", "OCR_EXTRACTED", "MISMATCH", "UNREADABLE", "UPLOADED"):
                    docs_needing_ver += 1

        items.append(
            ChecklistItem(
                checklist_item_id=f"chk_{idx}_{req.doc_req_id}",
                requirement_id=req.doc_req_id,
                document_type=req.name_en,
                document_description=req.description_en or req.name_en,
                requirement_status=req_status,
                evidence_status=ev_status,
                user_confirmation_status=conf_status,
                source_document_id=req.source_document_id,
                source_version=req.source_version,
                source_page=req.source_page,
                explanation=reason,
                next_action=next_act,
                matched_filenames=filenames,
            )
        )

    readiness = ReadinessProgress(
        journey_available=True,
        requirements_known=len(evaluated),
        requirements_satisfied=sum(1 for e in evaluated if e.evaluated_status == "SATISFIED"),
        requirements_not_satisfied=sum(1 for e in evaluated if e.evaluated_status == "NOT_SATISFIED"),
        requirements_unknown=sum(1 for e in evaluated if e.evaluated_status == "UNKNOWN"),
        requirements_ambiguous=sum(1 for e in evaluated if e.evaluated_status == "AMBIGUOUS"),
        documents_required=docs_required,
        documents_provided=docs_provided,
        documents_missing=docs_missing,
        documents_needing_verification=docs_needing_ver,
        facts_awaiting_confirmation=awaiting_confirm,
    )
    return items, readiness
