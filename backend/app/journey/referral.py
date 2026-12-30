"""Phase D: Mock Application Summary & Approved Referral Builder."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .checklist import ChecklistItem, ReadinessProgress
from .document_matcher import DocumentEvidenceMatch
from .schema import JourneyDefinition, JourneyState

AUTHORITY_DISCLAIMER = (
    "THIS IS A MOCK SERVICE-READINESS REPORT. IT IS NOT AN OFFICIAL ELIGIBILITY DECISION, "
    "APPLICATION APPROVAL OR GOVERNMENT APPLICATION SUBMISSION."
)


class ApprovedReferralInfo(BaseModel):
    condition_id: str
    description: str
    approved_channel: str
    source_document_id: str
    source_version: str
    source_page: int | None = None


class MockApplicationSummary(BaseModel):
    mock_banner: str = "MOCK / DRAFT — NOT OFFICIAL"
    authority_disclaimer: str = AUTHORITY_DISCLAIMER
    stated_service_need: str
    identified_service_pathway: str
    confirmed_information: dict[str, Any] = Field(default_factory=dict)
    awaiting_confirmation: dict[str, Any] = Field(default_factory=dict)
    approved_requirements: list[dict[str, Any]] = Field(default_factory=list)
    supporting_documents: list[str] = Field(default_factory=list)
    missing_documents: list[str] = Field(default_factory=list)
    unresolved_conditions: list[str] = Field(default_factory=list)
    recommended_next_step: str
    approved_referral_details: list[ApprovedReferralInfo] = Field(default_factory=list)
    referral_disclosure: str = ""


def build_mock_referral(
    journey: JourneyDefinition | None,
    state: JourneyState | None,
    checklist: list[ChecklistItem],
    readiness: ReadinessProgress,
    evidence: list[DocumentEvidenceMatch],
    stated_need: str,
    recommended_next_action: str,
    allow_synthetic_for_testing: bool = False,
) -> MockApplicationSummary:
    """Build a strictly non-official mock draft summary & referral.

    Never fabricates application reference numbers, submission dates, or unapproved contacts.
    """
    is_valid_journey = journey is not None and (
        journey.is_approved_for_production()
        or (allow_synthetic_for_testing and journey.is_synthetic_fixture)
    )

    confirmed_info: dict[str, Any] = {}
    awaiting_info: dict[str, Any] = {}
    if state:
        for fid, fact in state.collected_facts.items():
            if fact.user_confirmed or fact.collection_status == "CONFIRMED":
                confirmed_info[fid] = fact.value
            elif fact.collection_status in ("UNCONFIRMED", "AMBIGUOUS"):
                awaiting_info[fid] = fact.value

    approved_reqs: list[dict[str, Any]] = []
    unresolved_conds: list[str] = []
    if state:
        for ev in state.evaluated_requirements:
            approved_reqs.append(
                {
                    "requirement_id": ev.requirement_id,
                    "status": ev.evaluated_status,
                    "source_document_id": ev.source_document_id,
                    "source_version": ev.source_version,
                    "source_page": ev.source_page,
                }
            )
            if ev.evaluated_status in ("UNKNOWN", "AMBIGUOUS"):
                unresolved_conds.append(f"{ev.requirement_id} ({ev.evaluated_status})")

    supporting = [e.filename for e in evidence]
    missing = [
        item.document_type
        for item in checklist
        if item.requirement_status in ("REQUIRED", "CONDITIONAL")
        and item.evidence_status == "NOT_PROVIDED"
    ]

    referrals: list[ApprovedReferralInfo] = []
    if is_valid_journey and journey is not None:
        for esc in journey.escalation_conditions:
            if esc.approved_channel and esc.source_document_id:
                referrals.append(
                    ApprovedReferralInfo(
                        condition_id=esc.condition_id,
                        description=esc.description,
                        approved_channel=esc.approved_channel,
                        source_document_id=esc.source_document_id,
                        source_version=esc.source_version,
                        source_page=esc.source_page,
                    )
                )

    disclosure = (
        "Approved referral details shown above come strictly from verified source documents."
        if referrals
        else "No approved referral contact information is available in verified sources."
    )

    pathway = (
        journey.journey_name
        if is_valid_journey and journey is not None
        else "Unavailable (no organizer-approved service journey active)"
    )

    return MockApplicationSummary(
        stated_service_need=stated_need or "Citizen service preparation",
        identified_service_pathway=pathway,
        confirmed_information=confirmed_info,
        awaiting_confirmation=awaiting_info,
        approved_requirements=approved_reqs,
        supporting_documents=supporting,
        missing_documents=missing,
        unresolved_conditions=unresolved_conds,
        recommended_next_step=recommended_next_action,
        approved_referral_details=referrals,
        referral_disclosure=disclosure,
    )
