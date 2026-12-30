"""Versioned, configurable Pydantic schemas for the NAMI Citizen Journey Engine."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

JourneyApprovalStatus = Literal["PENDING", "APPROVED", "REJECTED", "EXPIRED", "SUPERSEDED"]

IntentType = Literal[
    "START_JOURNEY",
    "PROVIDE_INFORMATION",
    "CLARIFY_INFORMATION",
    "ASK_SERVICE_REQUIREMENT",
    "ASK_DOCUMENT_REQUIREMENT",
    "PROVIDE_DOCUMENT",
    "REVIEW_PROGRESS",
    "REQUEST_SUMMARY",
    "REQUEST_OFFICIAL_DECISION",
    "UNSUPPORTED_REQUEST",
]

EvidenceSource = Literal[
    "USER_EXPLICIT",
    "USER_CORRECTED",
    "DOCUMENT_OCR",
    "SYSTEM_DERIVED",
]

CollectionStatus = Literal[
    "MISSING",
    "COLLECTED",
    "UNCONFIRMED",
    "AMBIGUOUS",
    "CONFIRMED",
    "NOT_APPLICABLE",
]

RequirementStatus = Literal[
    "SATISFIED",
    "NOT_SATISFIED",
    "UNKNOWN",
    "AMBIGUOUS",
]

JourneyStage = Literal[
    "INITIAL",
    "INTENT_IDENTIFIED",
    "FACT_COLLECTION",
    "REQUIREMENT_EVALUATION",
    "NEEDS_CLARIFICATION",
    "REVIEW",
    "READY_FOR_CASE_FILE",
]


class FactDefinition(BaseModel):
    fact_id: str
    label_en: str
    label_hi: str | None = None
    label_ta: str | None = None
    data_type: Literal["string", "integer", "float", "boolean", "date", "enum"] = "string"
    required: bool = True
    sensitive: bool = False
    allowed_values: list[str] | None = None
    question_en: str
    question_hi: str | None = None
    question_ta: str | None = None
    reason_en: str | None = None
    source_document_id: str
    source_version: str = "1.0"
    source_page: int | None = None


class ExtractedFact(BaseModel):
    fact_id: str
    value: Any = None
    data_type: str = "string"
    collection_status: CollectionStatus = "COLLECTED"
    evidence_source: EvidenceSource = "USER_EXPLICIT"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    user_confirmed: bool = False
    last_updated: str


class DocumentRequirement(BaseModel):
    doc_req_id: str
    name_en: str
    description_en: str = ""
    mandatory: bool = True
    conditional_fact_id: str | None = None
    conditional_expected: Any = None
    source_document_id: str
    source_version: str = "1.0"
    source_page: int | None = None


class RuleCondition(BaseModel):
    fact_id: str
    operator: Literal["eq", "neq", "gte", "lte", "gt", "lt", "in", "exists", "is_true"]
    expected: Any = None


class DeterministicRule(BaseModel):
    rule_id: str
    requirement_id: str
    description: str
    logic: Literal["all", "any"] = "all"
    conditions: list[RuleCondition] = Field(default_factory=list)
    ambiguous_if_unconfirmed: bool = True
    is_ambiguous_rule: bool = False
    source_document_id: str
    source_version: str = "1.0"
    source_page: int | None = None


class EscalationCondition(BaseModel):
    condition_id: str
    description: str
    approved_channel: str
    source_document_id: str
    source_version: str = "1.0"
    source_page: int | None = None


class JourneyDefinition(BaseModel):
    journey_id: str
    journey_name: str
    version: str = "1.0"
    approval_status: JourneyApprovalStatus = "PENDING"
    is_synthetic_fixture: bool = False
    source_document_ids: list[str] = Field(default_factory=list)
    required_facts: list[FactDefinition] = Field(default_factory=list)
    optional_facts: list[FactDefinition] = Field(default_factory=list)
    conditional_facts: list[FactDefinition] = Field(default_factory=list)
    document_requirements: list[DocumentRequirement] = Field(default_factory=list)
    deterministic_rules: list[DeterministicRule] = Field(default_factory=list)
    rule_source_references: dict[str, str] = Field(default_factory=dict)
    escalation_conditions: list[EscalationCondition] = Field(default_factory=list)

    def is_approved_for_production(self) -> bool:
        """Only non-synthetic, APPROVED journeys with source documents may run in production."""
        return (
            self.approval_status == "APPROVED"
            and not self.is_synthetic_fixture
            and len(self.source_document_ids) > 0
        )

    def all_fact_definitions(self) -> dict[str, FactDefinition]:
        return {
            f.fact_id: f
            for f in (*self.required_facts, *self.optional_facts, *self.conditional_facts)
        }


class EvaluatedRequirement(BaseModel):
    requirement_id: str
    evaluated_status: RequirementStatus
    relevant_fact_ids: list[str] = Field(default_factory=list)
    rule_id: str
    source_document_id: str
    source_version: str
    source_page: int | None = None
    explanation: str


class NextAction(BaseModel):
    action_type: Literal[
        "ASK_FACT",
        "CONFIRM_FACT",
        "CLARIFY_AMBIGUITY",
        "EXPLAIN_DOCUMENT_REQUIREMENT",
        "ESCALATE_HUMAN",
        "APPROVED_INFO_UNAVAILABLE",
        "REVIEW_READY",
        "REFUSE_OFFICIAL_DECISION",
    ]
    message: str
    target_fact_id: str | None = None
    approved_channel: str | None = None


class JourneyState(BaseModel):
    session_id: str
    journey_id: str | None = None
    journey_version: str | None = None
    current_stage: JourneyStage = "INITIAL"
    collected_facts: dict[str, ExtractedFact] = Field(default_factory=dict)
    missing_facts: list[str] = Field(default_factory=list)
    confirmed_facts: list[str] = Field(default_factory=list)
    unresolved_facts: list[str] = Field(default_factory=list)
    evaluated_requirements: list[EvaluatedRequirement] = Field(default_factory=list)
    current_question: str | None = None
    previous_questions: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str
