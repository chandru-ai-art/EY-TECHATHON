"""Schemas for NAMI Unified AI Assistant routing, authority policies, and responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ..models import GroundingLayer, SourceCitation

RequestCategory = Literal[
    "USER_DOCUMENT_QUERY",
    "CITIZEN_SERVICE_QUERY",
    "DOCUMENT_PLUS_SERVICE_QUERY",
    "GENERAL_KNOWLEDGE_QUERY",
    "MULTI_DOCUMENT_ANALYSIS",
    "OFFICIAL_DECISION_REFUSAL",
    "UNSUPPORTED_OR_AMBIGUOUS_QUERY",
]

AuthorityType = Literal[
    "APPROVED_PACK",
    "CITIZEN_UPLOAD",
    "DUAL_LAYER",
    "GENERAL_AI",
    "UNAVAILABLE",
    "NONE",
]


class RoutingDecision(BaseModel):
    category: RequestCategory
    authority: AuthorityType
    reason: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    needs_approved_pack: bool = False
    needs_user_documents: bool = False
    needs_general_ai: bool = False
    needs_journey_engine: bool = False
    multi_doc_action: Literal["compare", "summarize", "extract", "ask"] | None = None
    clarification_prompt: str | None = None
    refusal_reason: str | None = None
    extract_kind: str = "key_points"
    explain_level: Literal["default", "simple", "beginner", "technical", "step_by_step"] = "default"


class UnifiedContext(BaseModel):
    session_id: str
    owner_id: str | None = None
    workspace_id: str | None = None
    language: str = "en"
    history: list[dict[str, Any]] = Field(default_factory=list)
    session_docs: list[dict[str, Any]] = Field(default_factory=list)
    workspace_docs: list[dict[str, Any]] = Field(default_factory=list)
    last_request_category: str | None = None
    last_doc_names: list[str] = Field(default_factory=list)
    active_journey_id: str | None = None
    journey_stage: str | None = None
    pending_question: str | None = None
    pending_missing_facts: list[str] = Field(default_factory=list)
    pending_unresolved_facts: list[str] = Field(default_factory=list)

    @property
    def has_any_docs(self) -> bool:
        return bool(self.workspace_docs or self.session_docs)

    @property
    def total_doc_count(self) -> int:
        # Avoid double-counting files mirrored from attachments into session_documents
        ws_names = {str(d.get("filename", "")).lower() for d in self.workspace_docs}
        extra_session = [
            d for d in self.session_docs if str(d.get("filename", "")).lower() not in ws_names
        ]
        return len(self.workspace_docs) + len(extra_session)

    @property
    def all_doc_names(self) -> list[str]:
        seen: set[str] = set()
        names: list[str] = []
        for d in (*self.workspace_docs, *self.session_docs):
            fn = str(d.get("filename") or "").strip()
            if fn and fn.lower() not in seen:
                seen.add(fn.lower())
                names.append(fn)
        return names


class UnifiedAssistantResult(BaseModel):
    answer: str
    reply_language: str
    is_hinglish: bool = False
    grounded: bool = False
    grounding_layer: GroundingLayer = "none"
    request_category: RequestCategory
    provider: str = "unified-orchestrator"
    sources: list[SourceCitation] = Field(default_factory=list)
    approved_sources: list[SourceCitation] = Field(default_factory=list)
    citizen_sources: list[SourceCitation] = Field(default_factory=list)
    suggested_questions: list[str] = Field(default_factory=list)
    general_knowledge_notice: str | None = None
    clarification_question: str | None = None
    next_action: dict[str, Any] | None = None
    checklist_items: list[dict[str, Any]] = Field(default_factory=list)
    readiness_summary: dict[str, Any] | None = None
    case_file_summary: dict[str, Any] | None = None
    workspace_id: str | None = None
    journey_id: str | None = None
    journey_stage: str | None = None
    active_documents: list[dict[str, Any]] = Field(default_factory=list)
