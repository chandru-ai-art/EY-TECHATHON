"""Pydantic schemas for NAMI REST API (Phase B dual-layer grounding compatible)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ApprovalStatus = Literal["PENDING", "APPROVED", "REJECTED", "EXPIRED", "SUPERSEDED"]
SourceLayer = Literal["approved_pack", "citizen_upload", "demo"]
GroundingLayer = Literal[
    "approved_pack",
    "citizen_upload",
    "dual_layer",
    "general_knowledge",
    "unavailable",
    "none",
]


class SourceCitation(BaseModel):
    document_name: str
    page: int | None = None
    section: str | None = None
    excerpt: str
    score: float
    # Phase B provenance fields (optional defaults preserve backward compatibility)
    source_layer: SourceLayer = "citizen_upload"
    document_id: str | None = None
    version: str | None = None
    chunk_id: str | None = None


class ChatRequest(BaseModel):
    session_id: str | None = None
    question: str = Field(..., min_length=1, max_length=1500)
    language: str = "auto"
    simplify: bool = False
    previous_answer: str | None = None
    workspace_id: str | None = None
    stt_language: str | None = None
    stt_confidence: float | None = None


Groundings = Literal[
    "VERIFIED",
    "PARTIALLY_SUPPORTED",
    "NOT_FOUND",
    "CONFLICTING_SOURCES",
]
AnswerSource = Literal[
    "llm",
    "extractive_fallback",
    "policy_guardrail",
    "unavailable",
]


class ChatResponse(BaseModel):
    session_id: str
    message_id: int
    question: str
    answer: str
    language: str
    reply_language: str
    detected_language: str | None = None
    code_mixed: bool = False
    language_source: str = "script"
    is_hinglish: bool = False
    grounded: bool
    evidence_state: Groundings = "NOT_FOUND"
    answer_source: AnswerSource = "extractive_fallback"
    sources: list[SourceCitation] = Field(default_factory=list)
    provider: str
    suggested_questions: list[str] = Field(default_factory=list)
    # Phase B dual-layer fields
    grounding_layer: GroundingLayer = "none"
    approved_sources: list[SourceCitation] = Field(default_factory=list)
    citizen_sources: list[SourceCitation] = Field(default_factory=list)
    # Unified AI Assistant fields (optional defaults preserve backward compatibility)
    request_category: str = "CITIZEN_SERVICE_QUERY"
    general_knowledge_notice: str | None = None
    clarification_question: str | None = None
    next_action: dict | None = None
    checklist_items: list[dict] = Field(default_factory=list)
    readiness_summary: dict | None = None
    case_file_summary: dict | None = None
    workspace_id: str | None = None
    journey_id: str | None = None
    journey_stage: str | None = None
    active_documents: list[dict] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    message_id: int
    rating: Literal["up", "down"]
    comment: str | None = None


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=3000)
    language: str = "hi"
    slow: bool = False


class SearchTestRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)


class DocumentInfo(BaseModel):
    filename: str
    source_folder: str
    file_type: str
    size_bytes: int
    chunks: int
    updated_at: str
    preview: str = ""
    # Phase B approval & versioning metadata
    document_id: str | None = None
    approval_status: ApprovalStatus = "PENDING"
    is_demo: bool = False
    approval_authority: str | None = None
    version: str = "1.0"
    effective_date: str | None = None
    expiry_date: str | None = None
    upload_timestamp: str | None = None
    document_hash: str | None = None
    page_count: int | None = None
    indexing_status: str = "PENDING"


class ApprovalUpdateRequest(BaseModel):
    approval_status: ApprovalStatus
    approval_authority: str | None = None
    version: str | None = None
    effective_date: str | None = None
    expiry_date: str | None = None


class ExportRequest(BaseModel):
    session_id: str | None = None
    title: str | None = None
    language: str = "hi"
    format: Literal["pdf", "txt"] = "txt"
    messages: list[dict] | None = None


class DocumentConfirmRequest(BaseModel):
    confirmed: bool = True
    verification_status: Literal["USER_CONFIRMED", "NEEDS_VERIFICATION", "MISMATCH"] | None = None
    note: str | None = None


class MemoryCreateRequest(BaseModel):
    key: str = Field(..., min_length=1, max_length=80)
    value: str = Field(..., min_length=1, max_length=500)
    category: str = Field(default="preference", max_length=40)
    consent: bool = False


class MemoryUpdateRequest(BaseModel):
    value: str = Field(..., min_length=1, max_length=500)
    category: str | None = Field(default=None, max_length=40)
