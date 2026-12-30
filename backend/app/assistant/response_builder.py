"""Unified response assembly preserving separate source authorities & citations."""

from __future__ import annotations

from typing import Any

from ..models import GroundingLayer, SourceCitation
from .models import RequestCategory, UnifiedAssistantResult


def build_unified_result(
    *,
    answer: str,
    reply_language: str,
    is_hinglish: bool = False,
    grounded: bool = False,
    grounding_layer: GroundingLayer = "none",
    request_category: RequestCategory,
    provider: str = "unified-orchestrator",
    approved_sources: list[SourceCitation] | None = None,
    citizen_sources: list[SourceCitation] | None = None,
    suggested_questions: list[str] | None = None,
    general_knowledge_notice: str | None = None,
    clarification_question: str | None = None,
    next_action: dict[str, Any] | None = None,
    checklist_items: list[dict[str, Any]] | None = None,
    readiness_summary: dict[str, Any] | None = None,
    case_file_summary: dict[str, Any] | None = None,
    workspace_id: str | None = None,
    journey_id: str | None = None,
    journey_stage: str | None = None,
    active_documents: list[dict[str, Any]] | None = None,
) -> UnifiedAssistantResult:
    app_src = list(approved_sources or [])
    cit_src = list(citizen_sources or [])

    # Preserve strict separation of source lists while populating unified `sources`
    combined: list[SourceCitation] = []
    seen: set[tuple[str, str, str | None]] = set()
    for s in (*app_src, *cit_src):
        key = (s.source_layer, s.document_name, s.chunk_id or s.section)
        if key in seen:
            continue
        seen.add(key)
        combined.append(s)

    return UnifiedAssistantResult(
        answer=answer,
        reply_language=reply_language,
        is_hinglish=is_hinglish,
        grounded=grounded,
        grounding_layer=grounding_layer,
        request_category=request_category,
        provider=provider,
        sources=combined,
        approved_sources=app_src,
        citizen_sources=cit_src,
        suggested_questions=list(suggested_questions or []),
        general_knowledge_notice=general_knowledge_notice,
        clarification_question=clarification_question,
        next_action=next_action,
        checklist_items=list(checklist_items or []),
        readiness_summary=readiness_summary,
        case_file_summary=case_file_summary,
        workspace_id=workspace_id,
        journey_id=journey_id,
        journey_stage=journey_stage,
        active_documents=list(active_documents or []),
    )
