"""Central Unified Assistant Orchestrator for NAMI.

One conversational entry point combining:
- Approved service RAG (Layer 1)
- Universal Document Intelligence & citizen uploads (Layer 2)
- Citizen Journey Engine (`JourneyOrchestrator.handle_turn()`)
- Personalized Checklist & Case File builders (Phase D)
- General educational AI (Layer 3, strictly disallowed for official service rules)

Users never select modes; all routing is internal and policy-enforced.
"""

from __future__ import annotations

from typing import Any

from ..db import SessionStore
from ..document_intelligence.document_indexer import WorkspaceIndexer
from ..document_intelligence.workspace_manager import WorkspaceManager
from ..journey.audit import JourneyAuditStore
from ..journey.case_file import build_case_file
from ..journey.checklist import build_personalized_checklist
from ..journey.document_matcher import match_session_documents
from ..journey.orchestrator import JourneyOrchestrator
from ..languages import detect_query_style
from ..rag.pipeline import RAGPipeline
from .clarification import (
    get_ambiguous_clarification,
    get_compare_needs_two_docs,
    get_general_knowledge_notice,
    get_no_doc_uploaded_message,
    get_official_decision_refusal,
    get_unsupported_message,
)
from .context_manager import UnifiedContextManager
from .intent_router import route_request
from .models import UnifiedAssistantResult
from .policy_engine import get_approved_unavailable_message
from .response_builder import build_unified_result
from .source_selector import (
    answer_general_knowledge,
    query_approved_layer,
    query_user_documents,
)


def _format_active_documents(workspace_docs: list[dict[str, Any]], session_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for d in workspace_docs:
        fn = str(d.get("filename") or "")
        if not fn:
            continue
        seen.add(fn.lower())
        items.append(
            {
                "id": d.get("document_id"),
                "filename": fn,
                "format": d.get("detected_format"),
                "status": d.get("processing_status"),
                "source": "workspace",
                "warnings": d.get("warnings", []),
            }
        )
    for d in session_docs:
        fn = str(d.get("filename") or "")
        if not fn or fn.lower() in seen:
            continue
        seen.add(fn.lower())
        items.append(
            {
                "id": d.get("id"),
                "filename": fn,
                "format": d.get("file_type"),
                "status": d.get("verification_status", "UPLOADED"),
                "source": "session",
                "warnings": [],
            }
        )
    return items


class UnifiedAssistantOrchestrator:
    """Single orchestration entry point for every NAMI conversational turn."""

    def __init__(
        self,
        context_manager: UnifiedContextManager | None = None,
    ) -> None:
        self.context_manager = context_manager or UnifiedContextManager()

    def _build_journey_artifacts(
        self,
        *,
        session_id: str,
        journey: Any,
        state: Any,
        session_docs: list[dict[str, Any]],
        workspace_docs: list[dict[str, Any]],
        original_request: str,
        language: str,
        allow_synthetic_for_testing: bool,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
        if journey is None:
            return [], None, None

        # Merge document metadata safely for checklist matching (read-only view, never mutates DB)
        docs_for_match = list(session_docs)
        existing_names = {str(d.get("filename", "")).lower() for d in docs_for_match}
        for wd in workspace_docs:
            wname = str(wd.get("filename") or "")
            if wname and wname.lower() not in existing_names:
                docs_for_match.append(
                    {
                        "id": -1,
                        "filename": wname,
                        "file_type": wd.get("detected_format", "doc"),
                        "user_confirmed": False,
                        "verification_status": (
                            "UNREADABLE"
                            if wd.get("processing_status") in ("EXTRACTION_FAILED", "ENCRYPTED_PDF")
                            else "OCR_EXTRACTED"
                            if "ocr" in str(wd.get("extraction_method", "")).lower()
                            else "UPLOADED"
                        ),
                    }
                )
        evidence = match_session_documents(
            journey=journey,
            session_docs=docs_for_match,
            collected_facts=state.collected_facts if state else {},
            doc_excerpts={},
        )
        checklist, readiness = build_personalized_checklist(
            journey=journey,
            state=state,
            evidence_matches=evidence,
            allow_synthetic_for_testing=allow_synthetic_for_testing,
        )
        cf = build_case_file(
            session_id=session_id,
            journey=journey,
            state=state,
            session_docs=docs_for_match,
            evidence_matches=evidence,
            original_request=original_request,
            language=language,
            allow_synthetic_for_testing=allow_synthetic_for_testing,
        )
        case_summary = {
            "case_file_id": cf.case_file_id,
            "case_status": cf.case_status,
            "journey_id": cf.journey_id,
            "journey_version": cf.journey_version,
            "authority_disclaimer": cf.authority_disclaimer,
            "recommended_next_action": cf.recommendations.get("next_action"),
            "escalation_required": cf.recommendations.get("escalation_required", False),
            "mock_banner": cf.mock_application.mock_banner,
        }
        return [i.model_dump() for i in checklist], readiness.model_dump(), case_summary

    def handle_message(
        self,
        *,
        session_id: str,
        owner_id: str | None,
        question: str,
        selected_language: str,
        db: SessionStore,
        rag: RAGPipeline,
        journey_orchestrator: JourneyOrchestrator,
        audit: JourneyAuditStore | None = None,
        workspace_manager: WorkspaceManager | None = None,
        workspace_indexer: WorkspaceIndexer | None = None,
        explicit_workspace_id: str | None = None,
        simplify: bool = False,
        previous_answer: str | None = None,
        journey_id: str | None = None,
        ocr_text: str | None = None,
        allow_synthetic_for_testing: bool = False,
    ) -> UnifiedAssistantResult:
        reply_lang, is_hinglish = detect_query_style(question, selected_language)
        ctx = self.context_manager.build_context(
            session_id=session_id,
            owner_id=owner_id,
            language=reply_lang,
            db=db,
            journey_store=journey_orchestrator.state_store,
            workspace_manager=workspace_manager,
            explicit_workspace_id=explicit_workspace_id,
        )
        active_docs = _format_active_documents(ctx.workspace_docs, ctx.session_docs)
        decision = route_request(question, context=ctx, simplify=simplify)

        def _persist_meta() -> None:
            if owner_id:
                self.context_manager.save_turn_meta(
                    session_id=session_id,
                    owner_id=owner_id,
                    request_category=decision.category,
                    doc_names=ctx.all_doc_names,
                )

        # 1. Official eligibility / approval decision refusal
        if decision.category == "OFFICIAL_DECISION_REFUSAL":
            msg = get_official_decision_refusal(reply_lang)
            if audit:
                audit.record_event(
                    session_id=session_id,
                    owner_id=owner_id,
                    event_type="UNSUPPORTED_REQUEST_REFUSED",
                    source_layer="none",
                    refusal_reason=decision.refusal_reason or "Official eligibility decision refused.",
                )
            _persist_meta()
            return build_unified_result(
                answer=msg,
                reply_language=reply_lang,
                is_hinglish=is_hinglish,
                grounded=False,
                grounding_layer="none",
                request_category=decision.category,
                provider="policy-guardrail",
                next_action={"action_type": "REFUSE_OFFICIAL_DECISION", "message": msg},
                workspace_id=ctx.workspace_id,
                journey_id=ctx.active_journey_id,
                journey_stage=ctx.journey_stage,
                active_documents=active_docs,
            )

        # 2. Unsupported or ambiguous request -> safe refusal OR friendly clarification question
        if decision.category == "UNSUPPORTED_OR_AMBIGUOUS_QUERY":
            if decision.clarification_prompt:
                msg = decision.clarification_prompt
                clar_q = decision.clarification_prompt
            else:
                msg = get_unsupported_message(reply_lang)
                clar_q = None
            if audit and not clar_q:
                audit.record_event(
                    session_id=session_id,
                    owner_id=owner_id,
                    event_type="UNSUPPORTED_REQUEST_REFUSED",
                    source_layer="none",
                    refusal_reason=decision.refusal_reason or "Unsupported request.",
                )
            _persist_meta()
            return build_unified_result(
                answer=msg,
                reply_language=reply_lang,
                is_hinglish=is_hinglish,
                grounded=False,
                grounding_layer="none",
                request_category=decision.category,
                provider="assistant-router",
                clarification_question=clar_q,
                workspace_id=ctx.workspace_id,
                journey_id=ctx.active_journey_id,
                journey_stage=ctx.journey_stage,
                active_documents=active_docs,
            )

        # 3. General Knowledge / Educational query (strictly separate from official rules)
        if decision.category == "GENERAL_KNOWLEDGE_QUERY":
            ans, provider_used, rlang, hinglish = answer_general_knowledge(
                question=question,
                selected_language=selected_language,
                history=ctx.history,
                explain_level=decision.explain_level,
            )
            notice = get_general_knowledge_notice(rlang)
            _persist_meta()
            return build_unified_result(
                answer=ans,
                reply_language=rlang,
                is_hinglish=hinglish,
                grounded=False,
                grounding_layer="general_knowledge",
                request_category=decision.category,
                provider=provider_used,
                general_knowledge_notice=notice,
                workspace_id=ctx.workspace_id,
                journey_id=ctx.active_journey_id,
                journey_stage=ctx.journey_stage,
                active_documents=active_docs,
            )

        # 4. Multi-document analysis (compare / summarize / extract across uploaded workspace docs)
        if decision.category == "MULTI_DOCUMENT_ANALYSIS":
            if decision.multi_doc_action == "compare" and ctx.total_doc_count < 2:
                msg = get_compare_needs_two_docs(reply_lang)
                _persist_meta()
                return build_unified_result(
                    answer=msg,
                    reply_language=reply_lang,
                    is_hinglish=is_hinglish,
                    grounded=False,
                    grounding_layer="citizen_upload",
                    request_category=decision.category,
                    provider="assistant-router",
                    clarification_question=msg,
                    workspace_id=ctx.workspace_id,
                    active_documents=active_docs,
                )
            doc_res = query_user_documents(
                session_id=session_id,
                owner_id=owner_id,
                workspace_id=ctx.workspace_id,
                session_docs=ctx.session_docs,
                workspace_manager=workspace_manager,
                workspace_indexer=workspace_indexer,
                rag=rag,
                question=question,
                selected_language=selected_language,
                history=ctx.history,
                simplify=simplify,
                previous_answer=previous_answer,
                action=decision.multi_doc_action or "compare",
                extract_kind=decision.extract_kind,
                explain_level=decision.explain_level,
            )
            _persist_meta()
            return build_unified_result(
                answer=doc_res["answer"],
                reply_language=doc_res["reply_language"],
                is_hinglish=doc_res.get("is_hinglish", False),
                grounded=doc_res["grounded"],
                grounding_layer="citizen_upload",
                request_category=decision.category,
                provider=doc_res["provider"],
                citizen_sources=doc_res.get("citizen_sources", doc_res.get("sources", [])),
                workspace_id=ctx.workspace_id,
                active_documents=active_docs,
            )

        # 5. Single/Workspace user document query
        if decision.category == "USER_DOCUMENT_QUERY":
            if not ctx.has_any_docs:
                msg = get_no_doc_uploaded_message(reply_lang)
                _persist_meta()
                return build_unified_result(
                    answer=msg,
                    reply_language=reply_lang,
                    is_hinglish=is_hinglish,
                    grounded=False,
                    grounding_layer="citizen_upload",
                    request_category=decision.category,
                    provider="assistant-router",
                    clarification_question=msg,
                    workspace_id=ctx.workspace_id,
                    active_documents=active_docs,
                )
            doc_res = query_user_documents(
                session_id=session_id,
                owner_id=owner_id,
                workspace_id=ctx.workspace_id,
                session_docs=ctx.session_docs,
                workspace_manager=workspace_manager,
                workspace_indexer=workspace_indexer,
                rag=rag,
                question=question,
                selected_language=selected_language,
                history=ctx.history,
                simplify=simplify,
                previous_answer=previous_answer,
                action=(decision.multi_doc_action if decision.multi_doc_action in ("summarize", "extract") else None),
                extract_kind=decision.extract_kind,
                explain_level=decision.explain_level,
            )
            _persist_meta()
            return build_unified_result(
                answer=doc_res["answer"],
                reply_language=doc_res["reply_language"],
                is_hinglish=doc_res.get("is_hinglish", False),
                grounded=doc_res["grounded"],
                grounding_layer="citizen_upload",
                request_category=decision.category,
                provider=doc_res["provider"],
                citizen_sources=doc_res.get("citizen_sources", doc_res.get("sources", [])),
                workspace_id=ctx.workspace_id,
                active_documents=active_docs,
            )

        # 6. Dual-layer DOCUMENT_PLUS_SERVICE_QUERY (approved pack + citizen evidence, strictly separate)
        if decision.category == "DOCUMENT_PLUS_SERVICE_QUERY":
            # Layer 1: Approved pack ONLY
            approved_res = query_approved_layer(
                rag=rag,
                question=question,
                selected_language=selected_language,
                history=ctx.history,
                simplify=simplify,
                previous_answer=previous_answer,
            )
            # Layer 2: Citizen uploaded document evidence ONLY
            citizen_res = (
                query_user_documents(
                    session_id=session_id,
                    owner_id=owner_id,
                    workspace_id=ctx.workspace_id,
                    session_docs=ctx.session_docs,
                    workspace_manager=workspace_manager,
                    workspace_indexer=workspace_indexer,
                    rag=rag,
                    question=question,
                    selected_language=selected_language,
                    history=ctx.history,
                    simplify=simplify,
                    previous_answer=previous_answer,
                    explain_level=decision.explain_level,
                )
                if ctx.has_any_docs
                else None
            )
            # Run deterministic JourneyOrchestrator.handle_turn() (no LLM eligibility decisions!)
            j_res = journey_orchestrator.handle_turn(
                session_id=session_id,
                user_text=question,
                language=reply_lang,
                owner_id=owner_id,
                journey_id=journey_id or ctx.active_journey_id,
                ocr_text=ocr_text,
                allow_synthetic_for_testing=allow_synthetic_for_testing,
            )
            j_state = j_res.get("state")
            j_def = journey_orchestrator.get_journey(j_state.journey_id if j_state else (journey_id or ctx.active_journey_id))
            next_act = j_res["next_action"].model_dump() if j_res.get("next_action") else None
            chk_items, rd_sum, cf_sum = self._build_journey_artifacts(
                session_id=session_id,
                journey=j_def,
                state=j_state,
                session_docs=ctx.session_docs,
                workspace_docs=ctx.workspace_docs,
                original_request=question,
                language=reply_lang,
                allow_synthetic_for_testing=allow_synthetic_for_testing,
            )

            app_text = approved_res["answer"] if approved_res.get("grounded") else get_approved_unavailable_message(reply_lang)
            parts = [f"Official Approved Requirement:\n{app_text}"]
            if citizen_res:
                parts.append(f"From Your Uploaded Document:\n{citizen_res['answer']}")
            else:
                parts.append(f"From Your Uploaded Document:\n{get_no_doc_uploaded_message(reply_lang)}")
            if j_def and j_res.get("message"):
                parts.append(f"Next Step:\n{j_res['message']}")

            _persist_meta()
            return build_unified_result(
                answer="\n\n".join(parts),
                reply_language=reply_lang,
                is_hinglish=is_hinglish,
                grounded=bool(approved_res.get("grounded") or (citizen_res and citizen_res.get("grounded"))),
                grounding_layer="dual_layer",
                request_category=decision.category,
                provider=f"dual:{approved_res.get('provider', 'none')}",
                approved_sources=approved_res.get("approved_sources", []),
                citizen_sources=(citizen_res.get("citizen_sources", []) if citizen_res else []),
                next_action=next_act,
                checklist_items=chk_items,
                readiness_summary=rd_sum,
                case_file_summary=cf_sum,
                workspace_id=ctx.workspace_id,
                journey_id=(j_def.journey_id if j_def else ctx.active_journey_id),
                journey_stage=(j_state.current_stage if j_state else ctx.journey_stage),
                active_documents=active_docs,
            )

        # 7. CITIZEN_SERVICE_QUERY (approved pack ONLY + JourneyOrchestrator.handle_turn())
        j_res = journey_orchestrator.handle_turn(
            session_id=session_id,
            user_text=question,
            language=reply_lang,
            owner_id=owner_id,
            journey_id=journey_id or ctx.active_journey_id,
            ocr_text=ocr_text,
            allow_synthetic_for_testing=allow_synthetic_for_testing,
        )
        j_state = j_res.get("state")
        j_def = journey_orchestrator.get_journey(j_state.journey_id if j_state else (journey_id or ctx.active_journey_id))
        next_act = j_res["next_action"].model_dump() if j_res.get("next_action") else None
        chk_items, rd_sum, cf_sum = self._build_journey_artifacts(
            session_id=session_id,
            journey=j_def,
            state=j_state,
            session_docs=ctx.session_docs,
            workspace_docs=ctx.workspace_docs,
            original_request=question,
            language=reply_lang,
            allow_synthetic_for_testing=allow_synthetic_for_testing,
        )

        # Always check Layer 1 approved pack for official grounded explanations & citations
        approved_res = query_approved_layer(
            rag=rag,
            question=question,
            selected_language=selected_language,
            history=ctx.history,
            simplify=simplify,
            previous_answer=previous_answer,
        )

        if approved_res.get("grounded"):
            answer_text = approved_res["answer"]
            if j_def and j_res.get("message") and j_res.get("next_action") and j_res["next_action"].action_type in ("ASK_FACT", "CONFIRM_FACT", "SHOW_REVIEW"):
                answer_text = f"{answer_text}\n\n{j_res['message']}"
            grounding_layer = "approved_pack"
            grounded = True
            provider_used = approved_res.get("provider", "approved-rag")
        elif j_def is not None and j_res.get("message"):
            # Approved journey definition is active (fact collection / deterministic evaluation / checklist)
            answer_text = j_res["message"]
            grounding_layer = "approved_pack"
            grounded = True
            provider_used = "journey-orchestrator"
        else:
            # Neither approved docs nor approved journey exist -> safe unavailable disclosure (never guess!)
            answer_text = get_approved_unavailable_message(reply_lang)
            grounding_layer = "unavailable"
            grounded = False
            provider_used = approved_res.get("provider", "approved-rag")

        _persist_meta()
        return build_unified_result(
            answer=answer_text,
            reply_language=reply_lang,
            is_hinglish=is_hinglish,
            grounded=grounded,
            grounding_layer=grounding_layer,
            request_category=decision.category,
            provider=provider_used,
            approved_sources=approved_res.get("approved_sources", []),
            citizen_sources=[],
            next_action=next_act,
            checklist_items=chk_items,
            readiness_summary=rd_sum,
            case_file_summary=cf_sum,
            workspace_id=ctx.workspace_id,
            journey_id=(j_def.journey_id if j_def else ctx.active_journey_id),
            journey_stage=(j_state.current_stage if j_state else ctx.journey_stage),
            active_documents=active_docs,
        )
