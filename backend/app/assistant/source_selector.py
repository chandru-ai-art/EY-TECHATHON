"""Source Selector: calls Approved RAG, Uploaded Document Engine, or General AI independently.

Never merges approved service information with untrusted user uploads or general AI knowledge.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx

from ..config import settings
from ..document_intelligence.answer_engine import (
    answer_workspace_question,
    compare_workspace_documents,
    extract_structured_info,
    summarize_workspace_documents,
)
from ..document_intelligence.document_indexer import WorkspaceIndexer
from ..document_intelligence.workspace_manager import WorkspaceManager
from ..languages import detect_query_style, get_language
from ..models import SourceCitation
from ..rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

_GENERAL_SYSTEM_PROMPT = """You are NAMI, a calm, friendly, easy-to-understand AI assistant for everyday learners and Indian citizens.

STRICT RULES:
1. You are answering a GENERAL KNOWLEDGE or EDUCATIONAL question (science, programming, math, concepts, explanations).
2. Keep language simple, warm, clear, and concise (3-6 short sentences or simple bullet steps).
3. Reply in the EXACT same language the user used (English, Hindi, Tamil, Telugu, Kannada, Bengali, Marathi, Gujarati, Punjabi, or code-mix).
4. NEVER invent government scheme rules, eligibility criteria, official fees, deadlines, helpline numbers, or approval decisions.
5. If asked about an official government requirement, decline to guess and state that approved official documents are required.
"""

# Safe offline conceptual summaries when LLM_PROVIDER=local_extractive or external LLM is unavailable.
_LOCAL_CONCEPT_MAP: dict[str, str] = {
    "algorithm": (
        "An algorithm is a clear step-by-step set of instructions used to solve a problem, "
        "like a recipe for cooking. Computers follow algorithms to sort data, search information, "
        "or compute answers efficiently."
    ),
    "artificial intelligence": (
        "Artificial intelligence (AI) is computer software designed to perform tasks that usually "
        "need human thinking, such as understanding speech, recognizing images, or answering questions."
    ),
    "python": (
        "Python is a beginner-friendly programming language known for simple, readable code. "
        "It is widely used for web apps, automation, data analysis, and artificial intelligence."
    ),
    "photosynthesis": (
        "Photosynthesis is how green plants make their own food using sunlight, water, and carbon dioxide. "
        "During this process, plants release oxygen into the air."
    ),
    "recursion": (
        "Recursion is a programming technique where a function solves a big problem by calling itself "
        "on smaller pieces of the same problem until it reaches a simple stopping point."
    ),
    "binary search": (
        "Binary search finds an item in a sorted list by repeatedly checking the middle element "
        "and discarding half of the remaining items each step."
    ),
}


def answer_general_knowledge(
    question: str,
    selected_language: str = "en",
    history: list[dict[str, Any]] | None = None,
    explain_level: str = "default",
) -> tuple[str, str, str, bool]:
    """Generate a clearly labeled general educational explanation.

    Returns (answer, provider_name, reply_language, is_hinglish).
    """
    reply_lang, is_hinglish = detect_query_style(question, selected_language)
    lang_cfg = get_language(reply_lang)
    pref = settings.llm_provider

    style_note = {
        "simple": "Use very simple everyday words as if explaining to a beginner or elder.",
        "beginner": "Use beginner-friendly wording and one tiny example.",
        "step_by_step": "Explain in short numbered steps.",
        "technical": "Give a clear, accurate technical explanation.",
    }.get(explain_level, "Explain simply and clearly.")

    hist_lines = []
    for h in (history or [])[-4:]:
        role = "User" if h.get("role") == "user" else "NAMI"
        hist_lines.append(f"{role}: {str(h.get('content', ''))[:250]}")
    hist_block = "\n".join(hist_lines) if hist_lines else "None"

    prompt = (
        f"Reply in {lang_cfg.name_en} ({lang_cfg.name_native}).\n"
        f"Style: {style_note}\n"
        f"Recent conversation:\n{hist_block}\n\n"
        f"Question: {question}\n\nAnswer:"
    )

    if pref in ("auto", "gemini") and settings.gemini_api_key:
        candidates = [settings.gemini_model]
        for alt in ("gemini-3-flash-preview", "gemini-3.1-flash-lite"):
            if alt not in candidates:
                candidates.append(alt)
        payload = {
            "system_instruction": {"parts": [{"text": _GENERAL_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 650},
        }
        for model_name in candidates:
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            try:
                resp = httpx.post(
                    endpoint,
                    headers={"x-goog-api-key": settings.gemini_api_key},
                    json=payload,
                    timeout=25.0,
                )
                resp.raise_for_status()
                parts = resp.json()["candidates"][0]["content"]["parts"]
                txt = "".join(p.get("text", "") for p in parts).strip()
                if txt:
                    return txt, f"general:gemini:{model_name}", reply_lang, is_hinglish
            except Exception as exc:
                logger.warning("General AI Gemini model %s failed: %s", model_name, exc)

    if pref in ("auto", "openai") and settings.openai_api_key:
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                json={
                    "model": settings.openai_model,
                    "temperature": 0.3,
                    "max_tokens": 650,
                    "messages": [
                        {"role": "system", "content": _GENERAL_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=25.0,
            )
            resp.raise_for_status()
            txt = resp.json()["choices"][0]["message"]["content"].strip()
            if txt:
                return txt, f"general:openai:{settings.openai_model}", reply_lang, is_hinglish
        except Exception as exc:
            logger.warning("General AI OpenAI failed: %s", exc)

    # Honest local fallback without fabricating unknown facts
    low = question.lower()
    for key, explanation in _LOCAL_CONCEPT_MAP.items():
        if key in low or (key == "algorithm" and "algorithms" in low):
            return explanation, "general:local-reference", reply_lang, is_hinglish

    if reply_lang == "ta":
        msg = (
            "பொது அறிவுக்கான AI சேவை தற்போது இணைக்கப்படவில்லை. "
            "தயவுசெய்து உங்கள் ஆவணங்களைப் பதிவேற்றி கேள்வி கேளுங்கள், "
            "அல்லது பின்னர் மீண்டும் முயற்சிக்கவும்."
        )
    elif reply_lang == "hi":
        msg = (
            "सामान्य ज्ञान के लिए AI सेवा अभी उपलब्ध नहीं है। "
            "आप दस्तावेज़ अपलोड करके उनके आधार पर सवाल पूछ सकते हैं या बाद में फिर कोशिश कर सकते हैं।"
        )
    else:
        msg = (
            "Live general-knowledge AI is currently unavailable in local offline mode. "
            "You can upload a document and ask questions directly from it, or try again when connected."
        )
    return msg, "general:local-unavailable", reply_lang, is_hinglish


def query_approved_layer(
    rag: RAGPipeline,
    question: str,
    selected_language: str,
    history: list[dict[str, Any]],
    simplify: bool = False,
    previous_answer: str | None = None,
) -> dict[str, Any]:
    """Query strictly Layer 1 (`approved_pack`)."""
    return rag.answer_approved_question(
        question=question,
        selected_language=selected_language,
        history=history,
        simplify=simplify,
        previous_answer=previous_answer,
    )


def _ws_citations_to_source_citations(raw_cits: list[dict[str, Any]]) -> list[SourceCitation]:
    out: list[SourceCitation] = []
    for c in raw_cits:
        out.append(
            SourceCitation(
                document_name=str(c.get("document_name") or "document"),
                page=c.get("page"),
                section=c.get("location") or c.get("section"),
                excerpt=str(c.get("excerpt") or "")[:320],
                score=float(c.get("score") or 0.0),
                source_layer="citizen_upload",
                document_id=c.get("document_id"),
                version=c.get("element_type") or "upload",
            )
        )
    return out


def query_user_documents(
    *,
    session_id: str,
    owner_id: str | None,
    workspace_id: str | None,
    session_docs: list[dict[str, Any]],
    workspace_manager: WorkspaceManager | None,
    workspace_indexer: WorkspaceIndexer | None,
    rag: RAGPipeline,
    question: str,
    selected_language: str,
    history: list[dict[str, Any]],
    simplify: bool = False,
    previous_answer: str | None = None,
    action: str | None = None,
    extract_kind: str = "key_points",
    explain_level: str = "default",
) -> dict[str, Any]:
    """Query strictly Layer 2 (`citizen_upload`), preferring Universal Workspace if populated."""
    reply_lang, is_hinglish = detect_query_style(question, selected_language)

    # 1. Mode A Universal Workspace documents (handles PDF OCR, DOCX, PPTX, XLSX, JSON, Code, etc.)
    if workspace_id and owner_id and workspace_manager and workspace_indexer:
        ws_docs = workspace_manager.list_documents(workspace_id, owner_id)
        if ws_docs:
            if action == "compare":
                elements = workspace_manager.get_workspace_elements(workspace_id, owner_id)
                by_doc: dict[str, list[dict[str, Any]]] = {}
                for el in elements:
                    by_doc.setdefault(el["document_id"], []).append(el)
                res = compare_workspace_documents(by_doc, focus=question, language=reply_lang)
                cits = _ws_citations_to_source_citations(res.get("citations", []))
                return {
                    "answer": res["comparison"],
                    "reply_language": reply_lang,
                    "is_hinglish": is_hinglish,
                    "grounded": bool(cits),
                    "sources": cits,
                    "citizen_sources": cits,
                    "grounding_layer": "citizen_upload",
                    "provider": res.get("provider", "workspace-compare"),
                }

            if action == "summarize":
                elements = workspace_manager.get_workspace_elements(workspace_id, owner_id)
                res = summarize_workspace_documents(elements, style="short", language=reply_lang)
                cits = _ws_citations_to_source_citations(res.get("citations", []))
                return {
                    "answer": res["summary"],
                    "reply_language": reply_lang,
                    "is_hinglish": is_hinglish,
                    "grounded": bool(cits),
                    "sources": cits,
                    "citizen_sources": cits,
                    "grounding_layer": "citizen_upload",
                    "provider": res.get("provider", "workspace-summarize"),
                }

            if action == "extract":
                elements = workspace_manager.get_workspace_elements(workspace_id, owner_id)
                res = extract_structured_info(elements, extract_kind=extract_kind, language=reply_lang)
                cits = _ws_citations_to_source_citations(res.get("citations", []))
                return {
                    "answer": res["extracted"],
                    "reply_language": reply_lang,
                    "is_hinglish": is_hinglish,
                    "grounded": bool(cits),
                    "sources": cits,
                    "citizen_sources": cits,
                    "grounding_layer": "citizen_upload",
                    "provider": res.get("provider", "workspace-extract"),
                }

            hits = workspace_indexer.search_workspace(workspace_id, question, top_k=8)
            ocr_warns = [
                w
                for d in ws_docs
                for w in d.get("warnings", [])
                if "ocr" in str(w).lower() or "unclear" in str(w).lower()
            ]
            # Fallback to document overview when user asks broad summary/content question without overlapping terms
            if not hits and any(k in question.lower() for k in ("what is in", "what does this", "explain this", "overview", "என்ன உள்ளது", "क्या लिखा")):
                elements = workspace_manager.get_workspace_elements(workspace_id, owner_id)
                if elements:
                    res = summarize_workspace_documents(elements, style="short", language=reply_lang)
                    cits = _ws_citations_to_source_citations(res.get("citations", []))
                    return {
                        "answer": res["summary"],
                        "reply_language": reply_lang,
                        "is_hinglish": is_hinglish,
                        "grounded": bool(cits),
                        "sources": cits,
                        "citizen_sources": cits,
                        "grounding_layer": "citizen_upload",
                        "provider": res.get("provider", "workspace-summarize"),
                    }

            res = answer_workspace_question(
                question=question,
                retrieved_chunks=hits,
                language=reply_lang,
                explain_level=("simple" if simplify else explain_level),
                ocr_warnings=ocr_warns,
            )
            cits = _ws_citations_to_source_citations(res.get("citations", []))
            answer_text = res["answer"]
            if res.get("ocr_disclosure"):
                answer_text = f"{answer_text}\n\nNote: {res['ocr_disclosure']}"
            return {
                "answer": answer_text,
                "reply_language": reply_lang,
                "is_hinglish": is_hinglish,
                "grounded": bool(res.get("grounded")),
                "sources": cits,
                "citizen_sources": cits,
                "grounding_layer": "citizen_upload",
                "provider": res.get("provider", "workspace-rag"),
            }

    # 2. Legacy Phase B session_documents fallback
    doc_paths = [Path(d["stored_path"]) for d in session_docs if d.get("stored_path")]
    if doc_paths:
        return rag.answer_session_question(
            session_id=session_id,
            doc_paths=doc_paths,
            question=question,
            selected_language=selected_language,
            history=history,
            simplify=simplify,
            previous_answer=previous_answer,
        )

    lang_cfg = get_language(reply_lang)
    return {
        "answer": lang_cfg.not_found_message,
        "reply_language": reply_lang,
        "is_hinglish": is_hinglish,
        "grounded": False,
        "sources": [],
        "citizen_sources": [],
        "grounding_layer": "citizen_upload",
        "provider": "unified-no-doc",
    }
