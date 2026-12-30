"""Intelligent context-aware request router for NAMI Unified AI Assistant.

Classifies requests into internal processing categories across English, Hindi,
Tamil, Hinglish, Tanglish, and code-mixed utterances without exposing mode choices
to the user. Reuses `journey.intent.classify_intent` for service sub-intents.
"""

from __future__ import annotations

import re

from ..journey.intent import classify_intent as classify_journey_intent
from .clarification import get_ambiguous_clarification
from .models import RoutingDecision, UnifiedContext
from .policy_engine import enforce_policy, is_official_decision_request, touches_official_service_rules

_UNSUPPORTED_CUES = (
    "weather", "temperature outside", "cricket", "ipl", "live score", "football",
    "movie", "box office", "joke", "stock price", "bitcoin", "crypto", "recipe",
    "horoscope", "मौसम", "क्रिकेट", "जोक", "வானிலை", "கிரிக்கெட்", "ஜோக்",
)

_MULTI_DOC_CUES = (
    "compare", "difference between", "differences between", "both documents",
    "both files", "both pdfs", "all pdfs", "all documents", "all files",
    "all uploaded", "these documents", "these files", "two files", "two pdfs",
    "two excel", "together", "side by side", "vs ", "versus", "syllabus and question",
    "तुलना", "अंतर", "दोनों दस्तावेज़", "सभी पीडीएफ", "ஒப்பிடு", "வேறுபாடு", "இரண்டு ஆவண",
)

_DOC_PLUS_SERVICE_CUES = (
    "required for the scheme", "required for this scheme", "required for this service",
    "required for applying", "needed for the scheme", "needed for this service",
    "against the approved checklist", "against the checklist", "compare my available documents",
    "compare my documents against", "match my document", "check my document against",
    "does my uploaded", "is this uploaded document required", "is my uploaded",
    "is this document enough", "valid for this scheme", "contain the required information",
    "my uploaded certificate", "my certificate contain", "readiness",
    "चेकलिस्ट", "क्या यह दस्तावेज़ जरूरी", "आवश्यक जानकारी है", "இந்த ஆவணம் தேவையா",
    "அங்கீகரிக்கப்பட்ட பட்டியல்", "சான்றிதழில் தேவையான",
)

_DOCUMENT_CUES = (
    "this pdf", "my pdf", "the pdf", "uploaded pdf", "uploaded file", "uploaded document",
    "this document", "my document", "the document", "my documents", "these documents",
    "this file", "my file", "the file", "my notes", "these notes", "lecture notes",
    "my spreadsheet", "excel file", "excel sheet", "this sheet", "my slides", "this ppt",
    "this presentation", "my presentation", "this image", "this photo", "my photo",
    "this code", "my code", "this syllabus", "my syllabus", "question paper",
    "what is written", "written in", "summarize my", "summarize this", "summary of my",
    "explain this pdf", "explain this document", "explain this file", "explain my notes",
    "extract from", "find in my", "find in the document", "find important points",
    "key points in", "formulas in", "dates in", "tables in", "in this file",
    "in the uploaded", "in my upload", "from my document", "from the pdf",
    "this doc", "my doc", "the doc", "attached file", "attached document", "attachment",
    "பக்கம்", "இந்த ஆவணம்", "இந்த ஆவணத்தில்", "ஆவணத்தில் என்ன", "என் குறிப்பு", "சுருக்கம் செய்",
    "इस दस्तावेज़", "मेरा पीडीएफ", "मेरी पीडीएफ", "इस फाइल", "पेज पर", "मेरे नोट्स",
    "इसमें क्या लिखा", "இதில் என்ன", "indha pdf", "indha document", "en pdf",
    "is pdf", "is document", "mere notes", "meri file",
)

_DOC_LOCATION_RE = re.compile(
    r"\b(page\s*\d+|p\.\s*\d+|slide\s*\d+|sheet\s+[a-z0-9_]+|row\s*\d+|cell\s+[a-z]+\d+)\b",
    re.IGNORECASE,
)

_DOC_FOLLOWUP_RE = re.compile(
    r"^(and\s+)?(what about|explain|summarize|more on|details on|next|any|list)\b.{0,45}"
    r"(page|slide|sheet|formula|table|date|point|section|algorithm|that|it|this|simpler|simple)?",
    re.IGNORECASE,
)

_GENERAL_KNOWLEDGE_CUES = (
    "what is ", "what are ", "explain ", "teach me ", "define ", "meaning of ",
    "how does ", "why does ", "tell me about ", "who invented ", "who discovered ",
    "algorithm", "algorithms", "artificial intelligence", "machine learning",
    "python", "javascript", "java ", "c++", "programming", "photosynthesis",
    "gravity", "newton", "thermodynamics", "calculus", "binary search", "merge sort",
    "quick sort", "dynamic programming", "recursion", "big-o", "time complexity",
    "data structure", "database", "sql ", "neural network", "solar system",
    "blockchain", "html ", "css ", "react ", "api ", "what is ai", "what is ml",
    "என்றால் என்ன", "விளக்குங்கள்", "கற்றுக்கொடு", "ஒளிச்சேர்க்கை",
    "क्या है", "समझाओ", "सिखाओ", "प्रकाश संश्लेषण", "एल्गोरिदम", "पायथन",
    "kya hai", "samjhao", "sikhao", "enna endral", "sollunga",
)

_SERVICE_ACTION_CUES = (
    "i want to apply", "help me apply", "apply for", "service pathway",
    "scheme", "yojana", "yojna", "government service", "govt service",
    "approved requirement", "approved document", "official requirement",
    "checklist", "case file", "service readiness", "my readiness",
    "what documents are required", "which documents are required",
    "documents required", "documents needed", "required documents",
    "how do i apply", "how to apply", "application procedure",
    "fee", "fees", "deadline", "last date", "helpline",
    "eligibility", "ration card", "pm-kisan", "pm kisan", "ayushman", "pension",
    "आवेदन करना है", "योजना", "राशन कार्ड", "पेंशन", "पात्रता", "कागजात", "दस्तावेज़",
    "விண்ணப்பிக்க", "திட்டம்", "ரேஷன் கார்டு", "ஓய்வூதியம்", "தகுதி", "ஆவணங்கள்",
    "ration card kaise", "banwana hai", "apply panna", "scheme pathi",
)

_AMBIGUOUS_SHORT = {
    "hi", "hello", "hey", "namaste", "vanakkam", "help", "check", "check this",
    "tell me", "what about it", "what next", "this", "that", "info", "details",
    "explain", "ok", "okay", "hmm", "uh", "madad", "udavi",
}


def _infer_explain_level(text: str, simplify: bool) -> str:
    if simplify:
        return "simple"
    low = text.lower()
    if any(k in low for k in ("simple words", "very simple", "eli5", "simpler", "எளிமையாக", "सरल भाषा")):
        return "simple"
    if any(k in low for k in ("beginner", "for beginners", "start from scratch")):
        return "beginner"
    if any(k in low for k in ("step by step", "step-by-step", "steps")):
        return "step_by_step"
    if any(k in low for k in ("technical", "in depth", "detailed", "complexity")):
        return "technical"
    return "default"


def _infer_extract_kind(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("formula", "equation", "complexity", "big-o")):
        return "formulas"
    if any(k in low for k in ("date", "deadline", "timeline")):
        return "dates"
    if any(k in low for k in ("table", "row", "column")):
        return "tables"
    if any(k in low for k in ("mcq", "quiz", "practice question", "study question")):
        return "study_questions"
    return "key_points"


def _mentions_uploaded_filename(lowered: str, doc_names: list[str]) -> bool:
    for fn in doc_names:
        stem = fn.rsplit(".", 1)[0].lower()
        if fn.lower() in lowered or (len(stem) >= 4 and stem in lowered):
            return True
    return False


def _is_multi_doc_request(lowered: str, context: UnifiedContext) -> bool:
    if any(cue in lowered for cue in _MULTI_DOC_CUES):
        # Differentiate conceptual "difference between X and Y" (no docs) from doc comparison
        if "difference between" in lowered or "differences between" in lowered or " vs " in lowered or " versus " in lowered:
            mentions_doc = any(
                w in lowered for w in ("doc", "document", "file", "pdf", "sheet", "excel", "slide", "ppt", "note", "these", "both", "uploaded")
            ) or _mentions_uploaded_filename(lowered, context.all_doc_names)
            return mentions_doc
        return True
    return False


def _looks_like_doc_query(lowered: str, context: UnifiedContext) -> bool:
    if any(cue in lowered for cue in _DOCUMENT_CUES):
        return True
    if _DOC_LOCATION_RE.search(lowered):
        return True
    if _mentions_uploaded_filename(lowered, context.all_doc_names):
        return True
    return False


def _looks_like_service_query(lowered: str) -> bool:
    if touches_official_service_rules(lowered):
        return True
    if any(cue in lowered for cue in _SERVICE_ACTION_CUES):
        return True
    return False


def _looks_like_general_knowledge(lowered: str) -> bool:
    if any(cue in lowered for cue in _GENERAL_KNOWLEDGE_CUES):
        return True
    return False


def _is_checklist_or_case_file_request(lowered: str) -> bool:
    return any(
        kw in lowered
        for kw in (
            "checklist", "case file", "case-file", "readiness report",
            "download report", "my progress", "what is missing", "பட்டியல்", "चेकलिस्ट",
        )
    )


def route_request(
    question: str,
    context: UnifiedContext,
    simplify: bool = False,
) -> RoutingDecision:
    """Deterministically route a unified user turn to internal processing capabilities."""
    raw = (question or "").strip()
    lowered = raw.lower()
    explain_level = _infer_explain_level(raw, simplify=simplify)

    if not raw:
        return RoutingDecision(
            category="UNSUPPORTED_OR_AMBIGUOUS_QUERY",
            authority="NONE",
            reason="Empty request.",
            confidence=1.0,
            clarification_prompt=get_ambiguous_clarification(context.language),
        )

    # 1. Official eligibility / approval decision requests are ALWAYS refused.
    if is_official_decision_request(raw) or classify_journey_intent(raw) == "REQUEST_OFFICIAL_DECISION":
        return RoutingDecision(
            category="OFFICIAL_DECISION_REFUSAL",
            authority="NONE",
            reason="Official decision request must be refused deterministically.",
            confidence=1.0,
            refusal_reason="Official eligibility/approval decisions cannot be made by NAMI.",
        )

    # 2. Unsupported live/off-topic requests (weather, scores, stock price, etc.)
    if any(cue in lowered for cue in _UNSUPPORTED_CUES):
        return RoutingDecision(
            category="UNSUPPORTED_OR_AMBIGUOUS_QUERY",
            authority="NONE",
            reason="Out-of-scope live or entertainment request.",
            confidence=0.95,
            refusal_reason="Unsupported live/entertainment request.",
        )

    has_doc_cue = _looks_like_doc_query(lowered, context)
    has_service_cue = _looks_like_service_query(lowered)
    has_general_cue = _looks_like_general_knowledge(lowered)
    has_doc_plus_service = any(cue in lowered for cue in _DOC_PLUS_SERVICE_CUES)
    is_multi_doc = _is_multi_doc_request(lowered, context)
    wants_checklist = _is_checklist_or_case_file_request(lowered)

    # 3. Explicitly combined document + service requirement / readiness checklist query
    if has_doc_plus_service or (has_doc_cue and has_service_cue):
        return enforce_policy(
            raw,
            RoutingDecision(
                category="DOCUMENT_PLUS_SERVICE_QUERY",
                authority="DUAL_LAYER",
                reason="Request combines official service requirements with uploaded citizen document evidence.",
                confidence=0.92,
                needs_approved_pack=True,
                needs_user_documents=True,
                needs_journey_engine=True,
                explain_level=explain_level,
            ),
        )

    # 4. Multi-document analysis (compare / summarize all / extract across files)
    if is_multi_doc and not has_service_cue:
        action = "compare"
        if "summarize" in lowered or "summary" in lowered:
            action = "summarize"
        elif "extract" in lowered or "find " in lowered or "key points" in lowered:
            action = "extract"
        return enforce_policy(
            raw,
            RoutingDecision(
                category="MULTI_DOCUMENT_ANALYSIS",
                authority="CITIZEN_UPLOAD",
                reason="Request asks to compare or analyze multiple uploaded documents.",
                confidence=0.9,
                needs_user_documents=True,
                multi_doc_action=action,
                extract_kind=_infer_extract_kind(raw),
                explain_level=explain_level,
            ),
        )

    # 5. Checklist / case file / readiness progress directly triggers citizen service + journey
    if wants_checklist:
        return enforce_policy(
            raw,
            RoutingDecision(
                category="CITIZEN_SERVICE_QUERY",
                authority="APPROVED_PACK",
                reason="Request asks for service checklist, readiness progress, or case file.",
                confidence=0.92,
                needs_approved_pack=True,
                needs_user_documents=context.has_any_docs,
                needs_journey_engine=True,
                explain_level=explain_level,
            ),
        )

    # 6. Explicit citizen-service query (works with OR without uploaded files; overrides prior general turn!)
    if has_service_cue and not (has_general_cue and not touches_official_service_rules(raw)):
        return enforce_policy(
            raw,
            RoutingDecision(
                category="CITIZEN_SERVICE_QUERY",
                authority="APPROVED_PACK",
                reason="Request asks about a government scheme, service requirement, or application pathway.",
                confidence=0.9,
                needs_approved_pack=True,
                needs_user_documents=False,
                needs_journey_engine=True,
                explain_level=explain_level,
            ),
        )

    # 7. Explicit document query (notes, PDF, page/slide/sheet, filename)
    if has_doc_cue:
        multi_action = "ask"
        if any(k in lowered for k in ("summarize", "summary", "overview", "சுருக்கம்", "सारांश")):
            multi_action = "summarize"
        elif any(k in lowered for k in ("extract", "list formulas", "key points", "study question", "mcq")):
            multi_action = "extract"
        return enforce_policy(
            raw,
            RoutingDecision(
                category="USER_DOCUMENT_QUERY",
                authority="CITIZEN_UPLOAD",
                reason="Request targets user-uploaded document content.",
                confidence=0.9,
                needs_user_documents=True,
                multi_doc_action=multi_action,
                extract_kind=_infer_extract_kind(raw),
                explain_level=explain_level,
            ),
        )

    # 8. Explicit general knowledge / educational query (overrides prior service turn safely!)
    if has_general_cue:
        # Special case: if user says "Explain algorithms" while they uploaded an algorithm syllabus PDF
        # and explicitly had a document turn just before, keep document grounding when clearly referring to it
        if context.has_any_docs and context.last_request_category in ("USER_DOCUMENT_QUERY", "MULTI_DOCUMENT_ANALYSIS"):
            if any(w in lowered for w in ("this ", "that ", "its ", "it ")):
                return enforce_policy(
                    raw,
                    RoutingDecision(
                        category="USER_DOCUMENT_QUERY",
                        authority="CITIZEN_UPLOAD",
                        reason="Follow-up continues previous uploaded document discussion.",
                        confidence=0.82,
                        needs_user_documents=True,
                        multi_doc_action="ask",
                        explain_level=explain_level,
                    ),
                )
        return enforce_policy(
            raw,
            RoutingDecision(
                category="GENERAL_KNOWLEDGE_QUERY",
                authority="GENERAL_AI",
                reason="Educational / general knowledge request unrelated to official service rules.",
                confidence=0.86,
                needs_general_ai=True,
                explain_level=explain_level,
            ),
        )

    # 9. Very short/ambiguous utterance with no active pending fact question
    cleaned_key = re.sub(r"[?.!,]+$", "", lowered).strip()
    if cleaned_key in _AMBIGUOUS_SHORT and not (context.active_journey_id and (context.pending_missing_facts or context.pending_unresolved_facts)):
        return RoutingDecision(
            category="UNSUPPORTED_OR_AMBIGUOUS_QUERY",
            authority="NONE",
            reason="Short or ambiguous prompt lacks clear target.",
            confidence=0.7,
            clarification_prompt=get_ambiguous_clarification(context.language),
        )

    # 10. Context continuation — active journey collecting or confirming facts
    if context.active_journey_id and (context.pending_missing_facts or context.pending_unresolved_facts):
        return enforce_policy(
            raw,
            RoutingDecision(
                category="CITIZEN_SERVICE_QUERY",
                authority="APPROVED_PACK",
                reason="Turn continues active citizen service journey fact collection or confirmation.",
                confidence=0.84,
                needs_approved_pack=True,
                needs_user_documents=context.has_any_docs,
                needs_journey_engine=True,
                explain_level=explain_level,
            ),
        )

    # 11. Context continuation — follow-up about previously uploaded document(s)
    if context.has_any_docs and (
        context.last_request_category in ("USER_DOCUMENT_QUERY", "MULTI_DOCUMENT_ANALYSIS")
        or simplify
        or _DOC_FOLLOWUP_RE.search(lowered)
    ):
        return enforce_policy(
            raw,
            RoutingDecision(
                category="USER_DOCUMENT_QUERY",
                authority="CITIZEN_UPLOAD",
                reason="Follow-up continues previous uploaded document context.",
                confidence=0.8,
                needs_user_documents=True,
                multi_doc_action="ask",
                explain_level=explain_level,
            ),
        )

    # 12. Context continuation — follow-up in a service conversation
    if context.last_request_category in ("CITIZEN_SERVICE_QUERY", "DOCUMENT_PLUS_SERVICE_QUERY"):
        return enforce_policy(
            raw,
            RoutingDecision(
                category="CITIZEN_SERVICE_QUERY",
                authority="APPROVED_PACK",
                reason="Follow-up continues prior service conversation.",
                confidence=0.74,
                needs_approved_pack=True,
                needs_journey_engine=True,
                explain_level=explain_level,
            ),
        )

    # 13. Unclear short prompt with no context -> ask a friendly single clarification question
    if len(lowered.split()) <= 3:
        return RoutingDecision(
            category="UNSUPPORTED_OR_AMBIGUOUS_QUERY",
            authority="NONE",
            reason="Short utterance without clear topic or prior context.",
            confidence=0.65,
            clarification_prompt=get_ambiguous_clarification(context.language),
        )

    # 14. Default safe handling for non-official open questions: treat as ambiguous if uncertain,
    #     or general knowledge when clearly a question/request without service vocabulary.
    if "?" in raw or lowered.startswith(("how ", "why ", "can you ", "give me ", "list ", "write ")):
        return enforce_policy(
            raw,
            RoutingDecision(
                category="GENERAL_KNOWLEDGE_QUERY",
                authority="GENERAL_AI",
                reason="Open non-service question routed to general explanation engine.",
                confidence=0.62,
                needs_general_ai=True,
                explain_level=explain_level,
            ),
        )

    return RoutingDecision(
        category="UNSUPPORTED_OR_AMBIGUOUS_QUERY",
        authority="NONE",
        reason="Intent is ambiguous; requesting clarification instead of guessing.",
        confidence=0.55,
        clarification_prompt=get_ambiguous_clarification(context.language),
    )
