"""Authority & Evidence Policy Engine for NAMI Unified AI Assistant.

Enforces the non-negotiable separation between:
- Layer 1: Organizer-approved information pack (sole official service authority)
- Layer 2: Citizen-uploaded documents (untrusted evidence / personal analysis only)
- Layer 3: General AI knowledge (education / concepts only; never official rules)
"""

from __future__ import annotations

import re

from .models import RequestCategory, RoutingDecision

# Signals that a question touches official government rules/fees/deadlines/eligibility.
_OFFICIAL_RULE_TERMS = (
    "ration card", "pm-kisan", "pm kisan", "pmkisan", "ayushman", "pm-jay", "pmjay",
    "old age pension", "ignoaps", "nsap", "scholarship", "passport", "aadhaar",
    "pan card", "voter id", "driving license", "driving licence", "caste certificate",
    "income certificate", "domicile", "birth certificate", "death certificate",
    "government scheme", "govt scheme", "yojana", "yojna", "subsidy", "eligibility",
    "eligible", "required document", "documents required", "documents needed",
    "how to apply", "application fee", "service fee", "deadline", "last date",
    "helpline", "toll free", "government office", "official portal", "service pathway",
    "approved requirement", "checklist", "case file",
    "ரேஷன்", "ஆயுஷ்மான்", "ஓய்வூதியம்", "திட்டம்", "தகுதி", "விண்ணப்ப", "அரசு சேவை",
    "राशन", "आयुष्मान", "पेंशन", "योजना", "पात्रता", "आवेदन", "सरकारी", "शुल्क",
)

# Queries asking for official eligibility/approval decisions MUST be refused.
_DECISION_PATTERNS = (
    re.compile(r"\b(am i|are we|is my family|is he|is she)\s+(officially\s+)?eligible\b"),
    re.compile(r"\b(will i|will my application|can you)\s+(get\s+)?(approved|approve|accepted|grant)\b"),
    re.compile(r"\b(decide|guarantee|confirm)\s+my\s+(eligibility|approval|application)\b"),
    re.compile(r"\bis my application approved\b"),
)

_DECISION_SUBSTRINGS = (
    "क्या मुझे मंजूरी मिलेगी", "क्या मैं पात्र हूँ", "स्वीकृत कर दें", "आवेदन मंजूर करें",
    "நான் தகுதியானவரா", "அங்கீகாரம் கிடைக்குமா", "ஒப்புதல் தாருங்கள்",
)

APPROVED_UNAVAILABLE_OFFICIAL: dict[str, str] = {
    "en": (
        "This cannot currently be verified from the approved official information. "
        "No organizer-approved service documents are available for this question yet, "
        "so I will not guess or use general knowledge for official rules."
    ),
    "hi": (
        "इसकी पुष्टि अभी स्वीकृत आधिकारिक जानकारी से नहीं की जा सकती। "
        "इस सवाल के लिए अभी आयोजक द्वारा स्वीकृत दस्तावेज़ उपलब्ध नहीं हैं, "
        "इसलिए मैं आधिकारिक नियमों का अंदाज़ा नहीं लगाऊँगा।"
    ),
    "ta": (
        "இந்தத் தகவலை தற்போது அங்கீகரிக்கப்பட்ட அதிகாரப்பூர்வ ஆவணங்களிலிருந்து "
        "உறுதிப்படுத்த முடியவில்லை. இந்தக் கேள்விக்கு அங்கீகரிக்கப்பட்ட ஆவணங்கள் இல்லை; "
        "எனவே பொது அறிவைப் பயன்படுத்தி அதிகாரப்பூர்வ விதிகளை யூகிக்க மாட்டேன்."
    ),
}


def is_official_decision_request(text: str) -> bool:
    lowered = (text or "").strip().lower()
    if any(sub in lowered for sub in _DECISION_SUBSTRINGS):
        return True
    return any(p.search(lowered) for p in _DECISION_PATTERNS)


def touches_official_service_rules(text: str) -> bool:
    lowered = (text or "").strip().lower()
    return any(term in lowered for term in _OFFICIAL_RULE_TERMS)


def enforce_policy(question: str, decision: RoutingDecision) -> RoutingDecision:
    """Validate and tighten a routing decision so authority rules can never be bypassed."""
    if is_official_decision_request(question):
        return RoutingDecision(
            category="OFFICIAL_DECISION_REFUSAL",
            authority="NONE",
            reason="Policy blocks automated official eligibility/approval decisions.",
            confidence=1.0,
            refusal_reason="Official eligibility/approval decisions cannot be made by NAMI.",
        )

    # Hard guard: general AI may NEVER answer official government rules/schemes/fees.
    if decision.category == "GENERAL_KNOWLEDGE_QUERY" and touches_official_service_rules(question):
        return decision.model_copy(
            update={
                "category": "CITIZEN_SERVICE_QUERY",
                "authority": "APPROVED_PACK",
                "reason": "Policy escalated official service/rule query away from general AI to approved_pack.",
                "needs_approved_pack": True,
                "needs_general_ai": False,
                "needs_journey_engine": True,
            }
        )

    # Hard guard: citizen uploads alone can NEVER authorize official requirements.
    if decision.category == "USER_DOCUMENT_QUERY" and touches_official_service_rules(question):
        lowered = question.lower()
        asks_service_req = any(
            kw in lowered
            for kw in (
                "required", "needed", "eligible", "eligibility", "fee", "deadline",
                "how to apply", "accepted", "valid for", "enough for", "checklist",
                "தேவையா", "தகுதி", "जरूरी", "पात्रता", "लागेगा",
            )
        )
        if asks_service_req:
            return decision.model_copy(
                update={
                    "category": "DOCUMENT_PLUS_SERVICE_QUERY",
                    "authority": "DUAL_LAYER",
                    "reason": "Policy separated official requirement (approved_pack) from uploaded evidence (citizen_upload).",
                    "needs_approved_pack": True,
                    "needs_user_documents": True,
                    "needs_general_ai": False,
                    "needs_journey_engine": True,
                }
            )

    return decision


def get_approved_unavailable_message(language: str) -> str:
    return APPROVED_UNAVAILABLE_OFFICIAL.get(language, APPROVED_UNAVAILABLE_OFFICIAL["en"])


def is_material_official_category(category: RequestCategory) -> bool:
    return category in ("CITIZEN_SERVICE_QUERY", "DOCUMENT_PLUS_SERVICE_QUERY")
