"""Context-aware structured intent classifier for NAMI Citizen Journey Engine.

Classifies application intents (NOT service eligibility) across English, Hindi,
Tamil, and code-mixed speech/text while respecting existing journey state.
"""

from __future__ import annotations

from .schema import IntentType, JourneyState

_OFFICIAL_DECISION_CUES = (
    "am i eligible", "will i get approved", "approve my application",
    "guarantee", "officially eligible", "decide my eligibility",
    "is my application approved", "can you approve", "confirm my approval",
    "क्या मुझे मंजूरी मिलेगी", "क्या मैं पात्र हूँ", "स्वीकृत कर दें",
    "நான் தகுதியானவரா", "அங்கீகாரம் கிடைக்குமா", "ஒப்புதல் தாருங்கள்",
)

_REQUEST_SUMMARY_CUES = (
    "summary", "summarize", "recap", "what have you collected",
    "all my details", "show my details", "सारांश", "சுருக்கம்",
)

_REVIEW_PROGRESS_CUES = (
    "progress", "status", "what is missing", "what next", "next step",
    "checklist", "ready", "स्थिति", "क्या बाकी है", "அடுத்த படி", "என்ன மீதி",
)

_PROVIDE_DOCUMENT_CUES = (
    "i uploaded", "uploaded my", "here is my document", "my pdf", "my photo",
    "my image", "attached", "मैंने अपलोड", "பதிவேற்றியுள்ளேன்",
)

_ASK_DOC_REQ_CUES = (
    "what documents", "which documents", "documents required", "documents needed",
    "paperwork", "proof needed", "कौन से कागजात", "दस्तावेज़", "என்ன ஆவணங்கள்",
)

_ASK_SERVICE_REQ_CUES = (
    "eligibility criteria", "requirement", "rules", "how to apply",
    "service details", "conditions", "patrata", "पात्रता", "नियम", "தகுதி", "விதிகள்",
)

_CLARIFY_CUES = (
    "yes", "correct", "no,", "actually", "sorry i meant", "change it",
    "wrong", "not that", "correction", "हाँ", "सही है", "गलत", "ஆம்", "சரி", "தவறு",
)

_START_JOURNEY_CUES = (
    "help me apply", "start application", "i want to apply", "begin journey",
    "guide me", "apply for", "आवेदन करना है", "शुरू करें", "விண்ணப்பிக்க வேண்டும்",
)

_UNSUPPORTED_CUES = (
    "weather", "cricket", "ipl", "movie", "song", "joke", "stock price",
    "bitcoin", "recipe", "football", "मौसम", "क्रिकेट", "வானிலை", "கிரிக்கெட்",
)


def classify_intent(
    text: str,
    state: JourneyState | None = None,
    has_uploaded_document: bool = False,
) -> IntentType:
    """Classify the citizen's current turn intent with conversation context."""
    lowered = (text or "").strip().lower()
    if not lowered:
        return "UNSUPPORTED_REQUEST"

    if any(cue in lowered for cue in _UNSUPPORTED_CUES):
        return "UNSUPPORTED_REQUEST"

    if any(cue in lowered for cue in _OFFICIAL_DECISION_CUES):
        return "REQUEST_OFFICIAL_DECISION"

    if any(cue in lowered for cue in _REQUEST_SUMMARY_CUES):
        return "REQUEST_SUMMARY"

    if any(cue in lowered for cue in _REVIEW_PROGRESS_CUES):
        return "REVIEW_PROGRESS"

    if has_uploaded_document or any(cue in lowered for cue in _PROVIDE_DOCUMENT_CUES):
        return "PROVIDE_DOCUMENT"

    if any(cue in lowered for cue in _ASK_DOC_REQ_CUES):
        return "ASK_DOCUMENT_REQUIREMENT"

    if any(cue in lowered for cue in _ASK_SERVICE_REQ_CUES):
        return "ASK_SERVICE_REQUIREMENT"

    if any(cue in lowered for cue in _START_JOURNEY_CUES):
        return "START_JOURNEY"

    # Context-aware continuation when a journey is actively collecting or confirming facts
    if state is not None and state.journey_id is not None:
        if state.current_stage == "NEEDS_CLARIFICATION" or any(
            cue in lowered for cue in _CLARIFY_CUES
        ):
            return "CLARIFY_INFORMATION"
        if state.current_stage in ("FACT_COLLECTION", "INTENT_IDENTIFIED", "REQUIREMENT_EVALUATION"):
            return "PROVIDE_INFORMATION"

    return "ASK_SERVICE_REQUIREMENT"
