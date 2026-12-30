"""Simple, accessible multilingual clarifications and safe refusal messages."""

from __future__ import annotations

_OFFICIAL_DECISION_REFUSAL: dict[str, str] = {
    "en": (
        "I cannot make an official eligibility or approval decision. "
        "Only the authorized government office can officially approve or reject an application. "
        "I can help check what approved documents and information are usually needed."
    ),
    "hi": (
        "मैं पात्रता या मंजूरी का आधिकारिक निर्णय नहीं ले सकता। "
        "आवेदन स्वीकार या अस्वीकार करने का अधिकार केवल संबंधित सरकारी कार्यालय के पास है। "
        "मैं यह देखने में मदद कर सकता हूँ कि कौन से स्वीकृत दस्तावेज़ जरूरी हैं।"
    ),
    "ta": (
        "நான் அதிகாரப்பூர்வ தகுதி அல்லது ஒப்புதல் முடிவை எடுக்க முடியாது. "
        "விண்ணப்பத்தை அங்கீகரிக்கும் அதிகாரம் சம்பந்தப்பட்ட அரசு அலுவலகத்திற்கு மட்டுமே உள்ளது. "
        "அங்கீகரிக்கப்பட்ட ஆவணங்களைச் சரிபார்க்க நான் உதவ முடியும்."
    ),
}

_AMBIGUOUS_CLARIFICATION: dict[str, str] = {
    "en": (
        "Could you tell me a little more? You can ask about a government service, "
        "upload a document to explain, or ask a general question."
    ),
    "hi": (
        "कृपया थोड़ा और बताएं। आप किसी सरकारी सेवा के बारे में पूछ सकते हैं, "
        "दस्तावेज़ अपलोड कर सकते हैं, या कोई सामान्य सवाल पूछ सकते हैं।"
    ),
    "ta": (
        "தயவுசெய்து சற்று விளக்கமாகச் சொல்லுங்கள். அரசு சேவை பற்றி கேட்கலாம், "
        "ஆவணம் பதிவேற்றி விளக்கம் பெறலாம், அல்லது பொதுவான கேள்வி கேட்கலாம்."
    ),
}

_COMPARE_NEED_TWO_DOCS: dict[str, str] = {
    "en": "Please attach at least two documents so I can compare them for you.",
    "hi": "तुलना करने के लिए कृपया कम से कम दो दस्तावेज़ जोड़ें।",
    "ta": "ஒப்பிட்டுப் பார்க்க குறைந்தது இரண்டு ஆவணங்களை இணைக்கவும்.",
}

_NO_DOC_UPLOADED: dict[str, str] = {
    "en": (
        "I do not see an uploaded document in this chat yet. "
        "Please attach a PDF, Word file, photo, spreadsheet, or note and ask again."
    ),
    "hi": (
        "इस बातचीत में अभी कोई दस्तावेज़ नहीं जुड़ा है। "
        "कृपया PDF, Word, फोटो, या नोट जोड़कर फिर से पूछें।"
    ),
    "ta": (
        "இந்த உரையாடலில் இன்னும் எந்த ஆவணமும் இணைக்கப்படவில்லை. "
        "தயவுசெய்து PDF, Word, புகைப்படம் அல்லது குறிப்பை இணைத்து மீண்டும் கேளுங்கள்."
    ),
}

_GENERAL_NOTICE: dict[str, str] = {
    "en": "General explanation — not official government service guidance.",
    "hi": "सामान्य जानकारी — यह आधिकारिक सरकारी सेवा नियम नहीं है।",
    "ta": "பொதுவான விளக்கம் — இது அதிகாரப்பூர்வ அரசு சேவை விதி அல்ல.",
}

_UNSUPPORTED_REFUSAL: dict[str, str] = {
    "en": (
        "I can help explain your uploaded documents, share verified government service information "
        "when approved documents are available, or explain general learning topics. "
        "I cannot check live weather, scores, stock prices, or submit real applications."
    ),
    "hi": (
        "मैं आपके अपलोड किए गए दस्तावेज़ समझाने, उपलब्ध स्वीकृत सरकारी सेवा जानकारी देने, "
        "या पढ़ाई और सामान्य विषय समझाने में मदद कर सकता हूँ। "
        "मैं लाइव मौसम, स्कोर, शेयर भाव नहीं बता सकता और न ही असली आवेदन जमा कर सकता हूँ।"
    ),
    "ta": (
        "உங்கள் ஆவணங்களை விளக்கவும், அங்கீகரிக்கப்பட்ட அரசு சேவைத் தகவல்களை வழங்கவும், "
        "பொதுவான கல்வித் தலைப்புகளை விளக்கவும் நான் உதவ முடியும். "
        "வானிலை, ஸ்கோர், பங்கு விலை அல்லது நேரடி விண்ணப்பங்களை என்னால் செய்ய முடியாது."
    ),
}


def _pick(table: dict[str, str], language: str) -> str:
    return table.get(language, table["en"])


def get_official_decision_refusal(language: str) -> str:
    return _pick(_OFFICIAL_DECISION_REFUSAL, language)


def get_ambiguous_clarification(language: str) -> str:
    return _pick(_AMBIGUOUS_CLARIFICATION, language)


def get_compare_needs_two_docs(language: str) -> str:
    return _pick(_COMPARE_NEED_TWO_DOCS, language)


def get_no_doc_uploaded_message(language: str) -> str:
    return _pick(_NO_DOC_UPLOADED, language)


def get_general_knowledge_notice(language: str) -> str:
    return _pick(_GENERAL_NOTICE, language)


def get_unsupported_message(language: str) -> str:
    return _pick(_UNSUPPORTED_REFUSAL, language)
