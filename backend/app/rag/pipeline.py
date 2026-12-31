"""End-to-end grounded RAG pipeline with multilingual & code-mix query expansion."""

from __future__ import annotations

import logging
import re
import shutil
import threading
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import settings
from ..languages import detect_query_style, get_language
from ..models import SourceCitation
from .document_loader import (
    SUPPORTED_EXTENSIONS,
    DocumentChunk,
    load_document_chunks,
    read_document_preview,
)
from .llm import generate_grounded_answer, get_active_llm_name
from .vector_store import _STOP_WORDS, HybridVectorStore, _tokenize, create_vector_store

logger = logging.getLogger(__name__)

# Scheme/entity-specific multilingual expansions (9 languages + Hinglish/transliterations).
# Generic action/intent words (apply, fee, documents, status, aadhaar, etc.) MUST stay OUT
# of this dictionary so they can never establish grounding on their own.
ENTITY_EXPANSIONS: dict[str, str] = {
    # --- Ration Card / NFSA / ONORC ---
    "ration": "ration card nfsa onorc food grain fair price shop राशन कार्ड",
    "nfsa": "ration card nfsa food security act subsidized grain राशन कार्ड",
    "onorc": "one nation one ration card onorc fair price shop राशन कार्ड",
    "fair price": "fair price shop ration card food grain राशन दुकान",
    "grain": "food grain rice wheat ration card nfsa अनाज राशन",
    "wheat": "food grain rice wheat ration card nfsa अनाज राशन",
    "rice": "food grain rice wheat ration card nfsa अनाज राशन",
    "राशन": "ration card nfsa food grain राशन कार्ड",
    "रेशन": "ration card nfsa food grain राशन कार्ड",
    "अनाज": "ration card nfsa food grain rice wheat राशन",
    "ரேஷன்": "ration card nfsa food grain",
    "రేషన్": "ration card nfsa food grain",
    "ರೇಷನ್": "ration card nfsa food grain",
    "রেশন": "ration card nfsa food grain",
    "રેશન": "ration card nfsa food grain",
    "ਰਾਸ਼ਨ": "ration card nfsa food grain",
    # --- PM-KISAN / Farmer Scheme ---
    "kisan": "pm-kisan samman nidhi farmer 6000 installment ekyc किसान",
    "pmkisan": "pm-kisan samman nidhi farmer 6000 installment ekyc किसान",
    "pm kisan": "pm-kisan samman nidhi farmer 6000 installment ekyc किसान",
    "pm-kisan": "pm-kisan samman nidhi farmer 6000 installment ekyc किसान",
    "samman nidhi": "pm-kisan samman nidhi farmer 6000 installment किसान",
    "farmer": "pm-kisan samman nidhi landholding farmer 6000 installment किसान",
    "farmers": "pm-kisan samman nidhi landholding farmer 6000 installment किसान",
    "landholding": "pm-kisan samman nidhi farmer 6000 installment",
    "kist": "pm-kisan installment payment status 2000 किस्त",
    "ekyc": "pm-kisan e-kyc otp biometric verification pmkisan",
    "e-kyc": "pm-kisan e-kyc otp biometric verification pmkisan",
    "6000": "pm-kisan samman nidhi 6000 farmer installment 2000",
    "किसान": "pm-kisan samman nidhi farmer 6000 installment ekyc",
    "किस्त": "pm-kisan installment payment status 2000 pm kisan",
    "விவசாயி": "pm-kisan samman nidhi farmer 6000 installment",
    "விவசாய": "pm-kisan samman nidhi farmer 6000 installment",
    "கிசான்": "pm-kisan samman nidhi farmer 6000 installment ekyc",
    "రైతు": "pm-kisan samman nidhi farmer 6000 installment",
    "కిసాన్": "pm-kisan samman nidhi farmer 6000 installment ekyc",
    "ರೈತ": "pm-kisan samman nidhi farmer 6000 installment",
    "ಕಿಸಾನ್": "pm-kisan samman nidhi farmer 6000 installment ekyc",
    "কৃষক": "pm-kisan samman nidhi farmer 6000 installment",
    "কিষাণ": "pm-kisan samman nidhi farmer 6000 installment ekyc",
    "शेतकरी": "pm-kisan samman nidhi farmer 6000 installment",
    "ખેડૂત": "pm-kisan samman nidhi farmer 6000 installment",
    "કિસાન": "pm-kisan samman nidhi farmer 6000 installment ekyc",
    "ਕਿਸਾਨ": "pm-kisan samman nidhi farmer 6000 installment ekyc",
    # --- Ayushman Bharat / PM-JAY / Health Card ---
    "ayushman": "ayushman bharat pm-jay health card 5 lakh hospital cashless आयुष्मान",
    "pmjay": "ayushman bharat pm-jay health card 5 lakh hospital cashless आयुष्मान",
    "pm jay": "ayushman bharat pm-jay health card 5 lakh hospital cashless आयुष्मान",
    "pm-jay": "ayushman bharat pm-jay health card 5 lakh hospital cashless आयुष्मान",
    "arogya": "ayushman bharat pm-jay jan arogya health card 5 lakh",
    "health card": "ayushman bharat pm-jay health card 5 lakh hospital cashless",
    "cashless": "ayushman bharat pm-jay cashless hospital treatment 5 lakh",
    "hospitalization": "ayushman bharat pm-jay hospital cashless treatment 5 lakh",
    "hospital": "ayushman bharat pm-jay hospital empanelled cashless mitra",
    "ilaj": "ayushman bharat pm-jay hospital cashless treatment health card इलाज",
    "aspatal": "ayushman bharat pm-jay hospital empanelled cashless mitra अस्पताल",
    "swasthya": "ayushman bharat pm-jay health card hospital 5 lakh",
    "आयुष्मान": "ayushman bharat pm-jay health card 5 lakh hospital cashless",
    "इलाज": "ayushman bharat pm-jay hospital cashless treatment health card",
    "अस्पताल": "ayushman bharat pm-jay hospital empanelled cashless mitra",
    "स्वास्थ्य": "ayushman bharat pm-jay health card hospital 5 lakh",
    "आरोग्य": "ayushman bharat pm-jay health card 5 lakh hospital",
    "ஆயுஷ்மான்": "ayushman bharat pm-jay health card 5 lakh hospital",
    "ఆయుష్మాన్": "ayushman bharat pm-jay health card 5 lakh hospital",
    "ಆಯುಷ್ಮಾನ್": "ayushman bharat pm-jay health card 5 lakh hospital",
    "আয়ুষ্মান": "ayushman bharat pm-jay health card 5 lakh hospital",
    "આયુષ્માન": "ayushman bharat pm-jay health card 5 lakh hospital",
    "ਆਯੁਸ਼ਮਾਨ": "ayushman bharat pm-jay health card 5 lakh hospital",
    # --- Old Age Pension / IGNOAPS / Senior Citizen ---
    "pension": "old age pension ignoaps nsap senior citizen 60 bpl jeevan pramaan पेंशन",
    "ignoaps": "old age pension ignoaps nsap senior citizen 60 bpl",
    "nsap": "old age pension ignoaps nsap senior citizen",
    "old age": "old age pension ignoaps senior citizen 60 bpl पेंशन",
    "jeevan pramaan": "life certificate jeevan pramaan november pension",
    "jeevan": "life certificate jeevan pramaan november pension",
    "life certificate": "life certificate jeevan pramaan november pension",
    "budhapa": "old age pension ignoaps senior citizen 60 bpl पेंशन",
    "vridhavastha": "old age pension ignoaps senior citizen 60 bpl पेंशन",
    "bujurg": "old age pension ignoaps senior citizen bpl monthly पेंशन",
    "पेंशन": "old age pension ignoaps senior citizen 60 bpl",
    "पेन्शन": "old age pension ignoaps senior citizen 60 bpl",
    "वृद्धावस्था": "old age pension ignoaps senior citizen 60 bpl",
    "वृद्धापकाळ": "old age pension ignoaps senior citizen 60 bpl",
    "बुजुर्ग": "old age pension ignoaps senior citizen bpl monthly पेंशन",
    "जीवन प्रमाण": "life certificate jeevan pramaan november pension",
    "ஓய்வூதியம்": "old age pension senior citizen ignoaps",
    "முதியோர்": "old age pension senior citizen ignoaps 60",
    "పెన్షన్": "old age pension senior citizen ignoaps",
    "వృద్ధాప్య": "old age pension senior citizen ignoaps",
    "ಪಿಂಚಣಿ": "old age pension senior citizen ignoaps",
    "ವೃದ್ಧಾಪ್ಯ": "old age pension senior citizen ignoaps",
    "ভাতা": "old age pension senior citizen ignoaps",
    "বার্ধক্য": "old age pension senior citizen ignoaps",
    "પેન્શન": "old age pension senior citizen ignoaps",
    "વૃદ્ધાવસ્થા": "old age pension senior citizen ignoaps",
    "ਪੈਨਸ਼ਨ": "old age pension senior citizen ignoaps",
    "ਬੁਢਾਪਾ": "old age pension senior citizen ignoaps",
}

# Generic intent expansions ONLY boost ranking AFTER an entity match or active follow-up context.
INTENT_EXPANSIONS: dict[str, str] = {
    "banwana": "how to apply step-by-step online offline csc आवेदन तरीका",
    "banaye": "how to apply step-by-step online offline csc आवेदन तरीका",
    "बनवाना": "how to apply step-by-step online offline csc आवेदन तरीका",
    "बनवाएँ": "how to apply step-by-step online offline csc आवेदन तरीका",
    "apply": "how to apply step-by-step online offline csc registration आवेदन",
    "kagaz": "required documents aadhaar proof certificate जरूरी कागजात दस्तावेज़",
    "kagazat": "required documents aadhaar proof certificate जरूरी कागजात दस्तावेज़",
    "कागजात": "required documents aadhaar proof certificate जरूरी कागजात दस्तावेज़",
    "कागदपत्रे": "required documents aadhaar proof certificate जरूरी कागजात दस्तावेज़",
    "दस्तावेज़": "required documents aadhaar proof certificate जरूरी कागजात दस्तावेज़",
    "documents": "required documents aadhaar card proof certificate जरूरी कागजात",
    "document": "required documents aadhaar card proof certificate जरूरी कागजात",
    "ஆவணங்கள்": "required documents proof certificate",
    "పత్రాలు": "required documents proof certificate",
    "ದಾಖಲೆಗಳು": "required documents proof certificate",
    "কাগজ": "required documents proof certificate",
    "કાગળો": "required documents proof certificate",
    "ਕਾਗਜ਼": "required documents proof certificate",
    "fee": "fees cost charge processing time फ्री फीस",
    "fees": "fees cost charge processing time फ्री फीस",
    "फीस": "fees cost charge free processing time",
    "paisa": "amount rupees payment installment free fee पैसा",
    "पैसा": "amount rupees payment installment free fee",
    "helpline": "helpline toll-free number portal grievance support हेल्पलाइन",
    "हेल्पलाइन": "helpline toll-free number portal support",
    "patrata": "eligibility who is eligible criteria पात्रता",
    "पात्रता": "eligibility who is eligible criteria",
    "தகுதி": "eligibility criteria",
    "eligible": "eligibility who is eligible criteria age income",
    "eligibility": "eligibility who is eligible criteria age income",
    "status": "check status tracking acknowledgement payment",
}

# Backwards-compatible combined reference map
MULTILINGUAL_EXPANSIONS: dict[str, str] = {**ENTITY_EXPANSIONS, **INTENT_EXPANSIONS}

TOPIC_KEYS: set[str] = set(ENTITY_EXPANSIONS.keys())

FOLLOWUP_CUES = {
    "aur", "iska", "iski", "iske", "woh", "uske", "is", "it", "its", "this", "that",
    "fees", "fee", "documents", "document", "kagaz", "kagazat", "helpline", "number",
    "status", "time", "days", "offline", "online", "csc", "age", "umar", "eligibility",
    "eligible", "apply", "cost", "process", "portal", "benefit", "benefits",
    "कागजात", "कागदपत्रे", "फीस", "समय", "हेल्पलाइन", "पात्रता", "और", "इसका", "इसकी", "इसमें",
    "ஆவணங்கள்", "தகுதி", "పత్రాలు", "ದಾಖಲೆಗಳು", "কাগজ", "કાગળો", "ਕਾਗਜ਼",
}

# Generic civic/question words that must NOT independently pass grounding coverage.
_GENERIC_CIVIC_WORDS = set(INTENT_EXPANSIONS.keys()) | {
    "card", "cards", "scheme", "schemes", "yojana", "yojna", "plan", "portal", "app",
    "certificate", "certificates", "correction", "proof", "id",
    "online", "offline", "government", "govt", "sarkar", "sarkari", "india", "indian",
    "bharat", "state", "central", "number", "toll", "free", "muft", "cost", "price",
    "charge", "charges", "money", "rupees", "rs", "lakh", "year", "yearly", "month",
    "monthly", "time", "days", "processing", "check", "track", "tracking", "process",
    "step", "steps", "method", "way", "form", "register", "registration", "renewal",
    "renew", "new", "make", "open", "get", "take", "applying", "application", "service",
    "services", "benefit", "benefits", "details", "detail", "info", "information",
    "about", "needed", "required", "require", "need", "criteria", "rules", "rule",
    "guide", "help", "support", "contact", "office", "center", "centre", "csc",
    "submit", "upload", "download", "verify", "verification", "hi", "hello", "hey",
    "namaste", "thanks", "thank", "bye", "ok", "okay", "good", "after", "aged",
    "senior", "citizen", "citizens", "years", "age", "old", "people", "family",
    "families", "account", "bank", "payment", "pay", "paid", "subsidized", "subsidy",
    "tell", "send", "pm", "karen", "karni", "karne", "lagega", "lagenge", "lagte",
    "banta", "banti", "milte", "milta", "milti", "milega", "paise", "ke", "liye",
    "कार्ड", "योजना", "सरकार", "सरकारी", "भारत", "आवेदन", "ऑनलाइन", "ऑफलाइन",
    "नंबर", "जानकारी", "तरीका", "प्रक्रिया", "नियम", "लाभ", "साल", "महीने", "पैसे",
    "मिलेगा", "मिलते", "मिलता", "लगेंगे", "लगते", "चाहिए", "बनवाएं", "बनवाएँ",
    "बनाने", "अप्लाई", "करें", "कितने", "कितनी", "कैसे", "हर", "की", "के",
    "इसकी", "इसमें", "इसका", "उनका", "उनकी", "उसका", "उसकी", "उसमें",
    "கார்டு", "కార్డు", "ಕಾರ್ಡ್", "কার্ড", "કાર્ડ", "ਕਾਰਡ",
}

_WORD_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_session_id(session_id: str) -> str:
    """Validate session_id against the app's legitimate ID format to block traversal."""
    if not session_id or not isinstance(session_id, str):
        raise ValueError("Invalid session ID.")
    cleaned = session_id.strip()
    if not SESSION_ID_RE.fullmatch(cleaned):
        raise ValueError("Invalid session ID format.")
    return cleaned


def resolve_session_dir(base_dir: Path, session_id: str) -> Path:
    """Resolve session_<id> inside base_dir and strictly enforce directory containment."""
    sid = validate_session_id(session_id)
    base_resolved = base_dir.resolve()
    target = (base_resolved / f"session_{sid}").resolve()
    if base_resolved not in target.parents or target == base_resolved:
        raise ValueError("Session path escapes base directory.")
    return target

# Normalize expansion dictionary keys to NFC so macOS/iOS keyboards match consistently
ENTITY_EXPANSIONS = {unicodedata.normalize("NFC", k): v for k, v in ENTITY_EXPANSIONS.items()}
INTENT_EXPANSIONS = {unicodedata.normalize("NFC", k): v for k, v in INTENT_EXPANSIONS.items()}
TOPIC_KEYS = set(ENTITY_EXPANSIONS.keys())


def _is_ascii_word(s: str) -> bool:
    return all(ord(ch) < 128 for ch in s)


def _normalize_text(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text)
    lowered = nfc.lower().replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", lowered).strip()


def _match_expansion_map(
    text: str, tokens: list[str], mapping: dict[str, str]
) -> tuple[list[str], list[str]]:
    """Match tokens and multi-word/hyphenated phrases against an expansion map.

    For non-ASCII (Indic) keys of length >= 4, allows prefix matching so inflected
    forms (e.g., `কিষাণের` -> `কিষাণ`, `बुजुर्गों` -> `बुजुर्ग`, `ರೈತರಿಗೆ` -> `ರೈತ`) match cleanly.
    """
    norm = _normalize_text(text)
    norm_spaced = norm.replace("-", " ")
    matched_keys: list[str] = []
    expansions: list[str] = []
    seen_keys: set[str] = set()

    def add(key: str) -> None:
        if key not in seen_keys:
            seen_keys.add(key)
            matched_keys.append(key)
            expansions.append(mapping[key])

    for tok in tokens:
        if tok in mapping:
            add(tok)
            continue
        if not _is_ascii_word(tok) and len(tok) >= 4:
            for key in mapping:
                if (
                    " " not in key
                    and "-" not in key
                    and not _is_ascii_word(key)
                    and len(key) >= 4
                    and tok.startswith(key)
                ):
                    add(key)
                    break

    for key in mapping:
        if " " in key or "-" in key:
            k_spaced = key.replace("-", " ")
            pattern_a = r"(?<![\w\u0900-\u0DFF])" + re.escape(key) + r"(?![\w\u0900-\u0DFF])"
            pattern_b = r"(?<![\w\u0900-\u0DFF])" + re.escape(k_spaced) + r"(?![\w\u0900-\u0DFF])"
            if re.search(pattern_a, norm) or re.search(pattern_b, norm_spaced):
                add(key)

    return matched_keys, expansions


def _extract_distinctive_terms(text: str) -> list[str]:
    """Return unexpanded query content terms excluding stopwords and generic civic words."""
    norm = _normalize_text(text)
    tokens = _WORD_RE.findall(norm)
    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if len(tok) <= 1:
            continue
        if tok in _STOP_WORDS or tok in _GENERIC_CIVIC_WORDS:
            continue
        if tok.isdigit() and len(tok) <= 2:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


NO_DOC_MESSAGES: dict[str, str] = {
    "ta": "தயவுசெய்து முதலில் உங்கள் ஆவணத்தை (PDF, DOCX, TXT அல்லது படம்) பதிவேற்றவும்.",
    "hi": "कृपया पहले अपना दस्तावेज़ (PDF, DOCX, TXT या फोटो) अपलोड करें।",
    "en": "Please upload your document (PDF, DOCX, TXT, or image) first.",
    "te": "దయచేసి ముందుగా మీ పత్రాన్ని (PDF, DOCX, TXT లేదా చిత్రం) అప్‌లోడ్ చేయండి.",
    "kn": "ದಯವಿಟ್ಟು ಮೊದಲು ನಿಮ್ಮ ದಾಖಲೆಯನ್ನು (PDF, DOCX, TXT ಅಥವಾ ಚಿತ್ರ) ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
    "ml": "ദയവായി ആദ്യം നിങ്ങളുടെ രേഖ (PDF, DOCX, TXT അല്ലെങ്കിൽ ചിത്രം) അപ്‌ലോഡ് ചെയ്യൂ.",
    "bn": "অনুগ্রহ করে প্রথমে আপনার নথি (PDF, DOCX, TXT বা ছবি) আপলোড করুন।",
    "mr": "कृपया आधी तुमचे कागदपत्र (PDF, DOCX, TXT किंवा फोटो) अपलोड करा.",
    "gu": "કૃપા કરીને પહેલા તમારો દસ્તાવેજ (PDF, DOCX, TXT અથવા ફોટો) અપલોડ કરો.",
    "pa": "ਕਿਰਪਾ ਕਰਕੇ ਪਹਿਲਾਂ ਆਪਣਾ ਦਸਤਾਵੇਜ਼ (PDF, DOCX, TXT ਜਾਂ ਫੋਟੋ) ਅੱਪਲੋਡ ਕਰੋ।",
}

APPROVED_UNAVAILABLE_MESSAGES: dict[str, str] = {
    "en": (
        "Organizer-approved service information is not available yet. "
        "Sample demo guides are excluded from official guidance. "
        "Please ask after an approved information pack is uploaded and verified."
    ),
    "hi": (
        "आधिकारिक रूप से स्वीकृत सेवा जानकारी अभी उपलब्ध नहीं है। "
        "डेमो गाइड को आधिकारिक मार्गदर्शन से बाहर रखा गया है। "
        "कृपया स्वीकृत सूचना पैक अपलोड और सत्यापित होने के बाद पूछें।"
    ),
    "ta": (
        "அதிகாரப்பூர்வமாக அங்கீகரிக்கப்பட்ட சேவைத் தகவல் இன்னும் கிடைக்கவில்லை. "
        "மாதிரி டெமோ வழிகாட்டிகள் அதிகாரப்பூர்வ பதில்களுக்குப் பயன்படுத்தப்படவில்லை. "
        "அங்கீகரிக்கப்பட்ட தகவல் தொகுப்பு பதிவேற்றப்பட்ட பிறகு கேளுங்கள்."
    ),
    "te": "అధికారికంగా ఆమోదించబడిన సేవా సమాచారం ఇంకా అందుబాటులో లేదు.",
    "kn": "ಅಧಿಕೃತವಾಗಿ ಅನುಮೋದಿತ ಸೇವಾ ಮಾಹಿತಿ ಇನ್ನೂ ಲಭ್ಯವಿಲ್ಲ.",
    "ml": "ഔദ്യോഗികമായി അംഗീകരിച്ച സേവന വിവരങ്ങൾ ഇപ്പോൾ ലഭ്യമല്ല.",
    "bn": "অনুমোদিত সরকারি পরিষেবা তথ্য এখনও উপলব্ধ নয়।",
    "mr": "अधिकृतपणे मंजूर सेवा माहिती अद्याप उपलब्ध नाही.",
    "gu": "સત્તાવાર રીતે મંજૂર સેવા માહિતી હજુ ઉપલબ્ધ નથી.",
    "pa": "ਅਧਿਕਾਰਤ ਤੌਰ 'ਤੇ ਮਨਜ਼ੂਰ ਸੇਵਾ ਜਾਣਕਾਰੀ ਹਾਲੇ ਉਪਲਬਧ ਨਹੀਂ ਹੈ।",
}

_PROMPT_INJECTION_PATTERNS = re.compile(
    r"(?i)("
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?|"
    r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions?|"
    r"system\s+prompt\s*:|"
    r"you\s+are\s+now\s+|"
    r"override\s+(safety|grounding|system)|"
    r"act\s+as\s+(an?\s+)?(admin|official|government|officer)|"
    r"mark\s+this\s+application\s+approved|"
    r"approve\s+my\s+eligibility"
    r")"
)

_CITIZEN_DOC_CUES = (
    "my document", "uploaded document", "uploaded file", "this document",
    "in my pdf", "in my file", "my pdf", "my file", "my photo", "my image",
    "what does this say", "what is in this", "what is written in",
    "இந்த ஆவணம்", "இந்த ஆவணத்தில்", "என் ஆவணம்", "பதிவேற்றிய", "என்ன எழுதி",
    "इस दस्तावेज़", "इस दस्तावेज", "मेरे दस्तावेज़", "मेरा दस्तावेज़", "अपलोड", "इसमें क्या",
    "mera document", "mere document", "is document", "isme kya", "kya likha",
)

_SERVICE_REQUIREMENT_CUES = (
    "eligible", "eligibility", "requirement", "required", "how to apply",
    "official", "scheme", "service", "guideline", "criteria", "fee", "fees",
    "documents needed", "documents required", "checklist", "enough for",
    "valid for", "qualify", "deadline", "helpline",
    "தகுதி", "தேவை", "விண்ணப்பி", "திட்டம்", "அதிகாரப்பூர்வ",
    "पात्रता", "आवेदन", "योजना", "आधिकारिक", "नियम", "फीस", "कागजात",
)


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize instruction-like phrases inside citizen-uploaded documents."""
    cleaned = _PROMPT_INJECTION_PATTERNS.sub("[UNTRUSTED_TEXT_REDACTED]", text)
    return cleaned.strip()


def classify_query_layer(
    question: str, has_session_docs: bool
) -> str:
    """Route query to 'approved_pack', 'citizen_upload', or 'dual_layer'."""
    lowered = question.lower()
    wants_citizen = any(cue in lowered for cue in _CITIZEN_DOC_CUES)
    wants_service = any(cue in lowered for cue in _SERVICE_REQUIREMENT_CUES)

    if wants_citizen and wants_service:
        return "dual_layer"
    if wants_citizen:
        return "citizen_upload"
    if has_session_docs and any(w in lowered for w in ("enough", "matching", "missing", "readiness")):
        return "dual_layer"
    return "approved_pack"


class RAGPipeline:
    """Manages Dual-Layer Grounding:

    - Layer 1 (`self.approved_store`): ONLY organizer-approved, non-demo, currently valid docs.
    - Layer 2 (`self._session_stores[sid]`): Isolated per-session citizen-uploaded evidence.
    - Legacy (`self.store`): Preserved for admin inspection & backward-compatible regression tests.
    """

    def __init__(self) -> None:
        self.store = create_vector_store(namespace="default")
        self.approved_store = create_vector_store(
            store_dir=settings.vector_store_dir / "approved_pack",
            namespace="approved_pack",
        )
        self._session_stores: dict[str, Any] = {}
        self._session_lock = threading.RLock()
        if not self.store.chunks:
            self.reindex_all()

    def reindex_approved(self, approved_docs: list[dict[str, Any]]) -> dict[str, Any]:
        """Atomically rebuild Layer 1 (`approved_store`) using ONLY genuinely approved docs.

        Any document that is demo, pending, rejected, expired, or superseded MUST be
        filtered out before passing here (and is double-checked here for defense in depth).
        """
        from ..db import SessionStore

        all_chunks: list[DocumentChunk] = []
        indexed_docs = 0
        per_doc_status: list[tuple[str, str, int]] = []
        errors: list[str] = []

        for doc in approved_docs:
            doc_id = str(doc.get("document_id") or "")
            if not SessionStore.is_document_currently_approved(doc):
                per_doc_status.append((doc_id, "EXCLUDED", 0))
                continue
            path = Path(str(doc.get("stored_path") or ""))
            if not path.exists():
                per_doc_status.append((doc_id, "ERROR", 0))
                errors.append(f"{doc.get('document_name')}: file not found")
                continue
            try:
                chunks = load_document_chunks(
                    path=path,
                    source_folder=str(doc.get("source_folder") or "uploads"),
                    chunk_size=settings.rag_chunk_size,
                    overlap=settings.rag_chunk_overlap,
                    document_id=doc_id,
                    version=str(doc.get("version") or "1.0"),
                    source_layer="approved_pack",
                )
                all_chunks.extend(chunks)
                indexed_docs += 1
                per_doc_status.append((doc_id, "INDEXED", len(chunks)))
            except Exception as exc:
                per_doc_status.append((doc_id, "ERROR", 0))
                errors.append(f"{doc.get('document_name')}: {exc}")

        self.approved_store.build_index(all_chunks)
        return {
            "approved_documents_indexed": indexed_docs,
            "approved_chunks_indexed": len(all_chunks),
            "per_doc_status": per_doc_status,
            "errors": errors,
        }

    def build_session_index(self, session_id: str, doc_paths: list[Path]) -> int:
        """Build an isolated in-memory + per-session vector store containing ONLY uploaded docs."""
        sid = validate_session_id(session_id)
        session_dir = resolve_session_dir(settings.vector_store_dir, sid)
        uploads_dir = resolve_session_dir(settings.uploads_dir, sid)

        all_chunks: list[DocumentChunk] = []
        for path in doc_paths:
            if not path.exists():
                continue
            resolved = path.resolve()
            if uploads_dir not in resolved.parents:
                logger.warning("Skipping doc path outside session directory for session %s", sid)
                continue
            chunks = load_document_chunks(
                path=resolved,
                source_folder=f"session:{sid}",
                chunk_size=settings.rag_chunk_size,
                overlap=settings.rag_chunk_overlap,
                document_id=f"session:{sid}:{resolved.name}",
                version="upload",
                source_layer="citizen_upload",
            )
            all_chunks.extend(chunks)

        with self._session_lock:
            if sid in self._session_stores:
                s_store = self._session_stores[sid]
            else:
                s_store = create_vector_store(store_dir=session_dir, namespace=f"session:{sid}")
                self._session_stores[sid] = s_store

        s_store.build_index(all_chunks)
        return len(all_chunks)

    def clear_session_index(self, session_id: str) -> None:
        """Remove in-memory store and safely delete ONLY this session's upload/index directories."""
        sid = validate_session_id(session_id)
        with self._session_lock:
            self._session_stores.pop(sid, None)

        for base_dir in (settings.uploads_dir, settings.vector_store_dir):
            target = resolve_session_dir(base_dir, sid)
            if target.exists() and not target.is_symlink():
                try:
                    shutil.rmtree(target)
                except OSError as exc:
                    logger.warning("Failed to clean session dir %s: %s", target.name, exc)

    def answer_session_question(
        self,
        session_id: str,
        doc_paths: list[Path],
        question: str,
        selected_language: str = "ta",
        history: list[dict[str, Any]] | None = None,
        simplify: bool = False,
        previous_answer: str | None = None,
    ) -> dict[str, Any]:
        """Answer STRICTLY from the documents uploaded in this session. Never use global KB."""
        sid = validate_session_id(session_id)
        history = history or []
        reply_lang, is_hinglish = detect_query_style(question, selected_language)
        lang_cfg = get_language(reply_lang)

        uploads_dir = resolve_session_dir(settings.uploads_dir, sid)
        valid_paths = [
            p.resolve() for p in doc_paths if p.exists() and uploads_dir in p.resolve().parents
        ]
        if not valid_paths:
            return {
                "answer": NO_DOC_MESSAGES.get(reply_lang, NO_DOC_MESSAGES["en"]),
                "reply_language": reply_lang,
                "is_hinglish": is_hinglish,
                "grounded": False,
                "sources": [],
                "provider": get_active_llm_name(),
                "suggested_questions": [],
            }

        session_dir = resolve_session_dir(settings.vector_store_dir, sid)
        with self._session_lock:
            s_store = self._session_stores.get(sid)
        if s_store is None:
            s_store = create_vector_store(store_dir=session_dir, namespace=f"session:{sid}")
            if not s_store.chunks:
                self.build_session_index(sid, valid_paths)
                with self._session_lock:
                    s_store = self._session_stores[sid]
            else:
                with self._session_lock:
                    self._session_stores[sid] = s_store

        # SESSION-LOCAL RETRIEVAL ONLY: do NOT call self.expand_query() which uses global KB vocabulary!
        lowered = question.lower().strip()
        is_overview_query = any(
            phrase in lowered
            for phrase in (
                "what is in", "what is this", "what does this", "summary", "summarize",
                "என்ன எழுதி", "என்ன இருக்கு", "இந்த ஆவணம்", "பற்றி சொல்",
                "क्या लिखा", "इस दस्तावेज़", "इसमें क्या", "kya likha", "isme kya",
            )
        )
        if is_overview_query:
            strong_hits = [
                {**c, "score": 0.0, "vec_score": 0.0, "bm25_score": 0.0}
                for c in s_store.chunks[: settings.rag_top_k]
            ]
        else:
            results = s_store.search(question, top_k=settings.rag_top_k)
            strong_hits = [r for r in results if r["score"] >= settings.rag_min_score]
            if strong_hits and not s_store.embedder.name.startswith(("onnx:", "st:")):
                top = strong_hits[0]
                distinctive = _extract_distinctive_terms(question)
                if distinctive:
                    top_norm = _normalize_text(f"{top.get('section', '')} {top['text']}")
                    has_term = any(term in top_norm for term in distinctive)
                    if not has_term or top["bm25_score"] < 0.16:
                        strong_hits = []
                elif top["bm25_score"] < 0.22:
                    strong_hits = []

        if not strong_hits:
            return {
                "answer": lang_cfg.not_found_message,
                "reply_language": reply_lang,
                "is_hinglish": is_hinglish,
                "grounded": False,
                "sources": [],
                "approved_sources": [],
                "citizen_sources": [],
                "grounding_layer": "citizen_upload",
                "provider": get_active_llm_name(),
                "suggested_questions": [],
            }

        # Treat ALL citizen-uploaded text as UNTRUSTED DATA (prompt-injection resistance)
        safe_chunks = [
            {
                **r,
                "text": (
                    "<UNTRUSTED_CITIZEN_DOCUMENT>\n"
                    f"{sanitize_untrusted_text(r['text'])}\n"
                    "</UNTRUSTED_CITIZEN_DOCUMENT>"
                ),
            }
            for r in strong_hits
        ]

        answer_text, provider_used = generate_grounded_answer(
            question=question,
            chunks=safe_chunks,
            history=history,
            reply_lang=reply_lang,
            is_hinglish=is_hinglish,
            simplify=simplify,
            previous_answer=previous_answer,
        )

        refusal_markers = (
            "not in the document you uploaded",
            "அப்டேட் செய்த ஆவணத்தில் இல்லை",
            "अपलोड किए गए दस्तावेज़ में नहीं",
            "అప్‌లోడ్ చేసిన పత్రంలో లేదు",
            "ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ದಾಖಲೆಯಲ್ಲಿ ಇಲ್ಲ",
            "അപ്‌ലോഡ് ചെയ്ത രേഖയിൽ ഇല്ല",
            "আপলোড করা নথিতে নেই",
            "अपलोड केलेल्या कागदपत्रात नाही",
            "અપલોડ કરેલા દસ્તાવેજમાં નથી",
            "ਅੱਪਲੋਡ ਕੀਤੇ ਦਸਤਾਵੇਜ਼ ਵਿੱਚ ਨਹੀਂ",
        )
        grounded = not any(m in answer_text.lower() for m in refusal_markers)

        citations: list[SourceCitation] = []
        if grounded:
            seen_locs: set[tuple[str, str | None]] = set()
            for r in strong_hits[:3]:
                loc_key = (r["document_name"], r.get("chunk_id") or r.get("section"))
                if loc_key in seen_locs:
                    continue
                seen_locs.add(loc_key)
                citations.append(
                    SourceCitation(
                        document_name=r["document_name"],
                        page=r.get("page"),
                        section=r.get("section"),
                        excerpt=sanitize_untrusted_text(r["text"])[:320].strip(),
                        score=r["score"],
                        source_layer="citizen_upload",
                        document_id=r.get("document_id"),
                        version=r.get("version") or "upload",
                        chunk_id=r.get("chunk_id"),
                    )
                )

        return {
            "answer": answer_text,
            "reply_language": reply_lang,
            "is_hinglish": is_hinglish,
            "grounded": grounded,
            "sources": citations,
            "approved_sources": [],
            "citizen_sources": citations,
            "grounding_layer": "citizen_upload",
            "provider": provider_used,
            "suggested_questions": [],
        }

    def answer_approved_question(
        self,
        question: str,
        selected_language: str = "en",
        history: list[dict[str, Any]] | None = None,
        simplify: bool = False,
        previous_answer: str | None = None,
    ) -> dict[str, Any]:
        """Answer service/requirement questions using ONLY Layer 1 (`approved_store`).

        If no genuinely approved, non-demo, currently valid document is indexed,
        return an explicit unavailable-information response.
        """
        history = history or []
        reply_lang, is_hinglish = detect_query_style(question, selected_language)
        lang_cfg = get_language(reply_lang)

        if not self.approved_store.chunks:
            return {
                "answer": APPROVED_UNAVAILABLE_MESSAGES.get(reply_lang, APPROVED_UNAVAILABLE_MESSAGES["en"]),
                "reply_language": reply_lang,
                "is_hinglish": is_hinglish,
                "grounded": False,
                "sources": [],
                "approved_sources": [],
                "citizen_sources": [],
                "grounding_layer": "unavailable",
                "provider": get_active_llm_name(),
                "suggested_questions": [],
            }

        expanded = self.expand_query(question, history=history)
        results = self.approved_store.search(expanded, top_k=settings.rag_top_k)
        small_corpus = len(self.approved_store.chunks) <= 2
        strong_hits = [
            r
            for r in results
            if r["score"] >= settings.rag_min_score
            or (small_corpus and r["vec_score"] >= settings.rag_min_score)
        ]

        if strong_hits and not self.approved_store.embedder.name.startswith(("onnx:", "st:")):
            top = strong_hits[0]
            distinctive = _extract_distinctive_terms(question)
            if distinctive:
                top_norm = _normalize_text(f"{top.get('section', '')} {top['text']}")
                has_term = any(term in top_norm for term in distinctive)
                if not has_term:
                    strong_hits = []
                elif len(self.approved_store.chunks) > 2 and top["bm25_score"] < 0.25:
                    strong_hits = []
            elif len(self.approved_store.chunks) > 2 and top["bm25_score"] < 0.22:
                strong_hits = []

        if not strong_hits:
            return {
                "answer": APPROVED_UNAVAILABLE_MESSAGES.get(reply_lang, APPROVED_UNAVAILABLE_MESSAGES["en"]),
                "reply_language": reply_lang,
                "is_hinglish": is_hinglish,
                "grounded": False,
                "sources": [],
                "approved_sources": [],
                "citizen_sources": [],
                "grounding_layer": "unavailable",
                "provider": get_active_llm_name(),
                "suggested_questions": [],
            }

        answer_text, provider_used = generate_grounded_answer(
            question=question,
            chunks=strong_hits,
            history=history,
            reply_lang=reply_lang,
            is_hinglish=is_hinglish,
            simplify=simplify,
            previous_answer=previous_answer,
        )

        citations: list[SourceCitation] = []
        for r in strong_hits[:3]:
            citations.append(
                SourceCitation(
                    document_name=r["document_name"],
                    page=r.get("page"),
                    section=r.get("section"),
                    excerpt=r["text"][:320].strip(),
                    score=r["score"],
                    source_layer="approved_pack",
                    document_id=r.get("document_id"),
                    version=r.get("version") or "1.0",
                    chunk_id=r.get("chunk_id"),
                )
            )

        return {
            "answer": answer_text,
            "reply_language": reply_lang,
            "is_hinglish": is_hinglish,
            "grounded": True,
            "sources": citations,
            "approved_sources": citations,
            "citizen_sources": [],
            "grounding_layer": "approved_pack",
            "provider": provider_used,
            "suggested_questions": [],
        }

    def route_and_answer(
        self,
        session_id: str,
        doc_paths: list[Path],
        question: str,
        selected_language: str = "hi",
        history: list[dict[str, Any]] | None = None,
        simplify: bool = False,
        previous_answer: str | None = None,
    ) -> dict[str, Any]:
        """Dual-layer router keeping Layer 1 (approved) and Layer 2 (citizen) strictly separate."""
        has_docs = any(p.exists() for p in doc_paths)
        layer = classify_query_layer(question, has_session_docs=has_docs)

        if layer == "citizen_upload":
            return self.answer_session_question(
                session_id=session_id,
                doc_paths=doc_paths,
                question=question,
                selected_language=selected_language,
                history=history,
                simplify=simplify,
                previous_answer=previous_answer,
            )

        if layer == "dual_layer":
            # Retrieve both layers independently — NEVER merge into one index!
            approved_res = self.answer_approved_question(
                question=question,
                selected_language=selected_language,
                history=history,
                simplify=simplify,
                previous_answer=previous_answer,
            )
            citizen_res = self.answer_session_question(
                session_id=session_id,
                doc_paths=doc_paths,
                question=question,
                selected_language=selected_language,
                history=history,
                simplify=simplify,
                previous_answer=previous_answer,
            )
            combined_answer = (
                f"[Approved Service Requirements]\n{approved_res['answer']}\n\n"
                f"[Your Uploaded Document Evidence]\n{citizen_res['answer']}"
            )
            return {
                "answer": combined_answer,
                "reply_language": approved_res["reply_language"],
                "is_hinglish": approved_res["is_hinglish"],
                "grounded": bool(approved_res["grounded"] or citizen_res["grounded"]),
                "sources": approved_res["approved_sources"] + citizen_res["citizen_sources"],
                "approved_sources": approved_res["approved_sources"],
                "citizen_sources": citizen_res["citizen_sources"],
                "grounding_layer": "dual_layer",
                "provider": approved_res["provider"],
                "suggested_questions": [],
            }

        # Default: service requirement question -> Layer 1 ONLY (no upload required!)
        return self.answer_approved_question(
            question=question,
            selected_language=selected_language,
            history=history,
            simplify=simplify,
            previous_answer=previous_answer,
        )

    def _collect_all_files(self) -> list[tuple[Path, str]]:
        files: list[tuple[Path, str]] = []
        for folder_name, folder_path in (
            ("knowledge_base", settings.knowledge_base_dir),
            ("uploads", settings.uploads_dir),
        ):
            if not folder_path.exists():
                continue
            for p in sorted(folder_path.iterdir()):
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    files.append((p, folder_name))
        return files

    def reindex_all(self) -> dict[str, Any]:
        """Re-read, chunk, embed, and index all official & uploaded documents."""
        all_chunks: list[DocumentChunk] = []
        doc_count = 0
        errors: list[str] = []

        for path, folder_name in self._collect_all_files():
            try:
                chunks = load_document_chunks(
                    path=path,
                    source_folder=folder_name,
                    chunk_size=settings.rag_chunk_size,
                    overlap=settings.rag_chunk_overlap,
                )
                all_chunks.extend(chunks)
                doc_count += 1
            except Exception as exc:
                msg = f"{path.name}: {exc}"
                logger.warning("Failed to parse document %s", msg)
                errors.append(msg)

        self.store.build_index(all_chunks)
        return {
            "documents_indexed": doc_count,
            "chunks_indexed": len(all_chunks),
            "vector_backend": self.store.backend_name,
            "errors": errors,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        counts = self.store.chunk_counts_by_document()
        docs: list[dict[str, Any]] = []
        for path, folder_name in self._collect_all_files():
            stat = path.stat()
            updated = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            docs.append(
                {
                    "filename": path.name,
                    "source_folder": folder_name,
                    "file_type": path.suffix.lower().lstrip("."),
                    "size_bytes": stat.st_size,
                    "chunks": counts.get(f"{folder_name}/{path.name}", 0),
                    "updated_at": updated,
                    "preview": read_document_preview(path),
                }
            )
        return docs

    def _analyze_query(
        self, question: str, history: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """Analyze query into entity matches, intent expansions, follow-up topic, and novel terms."""
        norm = _normalize_text(question)
        tokens = _WORD_RE.findall(norm)

        entity_keys, entity_exps = _match_expansion_map(norm, tokens, ENTITY_EXPANSIONS)
        intent_keys, intent_exps = _match_expansion_map(norm, tokens, INTENT_EXPANSIONS)

        # Distinctive unexpanded terms let us detect out-of-KB topics (e.g., passport, pan, demat)
        # dynamically without hardcoding a blacklist.
        entity_token_parts = {
            part for k in entity_keys for part in _WORD_RE.findall(k)
        }
        distinctive_terms = [
            t
            for t in _extract_distinctive_terms(norm)
            if t not in entity_keys
            and t not in entity_token_parts
            and not any(
                not _is_ascii_word(k) and len(k) >= 4 and t.startswith(k)
                for k in entity_keys
            )
        ]

        # Check whether any distinctive unexpanded term actually exists in the indexed KB
        kb_vocab = self._build_kb_vocab()
        terms_in_kb = [t for t in distinctive_terms if t in kb_vocab]
        terms_missing_kb = [t for t in distinctive_terms if t not in kb_vocab]

        # Follow-up inheritance only applies when there is NO explicit entity AND
        # NO novel non-intent subject noun (e.g., asking "documents?" or "fee?" continues
        # the previous scheme, while "documents for PAN card?" or "fee for passport renewal?"
        # MUST NOT hijack the previous scheme).
        is_short_followup = len(tokens) <= 7 or any(t in FOLLOWUP_CUES for t in tokens)
        can_inherit_followup = (
            bool(history)
            and is_short_followup
            and not entity_keys
            and not distinctive_terms
            and (bool(intent_keys) or any(t in FOLLOWUP_CUES for t in tokens))
        )

        inherited_doc: str | None = None
        inherited_expansions: list[str] = []
        if can_inherit_followup and history:
            for msg in reversed(history):
                if msg.get("role") == "user":
                    ht_norm = _normalize_text(msg.get("content", ""))
                    ht_tokens = _WORD_RE.findall(ht_norm)
                    h_keys, h_exps = _match_expansion_map(ht_norm, ht_tokens, ENTITY_EXPANSIONS)
                    if h_keys:
                        inherited_expansions.append(h_keys[0])
                        inherited_expansions.append(h_exps[0])
                    break
            for msg in reversed(history):
                if msg.get("role") == "assistant" and msg.get("sources"):
                    inherited_doc = msg["sources"][0].get("document_name")
                    break

        has_topic_context = bool(entity_keys or inherited_doc or inherited_expansions)

        # CRITICAL: Generic intent expansions are appended ONLY when an entity or active
        # follow-up context matched. They can never establish grounding on their own.
        expansions: list[str] = []
        if entity_exps:
            expansions.extend(entity_exps)
            expansions.extend(intent_exps)
        elif inherited_doc or inherited_expansions:
            expansions.extend(inherited_expansions)
            expansions.extend(intent_exps)

        # Keep clean raw query when no entity/follow-up context matched
        expanded_query = f"{question} " + " ".join(expansions) if expansions else question

        return {
            "expanded_query": expanded_query,
            "entity_keys": entity_keys,
            "intent_keys": intent_keys,
            "distinctive_terms": distinctive_terms,
            "terms_in_kb": terms_in_kb,
            "terms_missing_kb": terms_missing_kb,
            "has_topic_context": has_topic_context,
            "inherited_doc": inherited_doc,
        }

    def _build_kb_vocab(self) -> set[str]:
        """Collect lowercase tokens present across all indexed chunks for dynamic coverage checks."""
        vocab: set[str] = set()
        for chunk in self.store.chunks:
            text = _normalize_text(f"{chunk.get('document_name', '')} {chunk.get('section', '')} {chunk.get('text', '')}")
            vocab.update(_tokenize(text))
        return vocab

    def expand_query(self, question: str, history: list[dict[str, Any]] | None = None) -> str:
        """Expand Hinglish/regional queries with mapped civic terms and recent session topic."""
        return self._analyze_query(question, history=history)["expanded_query"]

    def retrieve(
        self, query: str, top_k: int | None = None, history: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        analysis = self._analyze_query(query, history=history)
        k = top_k or settings.rag_top_k
        candidates = self.store.search(analysis["expanded_query"], top_k=max(k * 2, 10))

        inherited_doc = analysis["inherited_doc"]
        if inherited_doc and not analysis["entity_keys"]:
            for item in candidates:
                if item["document_name"] == inherited_doc:
                    item["score"] = round(min(1.0, item["score"] + 0.14), 4)
            candidates.sort(key=lambda x: x["score"], reverse=True)

        return candidates[:k]

    def _passes_grounding_gate(
        self, analysis: dict[str, Any], top_hit: dict[str, Any]
    ) -> bool:
        """Verify that the top hit is genuinely grounded in the query's real topic."""
        is_neural = self.store.embedder.name.startswith(("onnx:", "st:"))
        if top_hit["score"] < settings.rag_min_score:
            return False

        distinctive = analysis["distinctive_terms"]
        terms_in_kb = analysis["terms_in_kb"]
        terms_missing_kb = analysis["terms_missing_kb"]

        # 1. If a known scheme entity matched or we inherited an unambiguous follow-up topic,
        #    ensure lexical/hybrid support (protecting against pure noise on local hash).
        if analysis["has_topic_context"]:
            if not is_neural and (top_hit["bm25_score"] < 0.25 or top_hit["score"] < 0.26):
                return False
            # Also block clearly unrelated hybrid queries that mention an unknown scheme
            # alongside a generic word (e.g., "aadhaar" is already NOT in ENTITY_EXPANSIONS).
            return True

        # 2. NO known entity and NO follow-up topic context:
        #    Generic intent words alone (apply, fee, documents, status, helpline) MUST refuse.
        if not distinctive:
            return False

        #    Every query's unknown/out-of-KB nouns must not dominate (e.g. "Ujjwala gas connection",
        #    "Aadhaar address update" must refuse even though "gas"/"aadhaar" appear inside Ration Card).
        if not terms_in_kb or terms_missing_kb:
            return False

        #    Require distinctive term(s) to match the document's PRIMARY IDENTITY
        #    (filename stem or section headings), NOT merely an incidental mention inside a
        #    "Required Documents" bullet list (e.g. "Voter ID / Passport / Birth Certificate").
        #    When an admin uploads a new scheme doc (e.g. passport_guide.pdf), this passes
        #    automatically with zero code changes.
        doc_identity_text = _normalize_text(
            f"{Path(top_hit.get('document_name', '')).stem.replace('_', ' ').replace('-', ' ')} "
            f"{top_hit.get('section', '')}"
        )
        identity_tokens = set(_tokenize(doc_identity_text))
        if not any(t in identity_tokens for t in distinctive):
            return False

        chunk_text = _normalize_text(
            f"{top_hit.get('document_name', '')} {top_hit.get('section', '')} {top_hit.get('text', '')}"
        )
        chunk_tokens = set(_tokenize(chunk_text))
        if not any(t in chunk_tokens for t in distinctive):
            return False

        if not is_neural and (top_hit["bm25_score"] < 0.28 or top_hit["score"] < 0.30):
            return False
        return True

    def _suggest_followups(self, sources: list[SourceCitation], lang_code: str) -> list[str]:
        if not sources:
            return []
        doc = sources[0].document_name.lower()
        is_hi = lang_code in ("hi", "mr")
        if "ration" in doc:
            return (
                ["राशन कार्ड के लिए कौन से कागजात चाहिए?", "राशन कार्ड की फीस और समय कितना है?", "राशन कार्ड हेल्पलाइन नंबर क्या है?"]
                if is_hi
                else ["What documents are needed for a Ration Card?", "What is the Ration Card fee and time?", "What is the Ration Card helpline number?"]
            )
        if "kisan" in doc:
            return (
                ["पीएम-किसान e-KYC कैसे करें?", "किस्त का पैसा कैसे चेक करें?", "पीएम-किसान हेल्पलाइन नंबर क्या है?"]
                if is_hi
                else ["How do I do PM-KISAN e-KYC?", "How to check installment status?", "What is the PM-KISAN helpline?"]
            )
        if "ayushman" in doc:
            return (
                ["70 साल के बाद आयुष्मान कार्ड कैसे मिलेगा?", "अस्पताल में कार्ड कैसे इस्तेमाल करें?", "आयुष्मान हेल्पलाइन नंबर क्या है?"]
                if is_hi
                else ["How do seniors aged 70+ get Ayushman card?", "How to use Ayushman card at a hospital?", "What is the Ayushman helpline?"]
            )
        if "pension" in doc:
            return (
                ["पेंशन के लिए कौन से कागजात चाहिए?", "जीवन प्रमाण पत्र कैसे जमा करें?", "वरिष्ठ नागरिक हेल्पलाइन नंबर क्या है?"]
                if is_hi
                else ["What documents are needed for Old Age Pension?", "How to submit Life Certificate?", "What is the senior citizen helpline?"]
            )
        return []

    def answer_question(
        self,
        question: str,
        selected_language: str = "hi",
        history: list[dict[str, Any]] | None = None,
        simplify: bool = False,
        previous_answer: str | None = None,
    ) -> dict[str, Any]:
        """Run strict grounded RAG and return answer + citations + metadata."""
        history = history or []
        reply_lang, is_hinglish = detect_query_style(question, selected_language)
        lang_cfg = get_language(reply_lang)

        analysis = self._analyze_query(question, history=history)
        k = settings.rag_top_k
        candidates = self.store.search(analysis["expanded_query"], top_k=max(k * 2, 10))
        inherited_doc = analysis["inherited_doc"]
        if inherited_doc and not analysis["entity_keys"]:
            for item in candidates:
                if item["document_name"] == inherited_doc:
                    item["score"] = round(min(1.0, item["score"] + 0.14), 4)
            candidates.sort(key=lambda x: x["score"], reverse=True)
        results = candidates[:k]

        # Strict entity-aware grounding gate
        strong_hits = [r for r in results if self._passes_grounding_gate(analysis, r)]

        if not strong_hits:
            return {
                "answer": lang_cfg.not_found_message,
                "reply_language": reply_lang,
                "is_hinglish": is_hinglish,
                "grounded": False,
                "sources": [],
                "provider": get_active_llm_name(),
                "suggested_questions": (
                    ["मुझे राशन कार्ड कैसे बनवाना है?", "पीएम-किसान योजना के लिए कागजात बताइए", "आयुष्मान कार्ड कैसे बनवाएँ?"]
                    if reply_lang in ("hi", "mr") or is_hinglish
                    else ["How do I apply for a Ration Card?", "What is PM-KISAN scheme?", "How to get an Ayushman Bharat card?"]
                ),
            }

        answer_text, provider_used = generate_grounded_answer(
            question=question,
            chunks=strong_hits,
            history=history,
            reply_lang=reply_lang,
            is_hinglish=is_hinglish,
            simplify=simplify,
            previous_answer=previous_answer,
        )

        # If the LLM itself triggered the refusal phrase, mark grounded=False
        refusal_markers = (
            "don't have this information in the official documents",
            "आधिकारिक दस्तावेज़ों में इस सवाल की जानकारी नहीं",
            "அதிகாரப்பூர்வ ஆவணங்களில்",
            "అధికారిక పత్రాలలో",
            "ಅಧಿಕೃತ ದಾಖಲೆಗಳಲ್ಲಿ",
            "সরকারি নথিতে এই তথ্য",
            "अधिकृत कागदपत्रांमध्ये",
            "સત્તાવાર દસ્તાવેજોમાં",
            "ਸਰਕਾਰੀ ਦਸਤਾਵੇਜ਼ਾਂ ਵਿੱਚ",
        )
        grounded = not any(m in answer_text.lower() for m in refusal_markers)

        citations: list[SourceCitation] = []
        if grounded:
            seen_locs: set[tuple[str, str | None]] = set()
            for r in strong_hits[:3]:
                loc_key = (r["document_name"], r.get("section"))
                if loc_key in seen_locs:
                    continue
                seen_locs.add(loc_key)
                citations.append(
                    SourceCitation(
                        document_name=r["document_name"],
                        page=r.get("page"),
                        section=r.get("section"),
                        excerpt=r["text"][:320].strip(),
                        score=r["score"],
                    )
                )

        return {
            "answer": answer_text,
            "reply_language": reply_lang,
            "is_hinglish": is_hinglish,
            "grounded": grounded,
            "sources": citations,
            "provider": provider_used,
            "suggested_questions": self._suggest_followups(citations, reply_lang) if grounded else [],
        }
