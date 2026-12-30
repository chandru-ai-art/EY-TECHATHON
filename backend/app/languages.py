"""Multilingual registry, voice mappings, and strict grounded refusal strings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageConfig:
    code: str
    name_en: str
    name_native: str
    flag: str
    speech_locale: str
    edge_voice: str
    edge_voice_alt: str
    not_found_message: str
    simpler_prefix: str
    source_label: str


LANGUAGES: dict[str, LanguageConfig] = {
    "hi": LanguageConfig(
        code="hi",
        name_en="Hindi",
        name_native="हिंदी",
        flag="🇮🇳",
        speech_locale="hi-IN",
        edge_voice="hi-IN-SwaraNeural",
        edge_voice_alt="hi-IN-MadhurNeural",
        not_found_message="यह जानकारी आपके द्वारा अपलोड किए गए दस्तावेज़ में नहीं है।",
        simpler_prefix="सरल भाषा में:",
        source_label="आधिकारिक स्रोत:",
    ),
    "en": LanguageConfig(
        code="en",
        name_en="English",
        name_native="English",
        flag="🇬🇧",
        speech_locale="en-IN",
        edge_voice="en-IN-NeerjaNeural",
        edge_voice_alt="en-IN-PrabhatNeural",
        not_found_message="This information is not in the document you uploaded.",
        simpler_prefix="In simple words:",
        source_label="Source:",
    ),
    "ta": LanguageConfig(
        code="ta",
        name_en="Tamil",
        name_native="தமிழ்",
        flag="🇮🇳",
        speech_locale="ta-IN",
        edge_voice="ta-IN-PallaviNeural",
        edge_voice_alt="ta-IN-ValluvarNeural",
        not_found_message="இந்த தகவல் தங்களால் அப்டேட் செய்த ஆவணத்தில் இல்லை.",
        simpler_prefix="எளிய வார்த்தைகளில்:",
        source_label="ஆதாரம்:",
    ),
    "te": LanguageConfig(
        code="te",
        name_en="Telugu",
        name_native="తెలుగు",
        flag="🇮🇳",
        speech_locale="te-IN",
        edge_voice="te-IN-ShrutiNeural",
        edge_voice_alt="te-IN-MohanNeural",
        not_found_message="ఈ సమాచారం మీరు అప్‌లోడ్ చేసిన పత్రంలో లేదు.",
        simpler_prefix="సులభమైన మాటలలో:",
        source_label="మూలం:",
    ),
    "kn": LanguageConfig(
        code="kn",
        name_en="Kannada",
        name_native="ಕನ್ನಡ",
        flag="🇮🇳",
        speech_locale="kn-IN",
        edge_voice="kn-IN-SapnaNeural",
        edge_voice_alt="kn-IN-GaganNeural",
        not_found_message="ಈ ಮಾಹಿತಿ ನೀವು ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ದಾಖಲೆಯಲ್ಲಿ ಇಲ್ಲ.",
        simpler_prefix="ಸರಳ ಭಾಷೆಯಲ್ಲಿ:",
        source_label="ಮೂಲ:",
    ),
    "bn": LanguageConfig(
        code="bn",
        name_en="Bengali",
        name_native="বাংলা",
        flag="🇮🇳",
        speech_locale="bn-IN",
        edge_voice="bn-IN-TanishaaNeural",
        edge_voice_alt="bn-IN-BashkarNeural",
        not_found_message="এই তথ্য আপনার আপলোড করা নথিতে নেই।",
        simpler_prefix="সহজ ভাষায়:",
        source_label="উৎস:",
    ),
    "mr": LanguageConfig(
        code="mr",
        name_en="Marathi",
        name_native="मराठी",
        flag="🇮🇳",
        speech_locale="mr-IN",
        edge_voice="mr-IN-AarohiNeural",
        edge_voice_alt="mr-IN-ManoharNeural",
        not_found_message="ही माहिती तुम्ही अपलोड केलेल्या कागदपत्रात नाही.",
        simpler_prefix="सोप्या भाषेत:",
        source_label="स्रोत:",
    ),
    "gu": LanguageConfig(
        code="gu",
        name_en="Gujarati",
        name_native="ગુજરાતી",
        flag="🇮🇳",
        speech_locale="gu-IN",
        edge_voice="gu-IN-DhwaniNeural",
        edge_voice_alt="gu-IN-NiranjanNeural",
        not_found_message="આ માહિતી તમે અપલોડ કરેલા દસ્તાવેજમાં નથી.",
        simpler_prefix="સરળ ભાષામાં:",
        source_label="સ્ત્રોત:",
    ),
    "pa": LanguageConfig(
        code="pa",
        name_en="Punjabi",
        name_native="ਪੰਜਾਬੀ",
        flag="🇮🇳",
        speech_locale="pa-IN",
        edge_voice="pa-IN-OjasNeural",
        edge_voice_alt="hi-IN-SwaraNeural",
        not_found_message="ਇਹ ਜਾਣਕਾਰੀ ਤੁਹਾਡੇ ਵੱਲੋਂ ਅੱਪਲੋਡ ਕੀਤੇ ਦਸਤਾਵੇਜ਼ ਵਿੱਚ ਨਹੀਂ ਹੈ।",
        simpler_prefix="ਸੌਖੀ ਭਾਸ਼ਾ ਵਿੱਚ:",
        source_label="ਸਰੋਤ:",
    ),
}

# Unicode ranges to gently auto-detect script when the user types in another language
SCRIPT_RANGES: list[tuple[str, int, int]] = [
    ("bn", 0x0980, 0x09FF),
    ("pa", 0x0A00, 0x0A7F),
    ("gu", 0x0A80, 0x0AFF),
    ("ta", 0x0B80, 0x0BFF),
    ("te", 0x0C00, 0x0C7F),
    ("kn", 0x0C80, 0x0CFF),
    ("hi", 0x0900, 0x097F),  # Devanagari (Hindi / Marathi)
]

HINGLISH_MARKERS = {
    "mujhe", "kaise", "banwana", "banaye", "kya", "hoga", "chahiye", "mera", "meri",
    "mere", "kitna", "paisa", "kab", "milega", "kahan", "kagaz", "kagazat", "karna",
    "kare", "batao", "batayein", "sarkar", "yojana", "kist", "khata", "umar", "saal",
    "muft", "ilaj", "dawa", "aspatal", "madad", "zaruri", "dastavez", "nahi", "hai",
}


def get_language(code: str | None) -> LanguageConfig:
    if code and code.lower() in LANGUAGES:
        return LANGUAGES[code.lower()]
    return LANGUAGES["hi"]


def detect_query_style(text: str, selected_lang: str) -> tuple[str, bool]:
    """Detect the effective reply language and whether the query looks code-mixed (Hinglish).

    Returns (language_code, is_hinglish).
    """
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for lang_code, start, end in SCRIPT_RANGES:
            if start <= cp <= end:
                counts[lang_code] = counts.get(lang_code, 0) + 1
                break

    if counts:
        dominant = max(counts, key=counts.get)
        # Keep Marathi if user explicitly selected Marathi and typed Devanagari
        if dominant == "hi" and selected_lang == "mr":
            return "mr", False
        return dominant, False

    words = {w.strip("?!.,।:;\"'()").lower() for w in text.split()}
    if len(words & HINGLISH_MARKERS) >= 1:
        return "hi", True

    return selected_lang if selected_lang in LANGUAGES else "en", False
