"""Multilingual registry, local Piper voice mappings, Tesseract codes, and refusal strings."""

from __future__ import annotations

from dataclasses import dataclass

from .language_detect import detect_language_detailed


@dataclass(frozen=True)
class LanguageConfig:
    code: str
    name_en: str
    name_native: str
    flag: str
    speech_locale: str
    piper_voice: str | None
    piper_voice_alt: str | None
    piper_license_note: str
    piper_commercial_safe: bool
    espeak_voice: str
    tesseract_lang: str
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
        piper_voice="hi_IN-rasa_female-medium",
        piper_voice_alt="hi_IN-rohan-medium",  # pratham/priyamvada excluded (CC BY-NC-SA 4.0)
        piper_license_note="AI4Bharat Rasa (CC BY 4.0) via hifi_tts_92 base; pratham/priyamvada excluded (CC BY-NC-SA 4.0).",
        piper_commercial_safe=True,
        espeak_voice="hi",
        tesseract_lang="hin",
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
        piper_voice="en_US-lessac-medium",
        piper_voice_alt="en_US-amy-medium",
        piper_license_note="Lessac dataset (CC BY / permissive); verify exact MODEL_CARD on download.",
        piper_commercial_safe=True,
        espeak_voice="en-in",
        tesseract_lang="eng",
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
        piper_voice="ta_IN-google-medium",
        piper_voice_alt=None,
        piper_license_note="OpenSLR 65 Tamil corpus (CC BY-SA 4.0) via hifi_tts_92 base; 40 speakers.",
        piper_commercial_safe=True,
        espeak_voice="ta",
        tesseract_lang="tam",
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
        piper_voice="te_IN-padmavathi-medium",
        piper_voice_alt="te_IN-venkatesh-medium",
        piper_license_note="Verify MODEL_CARD (te_IN-maya cites IITM IndicTTS license).",
        piper_commercial_safe=True,
        espeak_voice="te",
        tesseract_lang="tel",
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
        piper_voice="kn_IN-google-medium",
        piper_voice_alt=None,
        piper_license_note="Google/OpenSLR Indic corpus; verify MODEL_CARD & base checkpoint lineage.",
        piper_commercial_safe=True,
        espeak_voice="kn",
        tesseract_lang="kan",
        not_found_message="ಈ ಮಾಹಿತಿ ನೀವು ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ದಾಖಲೆಯಲ್ಲಿ ಇಲ್ಲ.",
        simpler_prefix="ಸರಳ ಭಾಷೆಯಲ್ಲಿ:",
        source_label="ಮೂಲ:",
    ),
    "ml": LanguageConfig(
        code="ml",
        name_en="Malayalam",
        name_native="മലയാളം",
        flag="🇮🇳",
        speech_locale="ml-IN",
        piper_voice="ml_IN-google-medium",
        piper_voice_alt=None,
        piper_license_note="OpenSLR 63 Malayalam corpus (CC BY-SA 4.0) via hifi_tts_92 base; 38 speakers.",
        piper_commercial_safe=True,
        espeak_voice="ml",
        tesseract_lang="mal",
        not_found_message="ഈ വിവരം നിങ്ങൾ അപ്‌ലോഡ് ചെയ്ത രേഖയിൽ ഇല്ല.",
        simpler_prefix="ലളിതമായ ഭാഷയിൽ:",
        source_label="ഉറവിടം:",
    ),
    "bn": LanguageConfig(
        code="bn",
        name_en="Bengali",
        name_native="বাংলা",
        flag="🇮🇳",
        speech_locale="bn-IN",
        piper_voice="bn_BD-google-medium",
        piper_voice_alt=None,
        piper_license_note="Google/OpenSLR Bengali corpus (bn_BD locale); verify MODEL_CARD.",
        piper_commercial_safe=True,
        espeak_voice="bn",
        tesseract_lang="ben",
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
        piper_voice="mr_IN-google-medium",
        piper_voice_alt=None,
        piper_license_note="Google/OpenSLR Marathi corpus (hifi_tts_92 base); verify MODEL_CARD.",
        piper_commercial_safe=True,
        espeak_voice="mr",
        tesseract_lang="mar",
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
        piper_voice="gu_IN-google-medium",
        piper_voice_alt=None,
        piper_license_note="Google/OpenSLR Gujarati corpus; verify MODEL_CARD.",
        piper_commercial_safe=True,
        espeak_voice="gu",
        tesseract_lang="guj",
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
        piper_voice=None,
        piper_voice_alt=None,
        piper_license_note="No official standalone pa_IN Piper voice yet; falls back to local espeak-ng or browser local synthesis.",
        piper_commercial_safe=True,
        espeak_voice="pa",
        tesseract_lang="pan",
        not_found_message="ਇਹ ਜਾਣਕਾਰੀ ਤੁਹਾਡੇ ਵੱਲੋਂ ਅੱਪਲੋਡ ਕੀਤੇ ਦਸਤਾਵੇਜ਼ ਵਿੱਚ ਨਹੀਂ ਹੈ।",
        simpler_prefix="ਸੌਖੀ ਭਾਸ਼ਾ ਵਿੱਚ:",
        source_label="ਸਰੋਤ:",
    ),
}

# Backwards-compatible exports for existing tests/helpers
from .language_detect import ROMANIZED_MARKERS, SCRIPT_RANGES as _SCRIPT_RANGES  # noqa: E402

SCRIPT_RANGES: list[tuple[str, int, int]] = [
    (label if label != "devanagari" else "hi", start, end)
    for label, start, end in _SCRIPT_RANGES
]
HINGLISH_MARKERS: set[str] = ROMANIZED_MARKERS["hi"]


def get_language(code: str | None) -> LanguageConfig:
    if code and code.lower() in LANGUAGES:
        return LANGUAGES[code.lower()]
    return LANGUAGES["hi"]


def detect_query_style(
    text: str,
    selected_lang: str,
    *,
    stt_language: str | None = None,
    stt_confidence: float | None = None,
    history_language: str | None = None,
) -> tuple[str, bool]:
    """Detect effective reply language and whether the query looks code-mixed.

    Returns (language_code, is_code_mixed).
    """
    res = detect_language_detailed(
        text,
        selected_lang=selected_lang,
        stt_language=stt_language,
        stt_confidence=stt_confidence,
        history_language=history_language,
    )
    return res.language, res.code_mixed
