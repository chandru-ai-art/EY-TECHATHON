"""Automatic multilingual and code-mixed language detection for 9 Indian languages + English.

Combines:
1. Unicode script distribution (with Hindi vs. Marathi Devanagari disambiguation).
2. Romanized code-mix marker lexicons (Hinglish, Tanglish, Teluglish, Kanglish,
   Benglish, Marathish, Gujlish, Punglish).
3. Optional STT-detected language signal (`stt_language` + confidence).
4. Optional previous-turn conversation continuity for ambiguous short follow-ups.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[A-Za-z]+", re.UNICODE)

# Unicode script block ranges
SCRIPT_RANGES: list[tuple[str, int, int]] = [
    ("bn", 0x0980, 0x09FF),
    ("pa", 0x0A00, 0x0A7F),
    ("gu", 0x0A80, 0x0AFF),
    ("ta", 0x0B80, 0x0BFF),
    ("te", 0x0C00, 0x0C7F),
    ("kn", 0x0C80, 0x0CFF),
    ("ml", 0x0D00, 0x0D7F),
    ("devanagari", 0x0900, 0x097F),  # Hindi / Marathi
]

# Marathi-distinctive Devanagari words/characters (e.g., 'ळ' U+0933, common suffixes)
MARATHI_DEVANAGARI_MARKERS: set[str] = {
    "कसे", "काय", "कधी", "कुठे", "कोण", "किती", "आहे", "आहेत", "नाही", "मला",
    "माझे", "माझी", "माझा", "तुमचे", "तुमची", "तुमचा", "कागदपत्रे", "कागदपत्र",
    "करावे", "करायचे", "पाहिजे", "मिळते", "मिळेल", "सांगा", "येथे", "माहिती",
    "शासन", "योजना", "अर्ज", "पेन्शन", "वृद्धापकाळ", "शेतकरी", "रेशन", "लागतात",
}

# Romanized (Latin-script) conversational/civic markers per language.
# Keep words distinctive to avoid false positives on plain English sentences.
ROMANIZED_MARKERS: dict[str, set[str]] = {
    "hi": {
        "mujhe", "mera", "meri", "mere", "tumhe", "aapka", "aapki", "aapke", "humara",
        "kaise", "kaisa", "kaisi", "kya", "kab", "kahan", "kaun", "kitna", "kitni",
        "hai", "hain", "hoga", "hogi", "honge", "tha", "thi", "nahi", "nahin",
        "banwana", "banaye", "banwa", "batao", "bataye", "batayein", "chahiye",
        "kagaz", "kagazat", "dastavez", "yojana", "sarkar", "sarkari", "kist",
        "paisa", "paise", "milega", "milegi", "milta", "milti", "karna", "karein",
        "khata", "umar", "saal", "muft", "ilaj", "dawa", "aspatal", "madad",
        "zaruri", "kripya", "bujurg", "budhapa", "kisan",
    },
    "ta": {
        "enakku", "enaku", "epdi", "eppadi", "enna", "enga", "enge", "eppo", "eppothu",
        "yaar", "evlo", "evvalavu", "iruku", "irukku", "illai", "illa", "venum",
        "vendum", "sollunga", "sollu", "pannanum", "pannalam", "vaanganum", "kidaikkum",
        "kidaikum", "thitta", "thittam", "aavanam", "aavanangal", "vinnappam",
        "mudiyum", "mudiyuma", "thevai", "arivu", "panam", "vayasu", "maruthuvam",
        "romba", "nandri", "vanakkam", "aama", "irukka",
    },
    "te": {
        "naaku", "naku", "ela", "elaga", "emi", "emiti", "ekkada", "eppudu", "evaru",
        "entha", "undi", "undha", "ledu", "kavali", "kaavali", "cheppandi", "cheppu",
        "cheyali", "cheyyali", "teeskovaali", "vastundi", "padhakam", "pathakam",
        "patralu", "darakhastu", "dabbu", "sahayam", "vayasu", "arogyam", "dhanyavadalu",
        "namaskaram", "avunu", "lekapothe", "kudaradu",
    },
    "kn": {
        "nanage", "hege", "yaake", "yenu", "enu", "elli", "yavaga", "yaaru", "eshtu",
        "ide", "idhe", "illa", "beku", "bekagide", "heli", "heliri", "madbeku",
        "maadbeku", "sigutte", "siguttade", "yojane", "dakhale", "dakhalegalu",
        "arji", "hana", "sahaya", "vayassu", "arogya", "dhanyavadagalu", "namaskara",
        "howdu", "gottilla", "tumba",
    },
    "bn": {
        "amar", "amake", "kivabe", "kibhabe", "kemon", "kothay", "kokhon", "ke", "koto",
        "ache", "achhe", "nei", "na", "lagbe", "chai", "bolun", "bolo", "korbo",
        "korte", "pabo", "pawa", "prokolpo", "kagoj", "kagojpotro", "abedon",
        "taka", "sahajjo", "boyosh", "chikitsha", "dhonnobad", "nomoshkar", "dorkar",
    },
    "mr": {
        "mala", "majhe", "majhi", "majha", "tumcha", "tumchi", "kase", "kasa", "kashi",
        "kay", "kadhi", "kuthe", "kon", "kiti", "aahe", "ahe", "aahet", "nahi",
        "pahije", "sanga", "karayche", "karave", "milte", "milel", "kagadpatre",
        "arj", "paise", "madat", "vay", "arogya", "dhanyavad", "namaskar", "krupa",
        "shasan", "shetkari",
    },
    "gu": {
        "mane", "maru", "mari", "maro", "tamaro", "tamari", "kevi", "kevu", "keva",
        "shu", "shun", "kyare", "kya", "kon", "ketlu", "che", "chhe", "nathi",
        "joiye", "kaho", "karvu", "karsho", "malse", "malshe", "kagaliyo", "dastavej",
        "arji", "paisa", "madad", "umar", "arogya", "aabhar", "namaste", "sarkari",
        "khedut",
    },
    "pa": {
        "mainu", "menu", "mera", "meri", "mere", "tuhada", "kiven", "kive", "ki",
        "kado", "kithe", "kaun", "kinna", "hai", "haiga", "nahi", "chahida",
        "dasso", "daso", "karna", "milega", "miluga", "kaagaz", "dastaavez",
        "arzi", "paise", "madad", "umar", "sehat", "dhannvaad", "sat", "sri",
        "kisan", "bujurg",
    },
    "ml": {
        "enikku", "eniku", "engane", "entha", "enthu", "evide", "eppol", "aaru",
        "ethra", "undu", "illa", "venam", "parayoo", "parayamo", "cheyyanam",
        "kittum", "kittumo", "padhathi", "rekhakal", "apeksha", "sahayam",
        "panam", "vayasu", "arogyam", "nandi", "namaskaram", "athe", "venda",
    },
}

# Unambiguous English function words to distinguish pure English from code-mix
ENGLISH_MARKERS: set[str] = {
    "the", "is", "are", "was", "were", "what", "how", "when", "where", "which",
    "who", "why", "can", "could", "should", "would", "do", "does", "did", "have",
    "has", "need", "needs", "required", "documents", "document", "apply", "for",
    "with", "from", "about", "this", "that", "my", "your", "please", "tell", "me",
    "give", "explain", "summary", "summarize", "compare", "check", "eligible",
    "eligibility", "status", "fee", "fees", "helpline", "number", "pension",
}

SUPPORTED_LANGS = {"hi", "en", "ta", "te", "kn", "ml", "bn", "mr", "gu", "pa"}


@dataclass(frozen=True)
class LanguageDetectionResult:
    language: str
    script: str
    code_mixed: bool
    confidence: float
    source: str  # "script" | "romanized" | "stt" | "history" | "selected" | "default"


def detect_script(text: str) -> tuple[str | None, dict[str, int]]:
    """Count characters across Indic script blocks and return dominant script (or 'latin')."""
    counts: dict[str, int] = {}
    latin = 0
    for ch in text:
        cp = ord(ch)
        if ("a" <= ch.lower() <= "z"):
            latin += 1
            continue
        for label, start, end in SCRIPT_RANGES:
            if start <= cp <= end:
                counts[label] = counts.get(label, 0) + 1
                break
    if counts:
        dominant = max(counts, key=counts.get)
        return dominant, {**counts, "latin": latin}
    if latin > 0:
        return "latin", {"latin": latin}
    return None, {}


def _is_marathi_devanagari(text: str, selected_lang: str) -> bool:
    if "ळ" in text:
        return True
    words = {w.strip("?!.,।:;\"'()") for w in text.split()}
    mr_hits = len(words & MARATHI_DEVANAGARI_MARKERS)
    if mr_hits >= 2:
        return True
    if selected_lang == "mr" and mr_hits >= 0:
        return True
    return False


def detect_language_detailed(
    text: str,
    selected_lang: str = "auto",
    *,
    stt_language: str | None = None,
    stt_confidence: float | None = None,
    history_language: str | None = None,
) -> LanguageDetectionResult:
    """Detect effective reply language, script, and code-mixing status."""
    cleaned = (text or "").strip()
    sel = (selected_lang or "auto").strip().lower()
    if sel not in SUPPORTED_LANGS:
        sel = "auto"

    if not cleaned:
        fallback = sel if sel != "auto" else (stt_language if stt_language in SUPPORTED_LANGS else "en")
        return LanguageDetectionResult(fallback, "none", False, 0.2, "default")

    script, counts = detect_script(cleaned)
    latin_count = counts.get("latin", 0)

    # 1. Native Indic script detection (highest confidence)
    if script and script != "latin":
        indic_count = counts.get(script, 0)
        is_mixed = latin_count >= 4 and (latin_count / max(1, indic_count + latin_count)) >= 0.20
        if script == "devanagari":
            lang = "mr" if _is_marathi_devanagari(cleaned, sel) else "hi"
        else:
            lang = script
        return LanguageDetectionResult(
            language=lang,
            script=script,
            code_mixed=is_mixed,
            confidence=0.96 if not is_mixed else 0.90,
            source="script",
        )

    # 2. Latin script -> check Romanized Indic code-mixing markers
    tokens = [t.lower() for t in _TOKEN_RE.findall(cleaned)]
    token_set = set(tokens)
    en_hits = len(token_set & ENGLISH_MARKERS)

    best_lang = None
    best_hits = 0
    best_ratio = 0.0
    for code, markers in ROMANIZED_MARKERS.items():
        overlap = token_set & markers
        hits = len(overlap)
        if hits == 0:
            continue
        # Mild tie-breaker toward user's selected/STT/history language for shared Indo-Aryan words
        bonus = 0.0
        if sel == code:
            bonus += 0.35
        if stt_language == code:
            bonus += 0.25
        if history_language == code:
            bonus += 0.15
        score = hits + bonus
        ratio = hits / max(1, len(tokens))
        if score > best_hits or (score == best_hits and ratio > best_ratio):
            best_lang = code
            best_hits = hits
            best_ratio = ratio

    if best_lang is not None and (best_hits >= 2 or (best_hits == 1 and len(tokens) <= 7 and en_hits <= 3)):
        return LanguageDetectionResult(
            language=best_lang,
            script="latin",
            code_mixed=True,
            confidence=min(0.92, 0.58 + 0.12 * best_hits),
            source="romanized",
        )

    # 3. Trust explicit STT language hint if strong and no conflicting script
    if stt_language and stt_language.lower() in SUPPORTED_LANGS and (stt_confidence or 0.0) >= 0.65:
        stt_l = stt_language.lower()
        if stt_l != "en" or en_hits >= 1:
            return LanguageDetectionResult(
                language=stt_l,
                script="latin",
                code_mixed=(stt_l != "en"),
                confidence=float(stt_confidence or 0.7),
                source="stt",
            )

    # 4. Short ambiguous follow-up (e.g. "fees?", "ok", "28") -> inherit history or user selection
    if len(tokens) <= 2 and history_language in SUPPORTED_LANGS and sel == "auto":
        return LanguageDetectionResult(
            language=history_language,
            script="latin",
            code_mixed=False,
            confidence=0.55,
            source="history",
        )

    # 5. Clear English query or explicit language selection
    if en_hits >= 1 and (sel == "auto" or sel == "en" or en_hits >= 2):
        return LanguageDetectionResult(
            language="en",
            script="latin",
            code_mixed=False,
            confidence=min(0.93, 0.65 + 0.08 * en_hits),
            source="script",
        )

    if sel != "auto":
        return LanguageDetectionResult(sel, "latin", False, 0.6, "selected")

    return LanguageDetectionResult("en", "latin", False, 0.5, "default")
