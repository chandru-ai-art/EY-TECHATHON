"""Grounded answer generation using Gemini / OpenRouter / Groq / FreeLLMAPI / local Ollama + extractive fallback.

Includes post-generation grounding verification (numeric fidelity & refusal detection).
"""

from __future__ import annotations

import logging
import re
from typing import Any

from ..config import settings
from ..languages import get_language
from .llm_client import call_llm_chat, get_active_llm_provider_name

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are NAMI, a helpful, patient multilingual assistant for Indian citizens.
Answer the user's question in 2 to 4 short, simple sentences using ONLY the facts written inside SOURCES.
Copy exact numbers, amounts, dates, and steps accurately from SOURCES.
Never guess or add outside knowledge.
Only if SOURCES truly do not answer the question, reply with the exact refusal phrase given in the prompt.
Write plain text with no markdown symbols (no **, ##, or backticks).
"""

_NUMBER_RE = re.compile(r"\b\d[\d,./-]*\b")


def _build_user_prompt(
    question: str,
    chunks: list[dict[str, Any]],
    history: list[dict[str, Any]],
    reply_lang: str,
    is_hinglish: bool,
    simplify: bool,
    previous_answer: str | None,
) -> str:
    lang = get_language(reply_lang)
    doc_blocks = []
    for i, c in enumerate(chunks[:4], start=1):
        loc = f"Page {c['page']}" if c.get("page") else (c.get("section") or "Section")
        doc_blocks.append(f"[SOURCE {i}] {c['document_name']} ({loc}):\n{str(c['text'])[:900]}")
    context = "\n\n".join(doc_blocks)

    hist_lines = []
    for h in history[-4:]:
        role = "Citizen" if h["role"] == "user" else "NAMI"
        hist_lines.append(f"{role}: {str(h['content'])[:280]}")
    history_block = "\n".join(hist_lines) if hist_lines else "None"

    if is_hinglish and reply_lang == "hi":
        style_note = (
            "The user asked in Hinglish (Hindi + English mix). Reply in simple, warm Hindi "
            "(Devanagari script) keeping everyday terms like OTP, Aadhaar, CSC, PM-KISAN clear."
        )
    elif is_hinglish and reply_lang == "ta":
        style_note = (
            "The user asked in Tanglish (Tamil + English mix). Reply in clear, natural Tamil-English "
            "mix (easy Tanglish or simple Tamil script) keeping terms like OTP, Aadhaar, CSC clear."
        )
    elif is_hinglish and reply_lang == "ml":
        style_note = (
            "The user asked in Manglish (Malayalam + English mix). Reply in clear, natural Malayalam-English "
            "mix keeping terms like OTP, Aadhaar, CSC clear."
        )
    elif is_hinglish:
        style_note = (
            f"The user asked in code-mixed {lang.name_en} + English. Reply naturally in simple "
            f"{lang.name_en} ({lang.name_native}) keeping common terms like OTP, Aadhaar, CSC clear."
        )
    else:
        style_note = (
            f"IMPORTANT: Write your final answer in {lang.name_en} ({lang.name_native}) script."
        )

    simplify_note = ""
    if simplify:
        simplify_note = (
            "\nSPECIAL INSTRUCTION: Explain in MUCH simpler, shorter everyday words "
            "as if speaking kindly to a 65-year-old. Maximum 3 very short sentences.\n"
        )
        if previous_answer:
            simplify_note += (
                f"Previous answer to simplify (using ONLY the sources): {previous_answer[:450]}\n"
            )

    return (
        f"SOURCES:\n{context}\n\n"
        f"CONVERSATION HISTORY:\n{history_block}\n\n"
        f"QUESTION: {question}\n"
        f"{style_note}{simplify_note}\n"
        f"Instructions: Write the direct answer from SOURCES right now in plain sentences. "
        f"Use the exact refusal phrase ONLY if SOURCES contain zero relevant facts: {lang.not_found_message}\n\n"
        f"ANSWER:"
    )


def _clean_markdown_for_speech(line: str) -> str:
    line = re.sub(r"<think>.*?</think>", "", line, flags=re.DOTALL)
    line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
    line = re.sub(r"__([^_]+)__", r"\1", line)
    line = re.sub(r"`([^`]+)`", r"\1", line)
    line = re.sub(r"^#{1,4}\s*", "", line)
    line = re.sub(r"^(?:ANSWER|Answer|उत्तर)\s*:\s*", "", line.strip())
    return line.strip()


def _is_degenerate_llm_output(text: str) -> bool:
    """Catch small-model prompt echoing or control-token artifacts."""
    low = text.lower()
    if len(text.strip()) < 4:
        return True
    if "[source " in low or low.startswith("sources:"):
        return True
    if re.search(r"/(?:no_refusal|no_think|think)\b", low):
        return True
    return False


def _is_primarily_devanagari(text: str) -> bool:
    dev = sum(1 for ch in text if 0x0900 <= ord(ch) <= 0x097F)
    lat = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    return dev > 0 and dev >= lat * 0.4


def _is_primarily_latin(text: str) -> bool:
    dev = sum(1 for ch in text if 0x0900 <= ord(ch) <= 0x097F)
    lat = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    return lat > 0 and lat > dev * 1.5


def verify_answer_grounding(answer: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Lightweight deterministic check catching fabricated numbers not present in sources."""
    source_text = " ".join(str(c.get("text", "")) for c in chunks)
    source_nums = {n.replace(",", "") for n in _NUMBER_RE.findall(source_text)}
    answer_nums = {n.replace(",", "") for n in _NUMBER_RE.findall(answer)}
    # Ignore tiny list ordinals (1..5) and single-digit markers
    unsupported_nums = sorted(
        n for n in answer_nums if n not in source_nums and len(n) >= 3
    )
    return {
        "numbers_supported": len(unsupported_nums) == 0,
        "unsupported_numbers": unsupported_nums,
    }


def _extractive_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    reply_lang: str,
    is_hinglish: bool,
    simplify: bool,
) -> str:
    """Strict zero-hallucination extractive answer builder used when Ollama is unavailable."""
    lang = get_language(reply_lang)
    want_hindi = reply_lang in ("hi", "mr") or (is_hinglish and reply_lang == "hi")

    selected_lines: list[str] = []
    seen: set[str] = set()

    max_chunks = 1 if simplify else 2
    for chunk in chunks[:max_chunks]:
        raw_lines = [ln.strip() for ln in chunk["text"].split("\n") if ln.strip()]
        if want_hindi:
            script_lines = [ln for ln in raw_lines if _is_primarily_devanagari(ln)]
            substantive = [ln for ln in script_lines if len(ln) >= 65]
            chosen = script_lines if substantive else raw_lines
        else:
            latin_lines = [ln for ln in raw_lines if _is_primarily_latin(ln)]
            chosen = latin_lines if len(latin_lines) >= 2 else raw_lines

        for ln in chosen:
            if ln.startswith(("# NAMI", "Document:", "Languages:", "Last Updated:", "Issuing Office:")):
                continue
            cleaned = _clean_markdown_for_speech(ln)
            if not cleaned or len(cleaned) < 6:
                continue
            key = cleaned.lower()[:60]
            if key in seen:
                continue
            seen.add(key)
            selected_lines.append(cleaned)
            if simplify and len(selected_lines) >= 4:
                break
            if not simplify and len(selected_lines) >= 8:
                break
        if (simplify and len(selected_lines) >= 4) or (not simplify and len(selected_lines) >= 8):
            break

    if not selected_lines:
        return lang.not_found_message

    body = "\n".join(selected_lines)
    if simplify:
        return f"{lang.simpler_prefix}\n{body}"

    if reply_lang not in ("hi", "en", "mr") and not is_hinglish:
        note = {
            "ta": "(அதிகாரப்பூர்வ ஆவணத்திலிருந்து — முழு மொழிபெயர்ப்பிற்கு உள்ளூர் Ollama Qwen3 மாதிரியை இயக்கவும்)\n",
            "te": "(అధికారిక పత్రం నుండి — పూర్తి అనువాదానికి స్థానిక Ollama Qwen3 మోడల్‌ను ప్రారంభించండి)\n",
            "kn": "(ಅಧಿಕೃತ ದಾಖಲೆಯಿಂದ — ಪೂರ್ಣ ಅನುವಾದಕ್ಕಾಗಿ ಸ್ಥಳೀಯ Ollama Qwen3 ಮಾದರಿಯನ್ನು ಚಾಲನೆ ಮಾಡಿ)\n",
            "bn": "(সরকারি নথি থেকে — পূর্ণ অনুবাদের জন্য স্থানীয় Ollama Qwen3 চালু করুন)\n",
            "gu": "(સત્તાવાર દસ્તાવેજમાંથી — સંપૂર્ણ અનુવાદ માટે સ્થાનિક Ollama Qwen3 શરૂ કરો)\n",
            "pa": "(ਸਰਕਾਰੀ ਦਸਤਾਵੇਜ਼ ਤੋਂ — ਪੂਰੇ ਅਨੁਵਾਦ ਲਈ ਲੋਕਲ Ollama Qwen3 ਚਲਾਓ)\n",
        }.get(reply_lang, "")
        return note + body

    return body


def classify_answer_source(provider: str | None) -> str:
    """Explicitly distinguish real LLM output from extractive fallbacks."""
    p = (provider or "").lower()
    llm_prefixes = (
        "ollama:",
        "gemini:",
        "openrouter:",
        "groq:",
        "freellmapi:",
        "general:ollama:",
        "general:gemini:",
        "general:openrouter:",
        "general:groq:",
        "general:freellmapi:",
        "dual:ollama:",
        "dual:gemini:",
        "dual:openrouter:",
        "dual:groq:",
        "dual:freellmapi:",
    )
    if p.startswith(llm_prefixes):
        return "llm"
    if "policy" in p or "router" in p or "journey" in p:
        return "policy_guardrail"
    if "unavailable" in p or "no-doc" in p:
        return "unavailable"
    return "extractive_fallback"


def compute_evidence_state(
    *,
    grounded: bool,
    grounding_layer: str,
    sources: list[Any],
    answer_text: str = "",
) -> str:
    """Classify answer support into one of the four explicit evidence states."""
    if not grounded or grounding_layer == "unavailable" or not sources:
        return "NOT_FOUND"
    low = (answer_text or "").lower()
    if any(cue in low for cue in ("conflict", "contradict", "discrepanc", "differs from", "both sides")):
        return "CONFLICTING_SOURCES"
    top_scores = [float(getattr(s, "score", 0.0) if not isinstance(s, dict) else s.get("score", 0.0)) for s in sources[:3]]
    best = max(top_scores) if top_scores else 0.0
    if best >= 0.42:
        return "VERIFIED"
    return "PARTIALLY_SUPPORTED"


def get_active_llm_name() -> str:
    return get_active_llm_provider_name()


def generate_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    history: list[dict[str, Any]],
    reply_lang: str,
    is_hinglish: bool,
    simplify: bool = False,
    previous_answer: str | None = None,
) -> tuple[str, str]:
    """Return (answer_text, provider_used) using configured LLM provider or extractive fallback."""
    pref = settings.llm_provider.strip().lower()
    if pref in ("auto", "ollama", "gemini", "openrouter", "groq", "freellmapi"):
        prompt = _build_user_prompt(
            question=question,
            chunks=chunks,
            history=history,
            reply_lang=reply_lang,
            is_hinglish=is_hinglish,
            simplify=simplify,
            previous_answer=previous_answer,
        )
        try:
            raw_text, provider = call_llm_chat(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.12,
                max_tokens=None,
            )
            cleaned = _clean_markdown_for_speech(raw_text)
            if cleaned and not _is_degenerate_llm_output(cleaned):
                check = verify_answer_grounding(cleaned, chunks)
                if not check["numbers_supported"]:
                    logger.warning(
                        "LLM answer contained unsupported numbers %s; falling back to extractive.",
                        check["unsupported_numbers"],
                    )
                else:
                    return cleaned, provider
            elif cleaned:
                logger.warning("LLM output looked degenerate/echoed; falling back to extractive.")
        except Exception as exc:
            logger.warning("LLM generation unavailable (%s); using extractive fallback.", exc)

    answer = _extractive_grounded_answer(
        question=question,
        chunks=chunks,
        reply_lang=reply_lang,
        is_hinglish=is_hinglish,
        simplify=simplify,
    )
    return answer, "local-grounded-extractive"
