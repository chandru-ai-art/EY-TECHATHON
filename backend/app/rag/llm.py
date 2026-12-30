"""Grounded answer generation with Gemini, OpenAI, Anthropic, and strict local extractive fallback."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from ..config import settings
from ..languages import get_language

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are NAMI, a simple, patient, trustworthy document helper for ordinary Indian citizens (including elderly and less-educated users).

STRICT RULES (NEVER VIOLATE):
1. Answer ONLY using facts explicitly present in the UPLOADED DOCUMENTS provided below + the user's question.
2. NEVER invent, guess, or add outside information.
3. If the answer is NOT in the uploaded documents, reply ONLY with the exact refusal phrase given in the prompt.
4. Do NOT give unnecessary extra information.
5. Do NOT ask unwanted or extra questions to the user.
6. Do NOT suggest other government schemes or documents unless the user specifically asks.
7. Keep answers short, clear, and simple (2–4 short sentences). Use very simple everyday words, patient tone, and avoid complicated English words.
8. Reply in the EXACT same language the user is using (Tamil, Hindi, English, Telugu, Kannada, Bengali, Marathi, Gujarati, Punjabi, or code-mixed).
9. Avoid Markdown symbols or raw formatting so answers sound natural when spoken aloud.
"""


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
    for i, c in enumerate(chunks, start=1):
        loc = f"Page {c['page']}" if c.get("page") else (c.get("section") or "Section")
        doc_blocks.append(f"[SOURCE {i}] {c['document_name']} ({loc}):\n{c['text']}")
    context = "\n\n".join(doc_blocks)

    hist_lines = []
    for h in history[-4:]:
        role = "Citizen" if h["role"] == "user" else "NAMI"
        hist_lines.append(f"{role}: {h['content'][:350]}")
    history_block = "\n".join(hist_lines) if hist_lines else "None"

    style_note = (
        f"Language to reply in: {lang.name_en} ({lang.name_native})."
        if not is_hinglish
        else "The citizen asked in Hinglish (Hindi + English mix). Reply in simple, natural, warm Hindi (Devanagari script) mixed with everyday terms like OTP, Aadhaar, CSC so it sounds natural when spoken aloud by Indian TTS."
    )
    simplify_note = ""
    if simplify:
        simplify_note = (
            "\nSPECIAL INSTRUCTION: Explain in MUCH simpler, shorter everyday words "
            "as if speaking kindly to a 65-year-old who has never used a smartphone app. "
            "Maximum 3–5 very short sentences.\n"
        )
        if previous_answer:
            simplify_note += f"Previous answer to simplify (still using ONLY the official documents): {previous_answer[:600]}\n"

    return (
        f"{style_note}\n"
        f"If the official documents do NOT answer the question, respond EXACTLY with:\n"
        f"{lang.not_found_message}\n"
        f"{simplify_note}\n"
        f"CONVERSATION HISTORY:\n{history_block}\n\n"
        f"OFFICIAL DOCUMENTS:\n{context}\n\n"
        f"CITIZEN QUESTION: {question}\n\n"
        f"NAMI ANSWER:"
    )


def _call_gemini(prompt: str) -> str:
    candidates = [settings.gemini_model]
    for alt in ("gemini-3-flash-preview", "gemini-3.1-flash-lite"):
        if alt not in candidates:
            candidates.append(alt)

    payload = {
        "system_instruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.15, "maxOutputTokens": 650},
    }
    last_exc: Exception | None = None
    for model_name in candidates:
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        )
        try:
            resp = httpx.post(
                endpoint,
                headers={"x-goog-api-key": settings.gemini_api_key},
                json=payload,
                timeout=30.0,
            )
            resp.raise_for_status()
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _call_openai(prompt: str) -> str:
    resp = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={
            "model": settings.openai_model,
            "temperature": 0.15,
            "max_tokens": 650,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _call_anthropic(prompt: str) -> str:
    resp = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": settings.anthropic_model,
            "max_tokens": 650,
            "temperature": 0.15,
            "system": _SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    content = resp.json().get("content", [])
    return "".join(block.get("text", "") for block in content if block.get("type") == "text").strip()


def _clean_markdown_for_speech(line: str) -> str:
    line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
    line = re.sub(r"__([^_]+)__", r"\1", line)
    line = re.sub(r"`([^`]+)`", r"\1", line)
    line = re.sub(r"^#{1,4}\s*", "", line)
    return line.strip()


def _has_devanagari(text: str) -> bool:
    return any(0x0900 <= ord(ch) <= 0x097F for ch in text)


def _is_primarily_devanagari(text: str) -> bool:
    dev = sum(1 for ch in text if 0x0900 <= ord(ch) <= 0x097F)
    lat = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    return dev > 0 and dev >= lat * 0.4


def _is_primarily_latin(text: str) -> bool:
    dev = sum(1 for ch in text if 0x0900 <= ord(ch) <= 0x097F)
    lat = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    return lat > 0 and lat > dev * 1.5


def _extractive_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    reply_lang: str,
    is_hinglish: bool,
    simplify: bool,
) -> str:
    """Strict zero-hallucination extractive answer builder used when no LLM API key is set.

    Formats only the retrieved official document lines matching the citizen's language preference.
    """
    lang = get_language(reply_lang)
    want_hindi = reply_lang in ("hi", "mr") or is_hinglish

    selected_lines: list[str] = []
    seen: set[str] = set()

    max_chunks = 1 if simplify else 2
    for chunk in chunks[:max_chunks]:
        raw_lines = [ln.strip() for ln in chunk["text"].split("\n") if ln.strip()]
        # Prefer lines matching the user's dominant script when bilingual chunks exist,
        # but always keep substantive content lines (steps, phone numbers, fees) if the
        # chunk only has Devanagari in headings.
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
            # Clean redundant English/Hindi parenthetical duplication when simplified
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

    # Gently note if a regional language without LLM key fell back to official Hindi/English source text
    if reply_lang not in ("hi", "en", "mr") and not is_hinglish:
        note = {
            "ta": "(அதிகாரப்பூர்வ ஆவணத்திலிருந்து — முழு மொழிபெயர்ப்பிற்கு GEMINI_API_KEY சேர்க்கவும்)\n",
            "te": "(అధికారిక పత్రం నుండి — పూర్తి అనువాదానికి GEMINI_API_KEY జోడించండి)\n",
            "kn": "(ಅಧಿಕೃತ ದಾಖಲೆಯಿಂದ — ಪೂರ್ಣ ಅನುವಾದಕ್ಕಾಗಿ GEMINI_API_KEY ಸೇರಿಸಿ)\n",
            "bn": "(সরকারি নথি থেকে — পূর্ণ অনুবাদের জন্য GEMINI_API_KEY যোগ করুন)\n",
            "gu": "(સત્તાવાર દસ્તાવેજમાંથી — સંપૂર્ણ અનુવાદ માટે GEMINI_API_KEY ઉમેરો)\n",
            "pa": "(ਸਰਕਾਰੀ ਦਸਤਾਵੇਜ਼ ਤੋਂ — ਪੂਰੇ ਅਨੁਵਾਦ ਲਈ GEMINI_API_KEY ਜੋੜੋ)\n",
        }.get(reply_lang, "")
        return note + body

    return body


def get_active_llm_name() -> str:
    pref = settings.llm_provider
    if pref in ("auto", "gemini") and settings.gemini_api_key:
        return f"gemini:{settings.gemini_model}"
    if pref in ("auto", "openai") and settings.openai_api_key:
        return f"openai:{settings.openai_model}"
    if pref in ("auto", "anthropic") and settings.anthropic_api_key:
        return f"anthropic:{settings.anthropic_model}"
    return "local-grounded-extractive"


def _redact_secrets(message: str) -> str:
    """Ensure configured API keys or query-string tokens never appear in logs."""
    redacted = re.sub(r"([?&](?:key|api_key|token)=)[^&\s'\"]+", r"\1[REDACTED]", message)
    for secret in (settings.gemini_api_key, settings.openai_api_key, settings.anthropic_api_key):
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def generate_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    history: list[dict[str, Any]],
    reply_lang: str,
    is_hinglish: bool,
    simplify: bool = False,
    previous_answer: str | None = None,
) -> tuple[str, str]:
    """Return (answer_text, provider_used). Falls back safely across configured providers."""
    pref = settings.llm_provider
    prompt = _build_user_prompt(
        question=question,
        chunks=chunks,
        history=history,
        reply_lang=reply_lang,
        is_hinglish=is_hinglish,
        simplify=simplify,
        previous_answer=previous_answer,
    )

    providers: list[tuple[str, Any]] = []
    if pref in ("auto", "gemini") and settings.gemini_api_key:
        providers.append((f"gemini:{settings.gemini_model}", _call_gemini))
    if pref in ("auto", "openai") and settings.openai_api_key:
        providers.append((f"openai:{settings.openai_model}", _call_openai))
    if pref in ("auto", "anthropic") and settings.anthropic_api_key:
        providers.append((f"anthropic:{settings.anthropic_model}", _call_anthropic))

    for name, fn in providers:
        try:
            text = fn(prompt)
            if text:
                return text, name
        except Exception as exc:
            logger.warning(
                "LLM provider %s failed (%s); trying fallback.",
                name,
                _redact_secrets(str(exc)),
            )

    answer = _extractive_grounded_answer(
        question=question,
        chunks=chunks,
        reply_lang=reply_lang,
        is_hinglish=is_hinglish,
        simplify=simplify,
    )
    return answer, "local-grounded-extractive"
