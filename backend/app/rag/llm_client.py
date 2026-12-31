"""Unified LLM client supporting Gemini, OpenRouter, Groq, FreeLLMAPI, and local Ollama.

Uses `httpx` directly so no extra vendor SDK dependencies are required.
Routing is controlled by `LLM_PROVIDER`:
- `auto`: Gemini -> OpenRouter -> Groq -> FreeLLMAPI -> local Ollama -> extractive fallback
- `gemini`: Google Gemini API only
- `openrouter`: OpenRouter API only
- `groq`: Groq API only
- `freellmapi`: FreeLLMAPI local gateway only
- `ollama`: local Ollama only
- `local_extractive` / `extractive` / `none` / `disabled`: no LLM calls
"""

from __future__ import annotations

import logging
import time
from typing import Any
from urllib.parse import quote

import httpx

from ..config import settings
from .ollama_client import call_local_ollama_chat, select_local_ollama_model

logger = logging.getLogger(__name__)

_DISABLED_MODES = frozenset({"local_extractive", "extractive", "none", "disabled"})
_CLOUD_PREFIXES = ("gemini:", "openrouter:", "groq:", "freellmapi:")
_DEFAULT_AUTO_PRIORITY = ("gemini", "openrouter", "groq", "freellmapi", "ollama")

_GROQ_MODELS_CACHE: tuple[float, list[str]] = (0.0, [])
_FREELLMAPI_PROBE_CACHE: tuple[float, str, str] = (0.0, "", "unknown")
_LAST_FREELLMAPI_ROUTED_VIA: str | None = None


def _sanitize_error(exc: Exception, secret: str = "") -> str:
    msg = str(exc)
    if secret:
        msg = msg.replace(secret, "[REDACTED]")
    return msg


def _extract_openai_content(data: dict[str, Any], *, provider_label: str, model: str) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"{provider_label} model '{model}' returned no choices.")
    raw_content = (choices[0].get("message") or {}).get("content")
    if isinstance(raw_content, list):
        content = "".join(
            str(item.get("text") or "")
            for item in raw_content
            if isinstance(item, dict) and item.get("text")
        ).strip()
    else:
        content = str(raw_content or "").strip()
    if not content:
        raise RuntimeError(f"{provider_label} model '{model}' returned empty response.")
    return content


def _extract_error_detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str) and err.strip():
            return err.strip()
    except Exception:
        pass
    return resp.reason_phrase or f"HTTP {resp.status_code}"


def _format_http_error(
    provider_label: str,
    model: str,
    exc: httpx.HTTPStatusError,
    secret: str,
) -> RuntimeError:
    status = exc.response.status_code
    detail = _sanitize_error(_extract_error_detail(exc.response), secret)
    if status in (401, 403):
        return RuntimeError(f"{provider_label} authentication failed ({status}): {detail}")
    if status == 404:
        return RuntimeError(
            f"{provider_label} model '{model}' not found or inaccessible (404): {detail}"
        )
    if status == 429:
        return RuntimeError(f"{provider_label} rate limit exceeded (429): {detail}")
    return RuntimeError(f"{provider_label} HTTP error ({status}) for model '{model}': {detail}")


def _is_provider_enabled(name: str) -> bool:
    pref = settings.llm_provider.strip().lower()
    if pref in _DISABLED_MODES:
        return False
    return pref == "auto" or pref == name


def is_gemini_configured() -> bool:
    return bool(settings.gemini_api_key.strip() and settings.gemini_model.strip())


def is_openrouter_configured() -> bool:
    return bool(settings.openrouter_api_key.strip() and settings.openrouter_model.strip())


def is_groq_configured() -> bool:
    return bool(settings.groq_api_key.strip() and settings.groq_model.strip())


def is_freellmapi_configured() -> bool:
    return bool(settings.freellmapi_api_key.strip() and settings.freellmapi_model.strip())


def get_last_freellmapi_routed_via() -> str | None:
    return _LAST_FREELLMAPI_ROUTED_VIA


def list_groq_models(*, force_refresh: bool = False) -> list[str]:
    """Fetch available model IDs from Groq's `/models` catalogue (cached 60s)."""
    global _GROQ_MODELS_CACHE
    api_key = settings.groq_api_key.strip()
    if not api_key:
        return []
    now = time.monotonic()
    if not force_refresh and (now - _GROQ_MODELS_CACHE[0]) < 60.0 and _GROQ_MODELS_CACHE[1]:
        return list(_GROQ_MODELS_CACHE[1])
    url = f"{settings.groq_base_url}/models"
    try:
        resp = httpx.get(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5.0,
        )
        resp.raise_for_status()
        items = resp.json().get("data") or []
        models = sorted(
            str(m.get("id") or "").strip()
            for m in items
            if isinstance(m, dict) and str(m.get("id") or "").strip()
        )
        _GROQ_MODELS_CACHE = (now, models)
        return list(models)
    except Exception as exc:
        logger.debug("Groq model catalogue fetch failed: %s", _sanitize_error(exc, api_key))
        return []


def validate_groq_model(model: str | None = None, *, force_refresh: bool = False) -> tuple[bool, list[str]]:
    """Validate whether a model ID appears in Groq's `/models` catalogue."""
    target = (model or settings.groq_model).strip()
    catalogue = list_groq_models(force_refresh=force_refresh)
    if not target or not catalogue:
        return False, catalogue
    return target in catalogue, catalogue


def probe_freellmapi_status(*, force_refresh: bool = False) -> str:
    """Safely check FreeLLMAPI gateway reachability via GET `/models` (cached 15s, no inference)."""
    global _FREELLMAPI_PROBE_CACHE
    base_url = settings.freellmapi_base_url.strip()
    api_key = settings.freellmapi_api_key.strip()
    if not base_url:
        return "unconfigured"
    now = time.monotonic()
    cache_key = f"{base_url}|{'keyed' if api_key else 'nokey'}"
    if (
        not force_refresh
        and _FREELLMAPI_PROBE_CACHE[1] == cache_key
        and (now - _FREELLMAPI_PROBE_CACHE[0]) < 15.0
    ):
        return _FREELLMAPI_PROBE_CACHE[2]

    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = httpx.get(f"{base_url}/models", headers=headers, timeout=1.5)
        if resp.status_code == 200:
            state = "connected"
        elif resp.status_code in (401, 403):
            state = "auth_failed" if api_key else "reachable_auth_required"
        else:
            state = f"http_{resp.status_code}"
    except Exception:
        state = "unreachable"

    _FREELLMAPI_PROBE_CACHE = (now, cache_key, state)
    return state


def get_gemini_status(*, active_provider: str | None = None) -> dict[str, Any]:
    configured = is_gemini_configured()
    enabled = _is_provider_enabled("gemini")
    active = (active_provider or get_active_llm_provider_name()).startswith("gemini:")
    status = "configured" if configured else "unconfigured"
    if not enabled:
        status = "disabled"
    return {
        "configured": configured,
        "enabled": enabled,
        "active": active,
        "status": status,
        "model": settings.gemini_model,
        "base_url": settings.gemini_base_url,
    }


def get_openrouter_status(*, active_provider: str | None = None) -> dict[str, Any]:
    configured = is_openrouter_configured()
    enabled = _is_provider_enabled("openrouter")
    active = (active_provider or get_active_llm_provider_name()).startswith("openrouter:")
    status = "configured" if configured else "unconfigured"
    if not enabled:
        status = "disabled"
    return {
        "configured": configured,
        "enabled": enabled,
        "active": active,
        "status": status,
        "model": settings.openrouter_model,
        "base_url": settings.openrouter_base_url,
    }


def get_groq_status(*, active_provider: str | None = None) -> dict[str, Any]:
    configured = is_groq_configured()
    enabled = _is_provider_enabled("groq")
    active = (active_provider or get_active_llm_provider_name()).startswith("groq:")
    status = "configured" if configured else "unconfigured"
    if not enabled:
        status = "disabled"
    return {
        "configured": configured,
        "enabled": enabled,
        "active": active,
        "status": status,
        "model": settings.groq_model,
        "base_url": settings.groq_base_url,
    }


def get_freellmapi_status(
    *,
    active_provider: str | None = None,
    probe: bool = True,
) -> dict[str, Any]:
    configured = is_freellmapi_configured()
    enabled = _is_provider_enabled("freellmapi")
    active = (active_provider or get_active_llm_provider_name()).startswith("freellmapi:")
    if not enabled:
        conn_status = "disabled"
    elif probe:
        conn_status = probe_freellmapi_status()
    else:
        conn_status = "configured" if configured else "unconfigured"
    return {
        "configured": configured,
        "enabled": enabled,
        "active": active,
        "status": conn_status,
        "model": settings.freellmapi_model,
        "base_url": settings.freellmapi_base_url,
        "last_routed_via": _LAST_FREELLMAPI_ROUTED_VIA,
    }


def get_active_llm_provider_name() -> str:
    """Return the identifier of the preferred active LLM backend without making inference calls."""
    pref = settings.llm_provider.strip().lower()
    if pref in _DISABLED_MODES:
        return "local-grounded-extractive"
    if pref == "gemini":
        return f"gemini:{settings.gemini_model}" if is_gemini_configured() else "local-grounded-extractive"
    if pref == "openrouter":
        return f"openrouter:{settings.openrouter_model}" if is_openrouter_configured() else "local-grounded-extractive"
    if pref == "groq":
        return f"groq:{settings.groq_model}" if is_groq_configured() else "local-grounded-extractive"
    if pref == "freellmapi":
        return f"freellmapi:{settings.freellmapi_model}" if is_freellmapi_configured() else "local-grounded-extractive"
    if pref == "ollama":
        model = select_local_ollama_model()
        return f"ollama:{model}" if model else "local-grounded-extractive"

    # auto: Gemini -> OpenRouter -> Groq -> FreeLLMAPI -> local Ollama -> extractive
    for name in _DEFAULT_AUTO_PRIORITY:
        if name == "gemini" and is_gemini_configured():
            return f"gemini:{settings.gemini_model}"
        if name == "openrouter" and is_openrouter_configured():
            return f"openrouter:{settings.openrouter_model}"
        if name == "groq" and is_groq_configured():
            return f"groq:{settings.groq_model}"
        if name == "freellmapi" and is_freellmapi_configured():
            return f"freellmapi:{settings.freellmapi_model}"
        if name == "ollama":
            model = select_local_ollama_model()
            if model:
                return f"ollama:{model}"
    return "local-grounded-extractive"


def is_local_only_llm(active_provider: str | None = None) -> bool:
    """Return True when the active LLM backend does not route prompts through cloud APIs."""
    provider = active_provider or get_active_llm_provider_name()
    return not provider.startswith(_CLOUD_PREFIXES)


def call_gemini_chat(
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.12,
    max_tokens: int | None = None,
    timeout_s: float | None = None,
) -> tuple[str, str]:
    """Call Google Gemini REST `generateContent`. Returns (text, 'gemini:<model>')."""
    api_key = settings.gemini_api_key.strip()
    model = settings.gemini_model.strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    if not model:
        raise RuntimeError("GEMINI_MODEL is not configured.")

    model_path = quote(model.removeprefix("models/"), safe=".-_")
    url = f"{settings.gemini_base_url}/models/{model_path}:generateContent"

    payload: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens or settings.gemini_max_tokens,
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    try:
        resp = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=timeout_s or settings.gemini_timeout_s,
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise _format_http_error("Gemini", model, exc, api_key) from None
    except httpx.TimeoutException:
        raise RuntimeError(f"Gemini request timed out for model '{model}'.") from None
    except httpx.RequestError as exc:
        raise RuntimeError(f"Gemini request failed: {_sanitize_error(exc, api_key)}") from None

    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini model '{model}' returned no candidates.")

    parts = (candidates[0].get("content") or {}).get("parts") or []
    text_chunks = [
        str(p.get("text") or "")
        for p in parts
        if isinstance(p, dict) and p.get("text") and not p.get("thought")
    ]
    content = "".join(text_chunks).strip()
    if not content:
        raise RuntimeError(f"Gemini model '{model}' returned empty response.")
    return content, f"gemini:{model}"


def call_openrouter_chat(
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.12,
    max_tokens: int | None = None,
    timeout_s: float | None = None,
) -> tuple[str, str]:
    """Call OpenRouter OpenAI-compatible chat completions API. Returns (text, 'openrouter:<model>')."""
    api_key = settings.openrouter_api_key.strip()
    model = settings.openrouter_model.strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured.")
    if not model:
        raise RuntimeError("OPENROUTER_MODEL is not configured.")

    url = f"{settings.openrouter_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if settings.openrouter_site_url:
        headers["HTTP-Referer"] = settings.openrouter_site_url
    if settings.openrouter_app_name:
        headers["X-Title"] = settings.openrouter_app_name

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens or settings.openrouter_max_tokens,
    }

    try:
        resp = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=timeout_s or settings.openrouter_timeout_s,
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise _format_http_error("OpenRouter", model, exc, api_key) from None
    except httpx.TimeoutException:
        raise RuntimeError(f"OpenRouter request timed out for model '{model}'.") from None
    except httpx.RequestError as exc:
        raise RuntimeError(f"OpenRouter request failed: {_sanitize_error(exc, api_key)}") from None

    data = resp.json()
    content = _extract_openai_content(data, provider_label="OpenRouter", model=model)
    resolved_model = str(data.get("model") or model).strip() or model
    return content, f"openrouter:{resolved_model}"


def call_groq_chat(
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.12,
    max_tokens: int | None = None,
    timeout_s: float | None = None,
) -> tuple[str, str]:
    """Call Groq OpenAI-compatible chat completions API. Returns (text, 'groq:<model>')."""
    api_key = settings.groq_api_key.strip()
    model = settings.groq_model.strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    if not model:
        raise RuntimeError("GROQ_MODEL is not configured.")

    url = f"{settings.groq_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    # Use Groq's supported `max_completion_tokens` and avoid unsupported optional parameters.
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_completion_tokens": max_tokens or settings.groq_max_tokens,
    }

    try:
        resp = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=timeout_s or settings.groq_timeout_s,
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise _format_http_error("Groq", model, exc, api_key) from None
    except httpx.TimeoutException:
        raise RuntimeError(f"Groq request timed out for model '{model}'.") from None
    except httpx.RequestError as exc:
        raise RuntimeError(f"Groq request failed: {_sanitize_error(exc, api_key)}") from None

    data = resp.json()
    content = _extract_openai_content(data, provider_label="Groq", model=model)
    resolved_model = str(data.get("model") or model).strip() or model
    return content, f"groq:{resolved_model}"


def call_freellmapi_chat(
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.12,
    max_tokens: int | None = None,
    timeout_s: float | None = None,
) -> tuple[str, str]:
    """Call FreeLLMAPI OpenAI-compatible local gateway. Returns (text, 'freellmapi:<model>')."""
    global _LAST_FREELLMAPI_ROUTED_VIA
    api_key = settings.freellmapi_api_key.strip()
    model = settings.freellmapi_model.strip() or "auto"
    if not api_key:
        raise RuntimeError("FREELLMAPI_API_KEY is not configured.")

    url = f"{settings.freellmapi_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens or settings.freellmapi_max_tokens,
    }

    try:
        resp = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=timeout_s or settings.freellmapi_timeout_s,
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise _format_http_error("FreeLLMAPI", model, exc, api_key) from None
    except httpx.TimeoutException:
        raise RuntimeError(f"FreeLLMAPI request timed out for model '{model}'.") from None
    except httpx.RequestError as exc:
        raise RuntimeError(
            f"FreeLLMAPI gateway unreachable at {settings.freellmapi_base_url}: "
            f"{_sanitize_error(exc, api_key)}"
        ) from None

    routed_via = (
        resp.headers.get("x-routed-via") or resp.headers.get("X-Routed-Via") or ""
    ).strip() or None
    if routed_via:
        _LAST_FREELLMAPI_ROUTED_VIA = routed_via
        logger.debug("FreeLLMAPI routed via: %s (requested model=%s)", routed_via, model)

    data = resp.json()
    content = _extract_openai_content(data, provider_label="FreeLLMAPI", model=model)
    resolved_model = str(data.get("model") or model).strip() or model
    return content, f"freellmapi:{resolved_model}"


def call_llm_chat(
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.12,
    max_tokens: int | None = None,
    timeout_s: float | None = None,
) -> tuple[str, str]:
    """Dispatch chat completion according to `LLM_PROVIDER` with safe fallback in `auto` mode."""
    pref = settings.llm_provider.strip().lower()
    if pref in _DISABLED_MODES:
        raise RuntimeError("LLM disabled by LLM_PROVIDER setting.")

    dispatch: dict[str, Any] = {
        "gemini": call_gemini_chat,
        "openrouter": call_openrouter_chat,
        "groq": call_groq_chat,
        "freellmapi": call_freellmapi_chat,
        "ollama": call_local_ollama_chat,
    }
    configured_check: dict[str, Any] = {
        "gemini": is_gemini_configured,
        "openrouter": is_openrouter_configured,
        "groq": is_groq_configured,
        "freellmapi": is_freellmapi_configured,
        "ollama": lambda: True,
    }

    if pref in dispatch:
        return dispatch[pref](
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )

    # auto mode: Gemini -> OpenRouter -> Groq -> FreeLLMAPI -> local Ollama
    errors: list[str] = []
    for name in _DEFAULT_AUTO_PRIORITY:
        if not configured_check[name]():
            continue
        try:
            return dispatch[name](
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
            )
        except Exception as exc:
            logger.warning("LLM provider '%s' failed (%s); trying next provider.", name, exc)
            errors.append(f"{name}: {exc}")

    raise RuntimeError("No LLM provider succeeded (" + "; ".join(errors) + ").")
