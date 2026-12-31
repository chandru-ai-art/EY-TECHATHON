"""Shared 100% local Ollama client for Qwen3 (Apache 2.0).

Used uniformly by:
- Mode B approved RAG (`rag/llm.py`)
- Mode A document intelligence (`document_intelligence/answer_engine.py`)
- General educational explanations (`assistant/source_selector.py`)

Features:
- Disables Qwen3 hidden thinking mode (`think: false`) by default for fast CPU RAG.
- Caps context (`num_ctx: 2048`) and bounds memory via `keep_alive: 60s`.
- Coordinates with `model_manager` so Whisper/Piper release RAM before Ollama loads.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from typing import Any

import httpx

from ..config import settings
from ..runtime.model_manager import get_memory_snapshot, model_manager

logger = logging.getLogger(__name__)

_MODEL_LIST_CACHE: tuple[float, list[str]] = (0.0, [])


def list_local_ollama_models(*, force_refresh: bool = False) -> list[str]:
    """Return locally pulled Ollama model tags (cached for 15s)."""
    global _MODEL_LIST_CACHE
    now = time.monotonic()
    if not force_refresh and (now - _MODEL_LIST_CACHE[0]) < 15.0:
        return list(_MODEL_LIST_CACHE[1])
    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3.0)
        resp.raise_for_status()
        models = [str(m.get("name") or "") for m in resp.json().get("models", []) if m.get("name")]
        _MODEL_LIST_CACHE = (now, models)
        return list(models)
    except Exception:
        _MODEL_LIST_CACHE = (now, [])
        return []


def select_local_ollama_model(*, return_reason: bool = False) -> Any:
    """Pick a local Apache 2.0 Qwen3 model respecting BOTH available RAM and swap pressure.

    On constrained hosts (e.g. 7 GiB RAM + 4 GiB swap):
    - Prefer `qwen3:0.6b` whenever available RAM < `max(low_memory_mb_threshold, 2800)` MB
      OR swap utilization >= 80% (swap pressure risks severe thrashing / OOM).
    - Permit `qwen3:1.7b` only when both RAM and swap headroom are comfortably safe.
    """
    available = list_local_ollama_models()
    if not available:
        return (None, "no_ollama_models") if return_reason else None

    mem = get_memory_snapshot()
    avail_mb = float(mem.get("available_mb") or 0.0)
    swap_total_mb = float(mem.get("swap_total_mb") or 0.0)
    swap_used_mb = float(mem.get("swap_used_mb") or 0.0)
    swap_pct = (swap_used_mb / swap_total_mb * 100.0) if swap_total_mb > 0 else 0.0

    min_mb_for_large = max(settings.low_memory_mb_threshold, 2800)
    low_ram = avail_mb > 0 and avail_mb < min_mb_for_large
    high_swap = swap_total_mb > 0 and swap_pct >= 80.0

    if (low_ram or high_swap) and settings.ollama_fallback_model:
        ordered = [settings.ollama_fallback_model, settings.ollama_model]
        causes: list[str] = []
        if low_ram:
            causes.append(f"avail={avail_mb:.0f}MB<{min_mb_for_large}MB")
        if high_swap:
            causes.append(f"swap={swap_pct:.0f}%({swap_used_mb:.0f}/{swap_total_mb:.0f}MB)")
        reason = f"low_memory_or_swap_prefer_small ({', '.join(causes)})"
    else:
        ordered = [settings.ollama_model, settings.ollama_fallback_model]
        reason = f"sufficient_headroom (avail={avail_mb:.0f}MB, swap={swap_pct:.0f}%)"

    for candidate in ordered:
        if not candidate:
            continue
        if candidate in available:
            return (candidate, reason) if return_reason else candidate
        if ":" not in candidate:
            matches = [m for m in available if m.startswith(f"{candidate}:")]
            if matches:
                return (matches[0], reason) if return_reason else matches[0]

    # Fallback strictly to any pulled Qwen3 (Apache 2.0) model; never silently pick non-OSI
    qwen_models = [m for m in available if m.lower().startswith("qwen3")]
    if qwen_models:
        chosen = sorted(qwen_models)[0]
        return (chosen, "qwen3_fallback") if return_reason else chosen
    return (None, "no_approved_qwen3_model") if return_reason else None


def get_ollama_status() -> dict[str, Any]:
    available = list_local_ollama_models()
    selected, reason = select_local_ollama_model(return_reason=True)
    return {
        "reachable": bool(available) or _ping_ollama(),
        "base_url": settings.ollama_base_url,
        "selected_model": selected,
        "selection_reason": reason,
        "configured_model": settings.ollama_model,
        "fallback_model": settings.ollama_fallback_model,
        "installed_models": available,
        "think_mode": settings.ollama_think,
    }


def _ping_ollama() -> bool:
    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/version", timeout=2.0)
        return resp.status_code == 200
    except Exception:
        return False


def unload_ollama_model(model_name: str | None = None) -> None:
    target = model_name or select_local_ollama_model()
    if not target:
        return
    try:
        httpx.post(
            f"{settings.ollama_base_url}/api/generate",
            json={"model": target, "keep_alive": 0},
            timeout=5.0,
        )
    except Exception:
        pass


def call_local_ollama_chat(
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.12,
    max_tokens: int | None = None,
    timeout_s: float | None = None,
) -> tuple[str, str]:
    """Generate a response from local Ollama Qwen3. Returns (text, provider_name)."""
    if settings.llm_provider in ("local_extractive", "extractive", "none", "disabled"):
        raise RuntimeError("Ollama LLM disabled by LLM_PROVIDER setting.")

    model = select_local_ollama_model()
    if not model:
        raise RuntimeError(
            f"No local Qwen3 model available in Ollama at {settings.ollama_base_url}. "
            f"Run: ollama pull {settings.ollama_model}"
        )

    # Free competing heavy models (e.g. faster-whisper) on constrained RAM hosts
    model_manager.prepare_for_heavy_model("ollama", exclude={"embedder"})

    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "think": settings.ollama_think,
        "keep_alive": settings.ollama_keep_alive,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": temperature,
            "num_ctx": settings.ollama_num_ctx,
            "num_predict": max_tokens or settings.ollama_num_predict,
        },
    }

    with model_manager.inference_slot("ollama", required_mb=400.0, timeout_s=60.0):
        resp = httpx.post(
            f"{settings.ollama_base_url}/api/chat",
            json=payload,
            timeout=timeout_s or settings.ollama_timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
    content = str((data.get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError(f"Ollama model '{model}' returned empty response.")
    return content, f"ollama:{model}"


def stream_local_ollama_chat(
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.12,
    max_tokens: int | None = None,
    timeout_s: float | None = None,
) -> Iterator[tuple[str, str]]:
    """Stream tokens from local Ollama Qwen3. Yields (token_chunk, provider_name)."""
    if settings.llm_provider in ("local_extractive", "extractive", "none", "disabled"):
        raise RuntimeError("Ollama LLM disabled by LLM_PROVIDER setting.")

    model = select_local_ollama_model()
    if not model:
        raise RuntimeError(
            f"No local Qwen3 model available in Ollama at {settings.ollama_base_url}."
        )

    model_manager.prepare_for_heavy_model("ollama", exclude={"embedder"})
    payload: dict[str, Any] = {
        "model": model,
        "stream": True,
        "think": settings.ollama_think,
        "keep_alive": settings.ollama_keep_alive,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": temperature,
            "num_ctx": settings.ollama_num_ctx,
            "num_predict": max_tokens or settings.ollama_num_predict,
        },
    }
    provider = f"ollama:{model}"
    with model_manager.inference_slot("ollama", required_mb=400.0, timeout_s=60.0):
        with httpx.stream(
            "POST",
            f"{settings.ollama_base_url}/api/chat",
            json=payload,
            timeout=timeout_s or settings.ollama_timeout_s,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    continue
                chunk = str((evt.get("message") or {}).get("content") or "")
                if chunk:
                    yield chunk, provider
                if evt.get("done"):
                    break
