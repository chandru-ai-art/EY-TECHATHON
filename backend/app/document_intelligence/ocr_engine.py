"""Unified OCR and visual diagram/math/table extractor."""

from __future__ import annotations

import base64
import logging
import mimetypes
from pathlib import Path

import httpx

from ..config import settings

logger = logging.getLogger(__name__)


def ocr_image_file(
    image_path: Path,
    prompt_hint: str = "",
    allow_external_vision: bool = True,
) -> tuple[str, str, float, list[str]]:
    """Extract text, tables, equations, and diagram labels from an image file.

    Returns (text, extraction_method, confidence, warnings).
    """
    warnings: list[str] = []

    # 1. Local pytesseract if installed (zero external transmission)
    try:
        from PIL import Image
        import pytesseract  # type: ignore

        text = pytesseract.image_to_string(Image.open(image_path)).strip()
        if text:
            return text, "pytesseract-ocr", 0.78, warnings
        warnings.append("Local pytesseract returned empty text.")
    except ImportError:
        pass
    except Exception as exc:
        warnings.append(f"Local pytesseract failed: {exc}")

    # 2. Gemini Vision OCR when configured and permitted
    if allow_external_vision and settings.gemini_api_key:
        mime_type, _ = mimetypes.guess_type(str(image_path))
        if not mime_type or not mime_type.startswith("image/"):
            mime_type = "image/png"
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        instruction = (
            "Extract ALL visible text, headings, tables (formatted with | pipes), "
            "mathematical formulas/Big-O notation, pseudocode, and diagram labels accurately. "
            "Preserve original languages (English, Tamil, Hindi, etc.). "
            "Do NOT invent unreadable words; mark unclear parts as [unclear]."
        )
        if prompt_hint:
            instruction = f"{instruction}\nContext: {prompt_hint}"

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": instruction},
                        {"inline_data": {"mime_type": mime_type, "data": b64}},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 4096},
        }
        candidates = [settings.gemini_model]
        for alt in ("gemini-3-flash-preview", "gemini-3.1-flash-lite"):
            if alt not in candidates:
                candidates.append(alt)

        for model_name in candidates:
            endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            )
            try:
                resp = httpx.post(
                    endpoint,
                    headers={"x-goog-api-key": settings.gemini_api_key},
                    json=payload,
                    timeout=45.0,
                )
                resp.raise_for_status()
                parts = resp.json()["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    conf = 0.72 if "[unclear]" in text.lower() else 0.88
                    if "[unclear]" in text.lower():
                        warnings.append("Some regions in the image were marked unclear during OCR.")
                    return text, f"gemini-vision:{model_name}", conf, warnings
            except httpx.HTTPError as exc:
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else "network"
                logger.warning("Gemini Vision OCR error (%s) on model %s", status, model_name)
                continue

        warnings.append("External Vision OCR failed or returned empty text.")
    elif not allow_external_vision:
        warnings.append("External Vision OCR disabled by privacy policy; local OCR unavailable.")
    else:
        warnings.append("OCR unavailable: install pytesseract or configure GEMINI_API_KEY.")

    return "", "ocr-unavailable", 0.0, warnings
