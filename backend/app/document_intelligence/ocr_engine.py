"""100% local multilingual OCR engine using Tesseract (Apache 2.0).

Supports all 9 NAMI languages (eng, hin, tam, tel, kan, ben, mar, guj, pan),
applies lightweight Pillow preprocessing for noisy scans, and reports mean word
confidence. Zero external Vision API calls.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import unicodedata
from pathlib import Path

from ..config import settings

logger = logging.getLogger(__name__)

# Canonical Unicode atomic chillu mapping for legacy Malayalam ZWJ sequences emitted by Tesseract.
_MALAYALAM_CHILLU_MAP: tuple[tuple[str, str], ...] = (
    ("\u0d23\u0d4d\u200d", "\u0d7a"),  # ണ്‍ -> ൺ
    ("\u0d28\u0d4d\u200d", "\u0d7b"),  # ന്‍ -> ൻ
    ("\u0d30\u0d4d\u200d", "\u0d7c"),  # ര്‍ -> ർ
    ("\u0d32\u0d4d\u200d", "\u0d7d"),  # ല്‍ -> ൽ
    ("\u0d33\u0d4d\u200d", "\u0d7e"),  # ള്‍ -> ൾ
    ("\u0d15\u0d4d\u200d", "\u0d7f"),  # ക്‍ -> ൿ
)


def _normalize_ocr_text(text: str) -> str:
    """Normalize NFC, collapse Malayalam legacy ZWJ chillu forms, and strip stray ZWNJ/ZWJ."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    for legacy, atomic in _MALAYALAM_CHILLU_MAP:
        out = out.replace(legacy, atomic)
    # Tesseract 5.5 emits stray ZWNJ (\u200c) after Tamil/Malayalam pulli/virama, breaking BM25/search.
    out = out.replace("\u200c", "").replace("\u200d", "")
    return out.strip()


def get_ocr_status() -> dict[str, object]:
    """Return local Tesseract binary and installed Indic language packs."""
    exe = shutil.which("tesseract")
    langs: list[str] = []
    if exe:
        try:
            proc = subprocess.run(
                [exe, "--list-langs"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=5,
                check=False,
            )
            for line in proc.stdout.splitlines():
                val = line.strip()
                if val and not val.lower().startswith("list of available"):
                    langs.append(val)
        except Exception:
            pass
    pytess = False
    try:
        import pytesseract  # noqa: F401

        pytess = True
    except Exception:
        pass
    return {
        "available": bool(exe and pytess),
        "tesseract_binary": exe,
        "pytesseract_installed": pytess,
        "installed_langs": langs,
        "configured_langs": settings.ocr_langs,
    }


def _select_available_langs(requested: str | None = None) -> str:
    status = get_ocr_status()
    installed = set(status["installed_langs"])  # type: ignore[arg-type]
    raw = (requested or settings.ocr_langs).split("+")
    wanted = [x.strip() for x in raw if x.strip()]
    if installed:
        matched = [x for x in wanted if x in installed]
        if matched:
            return "+".join(matched)
        if "eng" in installed:
            return "eng"
        return sorted(installed)[0]
    return "eng"


def _preprocess_for_ocr(image_path: Path):
    """Lightweight grayscale + autocontrast preprocessing for scanned civic documents."""
    from PIL import Image, ImageOps

    img = Image.open(image_path)
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    gray = ImageOps.grayscale(img)
    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    # Upscale small scans slightly to improve Indic matra recognition
    w, h = enhanced.size
    if max(w, h) < 1200 and w > 0 and h > 0:
        scale = min(2.0, 1400.0 / max(w, h))
        enhanced = enhanced.resize((int(w * scale), int(h * scale)))
    return enhanced


def ocr_image_file(
    image_path: Path,
    prompt_hint: str = "",
    allow_external_vision: bool = False,
    ocr_lang: str | None = None,
) -> tuple[str, str, float, list[str]]:
    """Extract text locally from an image file using Tesseract OCR.

    `allow_external_vision` is retained only for signature compatibility and is ignored;
    all OCR runs strictly locally.
    Returns (text, extraction_method, confidence, warnings).
    """
    del prompt_hint, allow_external_vision
    warnings: list[str] = []

    if not shutil.which("tesseract"):
        warnings.append(
            "Local OCR unavailable: install tesseract-ocr and Indic packs "
            "(e.g. sudo apt install tesseract-ocr poppler-utils tesseract-ocr-hin tesseract-ocr-tam)."
        )
        return "", "ocr-unavailable", 0.0, warnings

    try:
        import pytesseract  # type: ignore

        lang_str = _select_available_langs(ocr_lang)
        img = _preprocess_for_ocr(image_path)

        data = pytesseract.image_to_data(
            img, lang=lang_str, output_type=pytesseract.Output.DICT
        )
        confs = [
            float(c)
            for c, txt in zip(data.get("conf", []), data.get("text", []))
            if str(txt).strip() and str(c) not in ("-1", "") and float(c) >= 0
        ]
        mean_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.72

        text = _normalize_ocr_text(pytesseract.image_to_string(img, lang=lang_str))
        if text:
            if mean_conf < settings.ocr_min_confidence:
                warnings.append(
                    f"Low OCR confidence ({mean_conf:.0%}); please verify extracted text visually."
                )
            return text, f"tesseract-ocr:{lang_str}", round(mean_conf, 3), warnings

        warnings.append(f"Local Tesseract ({lang_str}) returned empty text.")
        return "", "ocr-empty", 0.0, warnings
    except ImportError:
        warnings.append("Python package 'pytesseract' is not installed.")
        return "", "ocr-unavailable", 0.0, warnings
    except Exception as exc:
        logger.warning("Local Tesseract OCR failed on %s: %s", image_path.name, exc)
        warnings.append(f"Local Tesseract OCR failed: {exc}")
        return "", "ocr-failed", 0.0, warnings
