"""Structured fact extraction for NAMI Citizen Journey Engine.

Rules:
- Never invent missing facts.
- Never auto-confirm OCR-extracted facts (`user_confirmed=False`, `collection_status='UNCONFIRMED'`).
- Flag sensitive or uncertain values for explicit user confirmation.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from .schema import EvidenceSource, ExtractedFact, FactDefinition

_INT_RE = re.compile(r"\b(\d{1,9})\b")
_YES_RE = re.compile(r"(?i)\b(yes|yeah|yep|true|correct|haan|han)\b")
_NO_RE = re.compile(r"(?i)\b(no|nope|false|incorrect|nahi|nahin)\b")
_YES_INDIC = ("ஆம்", "சரி", "हाँ", "हां", "सही")
_NO_INDIC = ("இல்லை", "தவறு", "नहीं", "गलत")
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{2}[/-]\d{2}[/-]\d{4})\b")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coerce_value(text: str, fdef: FactDefinition) -> tuple[Any, float] | None:
    """Conservatively extract a typed value matching the fact definition."""
    raw = text.strip()
    if not raw:
        return None

    if fdef.data_type == "integer":
        m = _INT_RE.search(raw.replace(",", ""))
        if not m:
            return None
        return int(m.group(1)), 0.92

    if fdef.data_type == "float":
        m = re.search(r"\b(\d+(?:\.\d+)?)\b", raw.replace(",", ""))
        if not m:
            return None
        return float(m.group(1)), 0.9

    if fdef.data_type == "boolean":
        if _YES_RE.search(raw) or any(w in raw for w in _YES_INDIC):
            return True, 0.95
        if _NO_RE.search(raw) or any(w in raw for w in _NO_INDIC):
            return False, 0.95
        return None

    if fdef.data_type == "date":
        m = _DATE_RE.search(raw)
        if not m:
            return None
        return m.group(1), 0.9

    if fdef.data_type == "enum" and fdef.allowed_values:
        lowered = raw.lower()
        for val in fdef.allowed_values:
            if val.lower() in lowered:
                return val, 0.95
        return None

    # Default string: require a short non-empty direct value
    if len(raw) <= 120:
        return raw, 0.85
    return None


def extract_facts_from_text(
    text: str,
    fact_defs: dict[str, FactDefinition],
    target_fact_id: str | None = None,
    evidence_source: EvidenceSource = "USER_EXPLICIT",
    default_confidence: float = 0.95,
) -> list[ExtractedFact]:
    """Extract facts safely from a citizen utterance or OCR text.

    - If `target_fact_id` is provided, extract that specific fact directly.
    - Otherwise, conservatively extract only facts explicitly matching `enum`/`boolean`
      or labeled `<fact_id>: <value>` patterns. Never hallucinate missing facts.
    """
    extracted: list[ExtractedFact] = []
    now = _now_iso()

    def build_fact(fdef: FactDefinition, val: Any, conf: float) -> ExtractedFact:
        eff_conf = min(conf, default_confidence)
        # OCR facts are NEVER auto-confirmed!
        is_ocr = evidence_source == "DOCUMENT_OCR"
        needs_confirm = is_ocr or fdef.sensitive or eff_conf < 0.85
        status = (
            "UNCONFIRMED"
            if needs_confirm
            else ("CONFIRMED" if evidence_source == "USER_CORRECTED" else "COLLECTED")
        )
        return ExtractedFact(
            fact_id=fdef.fact_id,
            value=val,
            data_type=fdef.data_type,
            collection_status=status,
            evidence_source=evidence_source,
            confidence=round(eff_conf, 3),
            user_confirmed=(not needs_confirm) and evidence_source in ("USER_EXPLICIT", "USER_CORRECTED"),
            last_updated=now,
        )

    if target_fact_id and target_fact_id in fact_defs:
        fdef = fact_defs[target_fact_id]
        parsed = _coerce_value(text, fdef)
        if parsed is not None:
            val, conf = parsed
            extracted.append(build_fact(fdef, val, conf))
        return extracted

    # Labeled key-value extraction (works cleanly for OCR text & structured replies)
    for fdef in fact_defs.values():
        key_pat = re.escape(fdef.fact_id.replace("_", " ")) + "|" + re.escape(fdef.fact_id)
        if fdef.label_en:
            key_pat += "|" + re.escape(fdef.label_en)
        m = re.search(rf"(?i)(?:{key_pat})\s*[:=\-]\s*([^\n,;]+)", text)
        if m:
            parsed = _coerce_value(m.group(1), fdef)
            if parsed is not None:
                val, conf = parsed
                extracted.append(build_fact(fdef, val, conf))

    return extracted


def mark_ocr_facts_unconfirmed(facts: list[ExtractedFact]) -> list[ExtractedFact]:
    """Defense-in-depth helper guaranteeing OCR-sourced facts remain unconfirmed."""
    out: list[ExtractedFact] = []
    for f in facts:
        if f.evidence_source == "DOCUMENT_OCR":
            out.append(
                f.model_copy(
                    update={"user_confirmed": False, "collection_status": "UNCONFIRMED"}
                )
            )
        else:
            out.append(f)
    return out
