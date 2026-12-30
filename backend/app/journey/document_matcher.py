"""Phase D: Document evidence matcher (Layer 2 evidence vs Layer 1 requirements)."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from .schema import ExtractedFact, JourneyDefinition

EvidenceStatus = Literal[
    "NOT_PROVIDED",
    "UPLOADED",
    "OCR_EXTRACTED",
    "USER_CONFIRMED",
    "NEEDS_VERIFICATION",
    "MISMATCH",
    "UNREADABLE",
]

OcrStatus = Literal["COMPLETED", "NOT_APPLICABLE", "UNREADABLE"]

_DOC_TYPE_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("aadhaar", ("aadhaar", "uidai", "ஆதார்", "आधार")),
    ("income_certificate", ("income", "வருமான", "आय प्रमाण")),
    ("birth_certificate", ("birth", "பிறப்பு", "जन्म")),
    ("address_proof", ("address", "electricity", "voter", "ration", "முகவரி", "पता")),
    ("bank_passbook", ("bank", "passbook", "ifsc", "வங்கி", "बैंक")),
]


class DocumentEvidenceMatch(BaseModel):
    doc_id: int
    filename: str
    file_type: str
    matched_requirement_id: str | None = None
    extracted_doc_type: str | None = None
    ocr_status: OcrStatus = "COMPLETED"
    evidence_status: EvidenceStatus = "UPLOADED"
    user_confirmed: bool = False
    mismatch_reason: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    provenance_note: str = ""


def _infer_doc_type(filename: str, text_excerpt: str) -> tuple[str | None, float]:
    combined = f"{filename} {text_excerpt}".lower()
    for doc_type, cues in _DOC_TYPE_PATTERNS:
        if any(c in combined for c in cues):
            return doc_type, 0.78
    return None, 0.35


def _detect_fact_mismatch(
    text_excerpt: str,
    collected_facts: dict[str, ExtractedFact],
) -> str | None:
    """Conservative check: flag if confirmed numeric/ID fact contradicts document snippet."""
    if not text_excerpt.strip():
        return None
    for fid, fact in collected_facts.items():
        if not fact.user_confirmed or fact.value is None:
            continue
        if fact.data_type == "integer" and fid == "applicant_age":
            m = re.search(r"(?i)\bage\s*[:=\-]?\s*(\d{1,3})\b", text_excerpt)
            if m and int(m.group(1)) != int(fact.value):
                return f"Document age ({m.group(1)}) differs from confirmed age ({fact.value})."
    return None


def match_session_documents(
    journey: JourneyDefinition | None,
    session_docs: list[dict[str, Any]],
    collected_facts: dict[str, ExtractedFact],
    doc_excerpts: dict[int, str] | None = None,
) -> list[DocumentEvidenceMatch]:
    """Match citizen-uploaded session documents conservatively against approved requirements.

    Rules:
    - Uploaded files are NEVER automatically verified.
    - OCR text NEVER automatically becomes USER_CONFIRMED.
    - Insufficient confidence -> NEEDS_VERIFICATION.
    - Citizen evidence NEVER establishes official service requirements.
    """
    doc_excerpts = doc_excerpts or {}
    reqs = journey.document_requirements if journey else []
    matches: list[DocumentEvidenceMatch] = []

    for doc in session_docs:
        doc_id = int(doc["id"])
        filename = str(doc.get("filename") or "")
        file_type = str(doc.get("file_type") or "")
        chunks_count = int(doc.get("chunks_count") or 0)
        excerpt = doc_excerpts.get(doc_id, "")
        user_confirmed = bool(doc.get("user_confirmed"))
        stored_ver_status = str(doc.get("verification_status") or "")

        is_image = file_type.lower() in ("png", "jpg", "jpeg", "webp")
        ocr_status: OcrStatus = (
            "UNREADABLE"
            if chunks_count <= 0
            else ("COMPLETED" if is_image else "NOT_APPLICABLE")
        )

        extracted_type, conf = _infer_doc_type(filename, excerpt)
        mismatch = _detect_fact_mismatch(excerpt, collected_facts)

        # Conservative match against approved DocumentRequirement list
        best_req_id: str | None = None
        if reqs:
            combined = f"{filename} {excerpt} {extracted_type or ''}".lower()
            for r in reqs:
                req_tokens = [
                    t for t in re.split(r"[^a-z0-9]+", f"{r.doc_req_id} {r.name_en}".lower())
                    if len(t) >= 3
                ]
                if any(tok in combined for tok in req_tokens):
                    best_req_id = r.doc_req_id
                    conf = max(conf, 0.72)
                    break

        if ocr_status == "UNREADABLE":
            ev_status: EvidenceStatus = "UNREADABLE"
        elif mismatch:
            ev_status = "MISMATCH"
        elif stored_ver_status == "MISMATCH":
            ev_status = "MISMATCH"
        elif user_confirmed:
            ev_status = "USER_CONFIRMED"
        elif best_req_id is None or conf < 0.65:
            ev_status = "NEEDS_VERIFICATION"
        elif is_image:
            ev_status = "OCR_EXTRACTED"
        else:
            ev_status = "NEEDS_VERIFICATION" if not user_confirmed else "USER_CONFIRMED"

        matches.append(
            DocumentEvidenceMatch(
                doc_id=doc_id,
                filename=filename,
                file_type=file_type,
                matched_requirement_id=best_req_id,
                extracted_doc_type=extracted_type,
                ocr_status=ocr_status,
                evidence_status=ev_status,
                user_confirmed=user_confirmed,
                mismatch_reason=mismatch,
                confidence=round(conf, 2),
                provenance_note="Citizen-uploaded evidence only; requires official verification.",
            )
        )

    return matches
