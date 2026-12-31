"""Phase D: Structured Case File Builder & Additive SQLite Persistence."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from pydantic import BaseModel, Field

from ..config import settings
from .checklist import ChecklistItem, ReadinessProgress, build_personalized_checklist
from .document_matcher import DocumentEvidenceMatch
from .referral import (
    AUTHORITY_DISCLAIMER,
    ApprovedReferralInfo,
    MockApplicationSummary,
    build_mock_referral,
)
from .schema import JourneyDefinition, JourneyState


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CaseRequirementEntry(BaseModel):
    requirement_id: str
    requirement_status: str
    supporting_fact_ids: list[str] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)
    explanation: str


class CaseFile(BaseModel):
    case_file_id: str
    session_id: str
    journey_id: str | None = None
    journey_version: str | None = None
    generated_at: str
    report_language: str = "en"
    case_status: Literal["UNAVAILABLE", "IN_PROGRESS", "NEEDS_CONFIRMATION", "READY_FOR_REVIEW"]
    citizen_request: dict[str, Any] = Field(default_factory=dict)
    collected_information: dict[str, Any] = Field(default_factory=dict)
    requirements: list[CaseRequirementEntry] = Field(default_factory=list)
    document_checklist: dict[str, Any] = Field(default_factory=dict)
    document_evidence: list[DocumentEvidenceMatch] = Field(default_factory=list)
    readiness: ReadinessProgress = Field(default_factory=ReadinessProgress)
    recommendations: dict[str, Any] = Field(default_factory=dict)
    mock_application: MockApplicationSummary
    authority_disclaimer: str = AUTHORITY_DISCLAIMER


def build_case_file(
    session_id: str,
    journey: JourneyDefinition | None,
    state: JourneyState | None,
    session_docs: list[dict[str, Any]],
    evidence_matches: list[DocumentEvidenceMatch],
    original_request: str = "",
    language: str = "en",
    allow_synthetic_for_testing: bool = False,
) -> CaseFile:
    """Construct a validated structured CaseFile JSON object from Phase C + D state."""
    is_valid_journey = journey is not None and (
        journey.is_approved_for_production()
        or (allow_synthetic_for_testing and journey.is_synthetic_fixture)
    )

    checklist, readiness = build_personalized_checklist(
        journey=journey,
        state=state,
        evidence_matches=evidence_matches,
        allow_synthetic_for_testing=allow_synthetic_for_testing,
    )

    confirmed_facts: dict[str, Any] = {}
    unconfirmed_facts: dict[str, Any] = {}
    if state:
        for fid, fact in state.collected_facts.items():
            if fact.user_confirmed or fact.collection_status == "CONFIRMED":
                confirmed_facts[fid] = fact.value
            else:
                unconfirmed_facts[fid] = fact.value

    missing_facts = list(state.missing_facts) if state else []
    unresolved_facts = list(state.unresolved_facts) if state else []

    req_entries: list[CaseRequirementEntry] = []
    escalation_required = False
    if state:
        for ev in state.evaluated_requirements:
            if ev.evaluated_status == "AMBIGUOUS":
                escalation_required = True
            page_part = f" p.{ev.source_page}" if ev.source_page else ""
            req_entries.append(
                CaseRequirementEntry(
                    requirement_id=ev.requirement_id,
                    requirement_status=ev.evaluated_status,
                    supporting_fact_ids=list(ev.relevant_fact_ids),
                    source_references=[f"{ev.source_document_id} (v{ev.source_version}{page_part})"],
                    explanation=ev.explanation,
                )
            )

    if not is_valid_journey:
        case_status: Literal["UNAVAILABLE", "IN_PROGRESS", "NEEDS_CONFIRMATION", "READY_FOR_REVIEW"] = "UNAVAILABLE"
        next_action = (
            "Organizer-approved service rules are not yet loaded. "
            "Your uploaded documents remain saved for your session."
        )
    elif unconfirmed_facts or unresolved_facts or readiness.documents_needing_verification > 0:
        case_status = "NEEDS_CONFIRMATION"
        next_action = (
            state.current_question
            if state and state.current_question
            else "Please confirm unverified details and uploaded documents."
        )
    elif missing_facts or readiness.documents_missing > 0:
        case_status = "IN_PROGRESS"
        next_action = (
            state.current_question
            if state and state.current_question
            else "Please provide the remaining required details or documents."
        )
    else:
        case_status = "READY_FOR_REVIEW"
        next_action = (
            "All required preparation details are collected for review. "
            "Submit through an authorized government channel."
        )

    mock_app = build_mock_referral(
        journey=journey,
        state=state,
        checklist=checklist,
        readiness=readiness,
        evidence=evidence_matches,
        stated_need=original_request or (journey.journey_name if journey else "Citizen service inquiry"),
        recommended_next_action=next_action,
        allow_synthetic_for_testing=allow_synthetic_for_testing,
    )

    return CaseFile(
        case_file_id=f"cf_{uuid.uuid4().hex[:12]}",
        session_id=session_id,
        journey_id=journey.journey_id if is_valid_journey and journey else None,
        journey_version=journey.version if is_valid_journey and journey else None,
        generated_at=_now_iso(),
        report_language=language,
        case_status=case_status,
        citizen_request={
            "original_request": original_request,
            "summarized_request": (original_request or "Citizen service preparation")[:220],
            "selected_service_pathway": mock_app.identified_service_pathway,
        },
        collected_information={
            "confirmed_facts": confirmed_facts,
            "unconfirmed_facts": unconfirmed_facts,
            "missing_facts": missing_facts,
            "unresolved_facts": unresolved_facts,
        },
        requirements=req_entries,
        document_checklist={
            "required_documents": [i.model_dump() for i in checklist if i.requirement_status in ("REQUIRED", "CONDITIONAL")],
            "provided_documents": [i.model_dump() for i in checklist if i.evidence_status != "NOT_PROVIDED"],
            "missing_documents": [i.model_dump() for i in checklist if i.requirement_status in ("REQUIRED", "CONDITIONAL") and i.evidence_status == "NOT_PROVIDED"],
            "documents_needing_verification": [i.model_dump() for i in checklist if i.evidence_status in ("NEEDS_VERIFICATION", "OCR_EXTRACTED", "MISMATCH", "UNREADABLE")],
            "optional_documents": [i.model_dump() for i in checklist if i.requirement_status == "OPTIONAL"],
            "all_items": [i.model_dump() for i in checklist],
        },
        document_evidence=evidence_matches,
        readiness=readiness,
        recommendations={
            "recommended_next_action": next_action,
            "escalation_required": escalation_required,
            "approved_referral_information": [r.model_dump() for r in mock_app.approved_referral_details],
        },
        mock_application=mock_app,
    )


class CaseFileStore:
    """Owner-scoped additive SQLite persistence for generated case files."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.sessions_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS case_files (
                    case_file_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    owner_id TEXT,
                    case_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    generated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_case_files_session ON case_files(session_id, generated_at DESC);"
            )

    def save(self, case_file: CaseFile, owner_id: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO case_files (case_file_id, session_id, owner_id, case_status, payload_json, generated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    case_file.case_file_id,
                    case_file.session_id,
                    owner_id,
                    case_file.case_status,
                    case_file.model_dump_json(),
                    case_file.generated_at,
                ),
            )

    def get_latest(self, session_id: str, owner_id: str | None = None) -> CaseFile | None:
        with self._connect() as conn:
            if owner_id is not None:
                row = conn.execute(
                    """
                    SELECT payload_json FROM case_files
                    WHERE session_id = ? AND (owner_id = ? OR owner_id IS NULL)
                    ORDER BY generated_at DESC LIMIT 1
                    """,
                    (session_id, owner_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT payload_json FROM case_files WHERE session_id = ? ORDER BY generated_at DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
        if not row:
            return None
        return CaseFile.model_validate_json(row["payload_json"])
