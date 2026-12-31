"""Phase D: Append-only Journey Audit Trail (owner-scoped, privacy-safe)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, Field

from ..config import settings


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AuditEvent(BaseModel):
    event_id: str
    session_id: str
    journey_id: str | None = None
    event_type: str
    event_timestamp: str
    source_layer: str = "none"
    source_ids: list[str] = Field(default_factory=list)
    requirement_id: str | None = None
    previous_status: str | None = None
    new_status: str | None = None
    next_action: str | None = None
    refusal_reason: str | None = None
    processing_latency_ms: int | None = None


class JourneyAuditStore:
    """Append-only SQLite audit log.

    Privacy & immutability guarantees:
    - Never stores raw audio, API secrets, or full citizen document contents.
    - No citizen update/delete methods are exposed.
    """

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
                CREATE TABLE IF NOT EXISTS journey_audit_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    owner_id TEXT,
                    journey_id TEXT,
                    event_type TEXT NOT NULL,
                    event_timestamp TEXT NOT NULL,
                    source_layer TEXT NOT NULL DEFAULT 'none',
                    source_ids_json TEXT NOT NULL DEFAULT '[]',
                    requirement_id TEXT,
                    previous_status TEXT,
                    new_status TEXT,
                    next_action TEXT,
                    refusal_reason TEXT,
                    processing_latency_ms INTEGER
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_session ON journey_audit_events(session_id, event_timestamp ASC);"
            )

    def record_event(
        self,
        session_id: str,
        event_type: str,
        owner_id: str | None = None,
        journey_id: str | None = None,
        source_layer: str = "none",
        source_ids: list[str] | None = None,
        requirement_id: str | None = None,
        previous_status: str | None = None,
        new_status: str | None = None,
        next_action: str | None = None,
        refusal_reason: str | None = None,
        processing_latency_ms: int | None = None,
    ) -> AuditEvent:
        event = AuditEvent(
            event_id=f"evt_{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            journey_id=journey_id,
            event_type=event_type,
            event_timestamp=_now_iso(),
            source_layer=source_layer,
            source_ids=list(source_ids or [])[:12],
            requirement_id=requirement_id,
            previous_status=previous_status,
            new_status=new_status,
            next_action=next_action[:180] if next_action else None,
            refusal_reason=refusal_reason[:180] if refusal_reason else None,
            processing_latency_ms=processing_latency_ms,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO journey_audit_events (
                    event_id, session_id, owner_id, journey_id, event_type,
                    event_timestamp, source_layer, source_ids_json, requirement_id,
                    previous_status, new_status, next_action, refusal_reason, processing_latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.session_id,
                    owner_id,
                    event.journey_id,
                    event.event_type,
                    event.event_timestamp,
                    event.source_layer,
                    json.dumps(event.source_ids, ensure_ascii=False),
                    event.requirement_id,
                    event.previous_status,
                    event.new_status,
                    event.next_action,
                    event.refusal_reason,
                    event.processing_latency_ms,
                ),
            )
        return event

    def list_events(
        self, session_id: str, owner_id: str | None = None, limit: int = 200
    ) -> list[AuditEvent]:
        with self._connect() as conn:
            if owner_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM journey_audit_events
                    WHERE session_id = ? AND (owner_id = ? OR owner_id IS NULL)
                    ORDER BY event_timestamp ASC LIMIT ?
                    """,
                    (session_id, owner_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM journey_audit_events
                    WHERE session_id = ?
                    ORDER BY event_timestamp ASC LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
        return [
            AuditEvent(
                event_id=r["event_id"],
                session_id=r["session_id"],
                journey_id=r["journey_id"],
                event_type=r["event_type"],
                event_timestamp=r["event_timestamp"],
                source_layer=r["source_layer"],
                source_ids=json.loads(r["source_ids_json"] or "[]"),
                requirement_id=r["requirement_id"],
                previous_status=r["previous_status"],
                new_status=r["new_status"],
                next_action=r["next_action"],
                refusal_reason=r["refusal_reason"],
                processing_latency_ms=r["processing_latency_ms"],
            )
            for r in rows
        ]
