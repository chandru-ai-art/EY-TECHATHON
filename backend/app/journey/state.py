"""Additive SQLite persistence for Citizen Journey state (preserves all existing tables)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from ..config import settings
from .schema import EvaluatedRequirement, ExtractedFact, JourneyState


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JourneyStateStore:
    """Stores per-session journey states in the existing SQLite database (additive schema)."""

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
                CREATE TABLE IF NOT EXISTS journey_states (
                    session_id TEXT PRIMARY KEY,
                    owner_id TEXT,
                    journey_id TEXT,
                    journey_version TEXT,
                    current_stage TEXT NOT NULL DEFAULT 'INITIAL',
                    collected_facts_json TEXT NOT NULL DEFAULT '{}',
                    missing_facts_json TEXT NOT NULL DEFAULT '[]',
                    confirmed_facts_json TEXT NOT NULL DEFAULT '[]',
                    unresolved_facts_json TEXT NOT NULL DEFAULT '[]',
                    evaluated_requirements_json TEXT NOT NULL DEFAULT '[]',
                    current_question TEXT,
                    previous_questions_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def get(
        self, session_id: str, owner_id: str | None = None
    ) -> JourneyState | None:
        with self._connect() as conn:
            if owner_id is not None:
                row = conn.execute(
                    "SELECT * FROM journey_states WHERE session_id = ? AND (owner_id = ? OR owner_id IS NULL)",
                    (session_id, owner_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM journey_states WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
        if not row:
            return None
        return self._row_to_state(dict(row))

    def get_or_create(
        self,
        session_id: str,
        owner_id: str | None = None,
        journey_id: str | None = None,
        journey_version: str | None = None,
    ) -> JourneyState:
        existing = self.get(session_id, owner_id=owner_id)
        if existing is not None:
            return existing
        now = _now_iso()
        state = JourneyState(
            session_id=session_id,
            journey_id=journey_id,
            journey_version=journey_version,
            current_stage="INITIAL",
            created_at=now,
            updated_at=now,
        )
        self.save(state, owner_id=owner_id)
        return state

    def save(self, state: JourneyState, owner_id: str | None = None) -> None:
        now = _now_iso()
        state.updated_at = now
        facts_json = json.dumps(
            {k: v.model_dump() for k, v in state.collected_facts.items()},
            ensure_ascii=False,
        )
        evals_json = json.dumps(
            [e.model_dump() for e in state.evaluated_requirements],
            ensure_ascii=False,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO journey_states (
                    session_id, owner_id, journey_id, journey_version, current_stage,
                    collected_facts_json, missing_facts_json, confirmed_facts_json,
                    unresolved_facts_json, evaluated_requirements_json,
                    current_question, previous_questions_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    owner_id = COALESCE(excluded.owner_id, journey_states.owner_id),
                    journey_id = excluded.journey_id,
                    journey_version = excluded.journey_version,
                    current_stage = excluded.current_stage,
                    collected_facts_json = excluded.collected_facts_json,
                    missing_facts_json = excluded.missing_facts_json,
                    confirmed_facts_json = excluded.confirmed_facts_json,
                    unresolved_facts_json = excluded.unresolved_facts_json,
                    evaluated_requirements_json = excluded.evaluated_requirements_json,
                    current_question = excluded.current_question,
                    previous_questions_json = excluded.previous_questions_json,
                    updated_at = excluded.updated_at
                """,
                (
                    state.session_id,
                    owner_id,
                    state.journey_id,
                    state.journey_version,
                    state.current_stage,
                    facts_json,
                    json.dumps(state.missing_facts, ensure_ascii=False),
                    json.dumps(state.confirmed_facts, ensure_ascii=False),
                    json.dumps(state.unresolved_facts, ensure_ascii=False),
                    evals_json,
                    state.current_question,
                    json.dumps(state.previous_questions, ensure_ascii=False),
                    state.created_at,
                    now,
                ),
            )

    def delete(self, session_id: str, owner_id: str | None = None) -> bool:
        with self._connect() as conn:
            if owner_id is not None:
                cur = conn.execute(
                    "DELETE FROM journey_states WHERE session_id = ? AND owner_id = ?",
                    (session_id, owner_id),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM journey_states WHERE session_id = ?",
                    (session_id,),
                )
            return cur.rowcount > 0

    @staticmethod
    def _row_to_state(row: dict[str, Any]) -> JourneyState:
        raw_facts = json.loads(row["collected_facts_json"] or "{}")
        facts = {k: ExtractedFact.model_validate(v) for k, v in raw_facts.items()}
        raw_evals = json.loads(row["evaluated_requirements_json"] or "[]")
        evals = [EvaluatedRequirement.model_validate(e) for e in raw_evals]
        return JourneyState(
            session_id=row["session_id"],
            journey_id=row["journey_id"],
            journey_version=row["journey_version"],
            current_stage=row["current_stage"],
            collected_facts=facts,
            missing_facts=json.loads(row["missing_facts_json"] or "[]"),
            confirmed_facts=json.loads(row["confirmed_facts_json"] or "[]"),
            unresolved_facts=json.loads(row["unresolved_facts_json"] or "[]"),
            evaluated_requirements=evals,
            current_question=row["current_question"],
            previous_questions=json.loads(row["previous_questions_json"] or "[]"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
