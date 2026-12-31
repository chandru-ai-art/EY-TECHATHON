"""Unified conversation context & additive session<->workspace linkage."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from ..config import settings
from ..db import SessionStore
from ..document_intelligence.workspace_manager import WorkspaceManager
from ..journey.state import JourneyStateStore
from .models import UnifiedContext


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class UnifiedContextManager:
    """Maintains unified conversation metadata across RAG, uploads, and journeys.

    Uses additive SQLite tables only — never resets or alters existing tables.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.sessions_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._tx() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS session_workspace_links (
                    session_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS assistant_turn_meta (
                    session_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    last_request_category TEXT,
                    last_doc_names_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );
                """
            )

    def get_linked_workspace_id(self, session_id: str, owner_id: str | None) -> str | None:
        if not owner_id:
            return None
        with self._tx() as conn:
            row = conn.execute(
                "SELECT workspace_id, owner_id FROM session_workspace_links WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if not row or str(row["owner_id"]) != owner_id:
            return None
        return str(row["workspace_id"])

    def link_workspace(self, session_id: str, workspace_id: str, owner_id: str) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO session_workspace_links (session_id, workspace_id, owner_id, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    workspace_id = excluded.workspace_id,
                    owner_id = excluded.owner_id,
                    updated_at = excluded.updated_at
                """,
                (session_id, workspace_id, owner_id, _now_iso()),
            )

    def ensure_session_workspace(
        self,
        session_id: str,
        owner_id: str,
        workspace_manager: WorkspaceManager,
    ) -> str:
        existing_wid = self.get_linked_workspace_id(session_id, owner_id)
        if existing_wid:
            try:
                ws = workspace_manager.get_workspace(existing_wid, owner_id)
                if ws is not None:
                    return existing_wid
            except PermissionError:
                pass
        created = workspace_manager.create_workspace(
            owner_id=owner_id,
            name=f"Session {session_id[:12]}",
        )
        wid = created["workspace_id"]
        self.link_workspace(session_id, wid, owner_id)
        return wid

    def get_turn_meta(self, session_id: str, owner_id: str | None) -> tuple[str | None, list[str]]:
        if not owner_id:
            return None, []
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT owner_id, last_request_category, last_doc_names_json
                FROM assistant_turn_meta WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        if not row or str(row["owner_id"]) != owner_id:
            return None, []
        try:
            doc_names = json.loads(row["last_doc_names_json"] or "[]")
            if not isinstance(doc_names, list):
                doc_names = []
        except Exception:
            doc_names = []
        return row["last_request_category"], [str(x) for x in doc_names]

    def save_turn_meta(
        self,
        session_id: str,
        owner_id: str,
        request_category: str,
        doc_names: list[str] | None = None,
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO assistant_turn_meta (
                    session_id, owner_id, last_request_category, last_doc_names_json, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    last_request_category = excluded.last_request_category,
                    last_doc_names_json = excluded.last_doc_names_json,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    owner_id,
                    request_category,
                    json.dumps(doc_names or [], ensure_ascii=False),
                    _now_iso(),
                ),
            )

    def build_context(
        self,
        *,
        session_id: str,
        owner_id: str | None,
        language: str,
        db: SessionStore,
        journey_store: JourneyStateStore,
        workspace_manager: WorkspaceManager | None = None,
        explicit_workspace_id: str | None = None,
    ) -> UnifiedContext:
        history = db.get_history(session_id, limit=12)
        session_docs = db.list_session_documents(session_id)

        workspace_id: str | None = None
        workspace_docs: list[dict] = []
        if workspace_manager and owner_id:
            candidate_wid = explicit_workspace_id or self.get_linked_workspace_id(session_id, owner_id)
            if candidate_wid:
                try:
                    ws_owner = workspace_manager.get_workspace_owner(candidate_wid)
                    if ws_owner and ws_owner == owner_id:
                        workspace_id = candidate_wid
                        workspace_docs = workspace_manager.list_documents(candidate_wid, owner_id)
                except ValueError:
                    workspace_id = None

        last_cat, last_doc_names = self.get_turn_meta(session_id, owner_id)

        jstate = journey_store.get(session_id, owner_id=owner_id)
        return UnifiedContext(
            session_id=session_id,
            owner_id=owner_id,
            workspace_id=workspace_id,
            language=language,
            history=history,
            session_docs=session_docs,
            workspace_docs=workspace_docs,
            last_request_category=last_cat,
            last_doc_names=last_doc_names,
            active_journey_id=jstate.journey_id if jstate else None,
            journey_stage=jstate.current_stage if jstate else None,
            pending_question=jstate.current_question if jstate else None,
            pending_missing_facts=list(jstate.missing_facts) if jstate else [],
            pending_unresolved_facts=list(jstate.unresolved_facts) if jstate else [],
        )
