"""SQLite persistence for session history, messages, and citizen feedback."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import settings

SCHEMA_VERSION = 2


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    """Thread-safe SQLite store (WAL mode) for conversational memory and history."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.sessions_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with atomic commit/rollback and guaranteed close."""
        conn = self._connect()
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
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'hi',
                    owner_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'hi',
                    grounded INTEGER NOT NULL DEFAULT 1,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    provider TEXT NOT NULL DEFAULT '',
                    feedback TEXT,
                    feedback_comment TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS session_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    chunks_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                -- Phase B additive table: metadata & approval lifecycle for Layer 1 documents
                CREATE TABLE IF NOT EXISTS knowledge_documents (
                    document_id TEXT PRIMARY KEY,
                    document_name TEXT NOT NULL,
                    source_folder TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    approval_status TEXT NOT NULL DEFAULT 'PENDING',
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    approval_authority TEXT,
                    version TEXT NOT NULL DEFAULT '1.0',
                    effective_date TEXT,
                    expiry_date TEXT,
                    upload_timestamp TEXT NOT NULL,
                    document_hash TEXT NOT NULL,
                    page_count INTEGER,
                    indexing_status TEXT NOT NULL DEFAULT 'PENDING',
                    chunks_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS user_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'preference',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (owner_id, key)
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
                CREATE INDEX IF NOT EXISTS idx_session_docs ON session_documents(session_id);
                CREATE INDEX IF NOT EXISTS idx_kb_status ON knowledge_documents(approval_status, is_demo);
                CREATE INDEX IF NOT EXISTS idx_user_memories_owner ON user_memories(owner_id);
                """
            )
            # Phase D additive columns on session_documents
            existing_doc_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(session_documents)").fetchall()
            }
            if "user_confirmed" not in existing_doc_cols:
                conn.execute(
                    "ALTER TABLE session_documents ADD COLUMN user_confirmed INTEGER NOT NULL DEFAULT 0"
                )
            if "verification_status" not in existing_doc_cols:
                conn.execute(
                    "ALTER TABLE session_documents ADD COLUMN verification_status TEXT NOT NULL DEFAULT 'UPLOADED'"
                )
            if "extracted_doc_type" not in existing_doc_cols:
                conn.execute(
                    "ALTER TABLE session_documents ADD COLUMN extracted_doc_type TEXT"
                )

            # Additive migration for existing databases (never drop/recreate tables)
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "owner_id" not in cols:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN owner_id TEXT NOT NULL DEFAULT ''"
                )

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_owner_updated ON sessions(owner_id, updated_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_feedback ON messages(feedback)"
            )

            current_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if current_ver < SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def get_session_owner(self, session_id: str) -> str | None:
        """Return owner_id for session_id, or None if the session does not exist."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT owner_id FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            return str(row["owner_id"]) if row else None

    def ensure_session(
        self,
        session_id: str | None,
        language: str,
        title_hint: str,
        owner_id: str = "",
    ) -> str:
        sid = session_id or uuid.uuid4().hex[:12]
        now = _now_iso()
        clean_title = (title_hint or "New conversation").strip()[:70]
        with self._tx() as conn:
            row = conn.execute(
                "SELECT id, owner_id FROM sessions WHERE id = ?", (sid,)
            ).fetchone()
            if not row:
                conn.execute(
                    "INSERT INTO sessions (id, title, language, owner_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (sid, clean_title, language, owner_id, now, now),
                )
            else:
                if owner_id and row["owner_id"] != owner_id:
                    raise PermissionError("Session belongs to another browser session.")
                conn.execute(
                    "UPDATE sessions SET language = ?, updated_at = ? WHERE id = ?",
                    (language, now, sid),
                )
        return sid

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        language: str,
        grounded: bool = True,
        sources: list[dict[str, Any]] | None = None,
        provider: str = "",
    ) -> int:
        now = _now_iso()
        with self._tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages
                (session_id, role, content, language, grounded, sources_json, provider, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    language,
                    1 if grounded else 0,
                    json.dumps(sources or [], ensure_ascii=False),
                    provider,
                    now,
                ),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
            return int(cur.lastrowid)

    def get_history(self, session_id: str, limit: int = 8) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, language, grounded, sources_json, provider, feedback, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        result = []
        for r in reversed(rows):
            result.append(
                {
                    "id": r["id"],
                    "role": r["role"],
                    "content": r["content"],
                    "language": r["language"],
                    "grounded": bool(r["grounded"]),
                    "sources": json.loads(r["sources_json"] or "[]"),
                    "provider": r["provider"],
                    "feedback": r["feedback"],
                    "created_at": r["created_at"],
                }
            )
        return result

    def list_sessions(
        self, limit: int = 40, owner_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._tx() as conn:
            if owner_id is not None:
                rows = conn.execute(
                    """
                    SELECT s.id, s.title, s.language, s.created_at, s.updated_at,
                           COUNT(m.id) AS message_count
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.id
                    WHERE s.owner_id = ?
                    GROUP BY s.id
                    ORDER BY s.updated_at DESC
                    LIMIT ?
                    """,
                    (owner_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.id, s.title, s.language, s.created_at, s.updated_at,
                           COUNT(m.id) AS message_count
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.id
                    GROUP BY s.id
                    ORDER BY s.updated_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_session(
        self, session_id: str, owner_id: str | None = None
    ) -> dict[str, Any] | None:
        with self._tx() as conn:
            if owner_id is not None:
                row = conn.execute(
                    "SELECT id, title, language, created_at, updated_at FROM sessions WHERE id = ? AND owner_id = ?",
                    (session_id, owner_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT id, title, language, created_at, updated_at FROM sessions WHERE id = ?",
                    (session_id,),
                ).fetchone()
        if not row:
            return None
        session = dict(row)
        session["messages"] = self.get_history(session_id, limit=200)
        return session

    def delete_session(self, session_id: str, owner_id: str | None = None) -> bool:
        with self._tx() as conn:
            if owner_id is not None:
                cur = conn.execute(
                    "DELETE FROM sessions WHERE id = ? AND owner_id = ?",
                    (session_id, owner_id),
                )
            else:
                cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    def set_feedback(
        self,
        message_id: int,
        rating: str,
        comment: str | None = None,
        owner_id: str | None = None,
    ) -> bool:
        with self._tx() as conn:
            if owner_id is not None:
                cur = conn.execute(
                    """
                    UPDATE messages
                    SET feedback = ?, feedback_comment = ?
                    WHERE id = ?
                      AND session_id IN (SELECT id FROM sessions WHERE owner_id = ?)
                    """,
                    (rating, comment, message_id, owner_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE messages SET feedback = ?, feedback_comment = ? WHERE id = ?",
                    (rating, comment, message_id),
                )
            return cur.rowcount > 0

    def get_feedback_stats(self) -> dict[str, int]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT feedback, COUNT(*) AS cnt FROM messages WHERE feedback IS NOT NULL GROUP BY feedback"
            ).fetchall()
        stats = {"up": 0, "down": 0}
        for r in rows:
            if r["feedback"] in stats:
                stats[r["feedback"]] = int(r["cnt"])
        return stats

    def add_session_document(
        self,
        session_id: str,
        filename: str,
        stored_path: str,
        file_type: str,
        size_bytes: int,
        chunks_count: int,
    ) -> dict[str, Any]:
        now = _now_iso()
        with self._tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO session_documents
                (session_id, filename, stored_path, file_type, size_bytes, chunks_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, filename, stored_path, file_type, size_bytes, chunks_count, now),
            )
            doc_id = int(cur.lastrowid)
        return {
            "id": doc_id,
            "session_id": session_id,
            "filename": filename,
            "stored_path": stored_path,
            "file_type": file_type,
            "size_bytes": size_bytes,
            "chunks_count": chunks_count,
            "created_at": now,
        }

    def list_session_documents(self, session_id: str) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, filename, stored_path, file_type, size_bytes,
                       chunks_count, created_at, user_confirmed, verification_status, extracted_doc_type
                FROM session_documents
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session_document(self, session_id: str, doc_id: int) -> dict[str, Any] | None:
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT id, session_id, filename, stored_path, file_type, size_bytes,
                       chunks_count, created_at, user_confirmed, verification_status, extracted_doc_type
                FROM session_documents
                WHERE session_id = ? AND id = ?
                """,
                (session_id, doc_id),
            ).fetchone()
        return dict(row) if row else None

    def confirm_session_document(
        self,
        session_id: str,
        doc_id: int,
        confirmed: bool = True,
        verification_status: str | None = None,
    ) -> dict[str, Any] | None:
        status = verification_status or ("USER_CONFIRMED" if confirmed else "NEEDS_VERIFICATION")
        with self._tx() as conn:
            cur = conn.execute(
                """
                UPDATE session_documents
                SET user_confirmed = ?, verification_status = ?
                WHERE session_id = ? AND id = ?
                """,
                (1 if confirmed else 0, status, session_id, doc_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT id, session_id, filename, stored_path, file_type, size_bytes,
                       chunks_count, created_at, user_confirmed, verification_status, extracted_doc_type
                FROM session_documents
                WHERE session_id = ? AND id = ?
                """,
                (session_id, doc_id),
            ).fetchone()
        return dict(row) if row else None

    def delete_session_document(self, session_id: str, doc_id: int) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM session_documents WHERE session_id = ? AND id = ?",
                (session_id, doc_id),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Phase B: Organizer-Approved Knowledge Document Metadata & Lifecycle
    # ------------------------------------------------------------------

    @staticmethod
    def is_document_currently_approved(doc: dict[str, Any]) -> bool:
        """Return True ONLY for genuinely approved, non-demo, currently valid documents."""
        if not doc:
            return False
        if bool(doc.get("is_demo")):
            return False
        if (doc.get("approval_status") or "").upper() != "APPROVED":
            return False
        today = datetime.now(timezone.utc).date().isoformat()
        eff = (doc.get("effective_date") or "").strip()[:10]
        exp = (doc.get("expiry_date") or "").strip()[:10]
        if eff and today < eff:
            return False
        if exp and today > exp:
            return False
        return True

    def upsert_knowledge_document(
        self,
        document_id: str,
        document_name: str,
        source_folder: str,
        stored_path: str,
        file_type: str,
        size_bytes: int,
        document_hash: str,
        page_count: int | None = None,
        is_demo: bool = False,
        approval_status: str = "PENDING",
        approval_authority: str | None = None,
        version: str = "1.0",
        effective_date: str | None = None,
        expiry_date: str | None = None,
        indexing_status: str = "PENDING",
        chunks_count: int = 0,
    ) -> dict[str, Any]:
        """Insert a document or update file metadata WITHOUT ever auto-approving."""
        now = _now_iso()
        with self._tx() as conn:
            existing = conn.execute(
                "SELECT * FROM knowledge_documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO knowledge_documents (
                        document_id, document_name, source_folder, stored_path, file_type,
                        size_bytes, approval_status, is_demo, approval_authority, version,
                        effective_date, expiry_date, upload_timestamp, document_hash,
                        page_count, indexing_status, chunks_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id, document_name, source_folder, stored_path, file_type,
                        size_bytes, approval_status, 1 if is_demo else 0, approval_authority,
                        version, effective_date, expiry_date, now, document_hash,
                        page_count, indexing_status, chunks_count,
                    ),
                )
            else:
                new_status = existing["approval_status"]
                if existing["document_hash"] != document_hash and not is_demo:
                    new_status = "PENDING"
                conn.execute(
                    """
                    UPDATE knowledge_documents
                    SET document_name = ?, source_folder = ?, stored_path = ?, file_type = ?,
                        size_bytes = ?, document_hash = ?, page_count = ?, approval_status = ?
                    WHERE document_id = ?
                    """,
                    (
                        document_name, source_folder, stored_path, file_type,
                        size_bytes, document_hash, page_count, new_status, document_id,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM knowledge_documents WHERE document_id = ?", (document_id,)
            ).fetchone()
        return dict(row)

    def list_knowledge_documents(self) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_documents ORDER BY is_demo ASC, upload_timestamp DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_knowledge_document(self, document_id: str) -> dict[str, Any] | None:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM knowledge_documents WHERE document_id = ?", (document_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_knowledge_document_by_name(
        self, source_folder: str, document_name: str
    ) -> dict[str, Any] | None:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM knowledge_documents WHERE source_folder = ? AND document_name = ?",
                (source_folder, document_name),
            ).fetchone()
        return dict(row) if row else None

    def update_document_approval(
        self,
        document_id: str,
        approval_status: str,
        approval_authority: str | None = None,
        version: str | None = None,
        effective_date: str | None = None,
        expiry_date: str | None = None,
    ) -> dict[str, Any] | None:
        with self._tx() as conn:
            existing = conn.execute(
                "SELECT * FROM knowledge_documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            if not existing:
                return None
            conn.execute(
                """
                UPDATE knowledge_documents
                SET approval_status = ?,
                    approval_authority = COALESCE(?, approval_authority),
                    version = COALESCE(?, version),
                    effective_date = COALESCE(?, effective_date),
                    expiry_date = COALESCE(?, expiry_date)
                WHERE document_id = ?
                """,
                (
                    approval_status,
                    approval_authority,
                    version,
                    effective_date,
                    expiry_date,
                    document_id,
                ),
            )
            row = conn.execute(
                "SELECT * FROM knowledge_documents WHERE document_id = ?", (document_id,)
            ).fetchone()
        return dict(row)

    def update_document_indexing_status(
        self, document_id: str, indexing_status: str, chunks_count: int
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                "UPDATE knowledge_documents SET indexing_status = ?, chunks_count = ? WHERE document_id = ?",
                (indexing_status, chunks_count, document_id),
            )

    def delete_knowledge_document(self, document_id: str) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM knowledge_documents WHERE document_id = ?", (document_id,)
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Controlled User Memory (strictly owner-scoped, explicit consent)
    # ------------------------------------------------------------------

    def list_memories(self, owner_id: str) -> list[dict[str, Any]]:
        if not owner_id:
            return []
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT id, key, value, category, created_at, updated_at
                FROM user_memories
                WHERE owner_id = ?
                ORDER BY updated_at DESC, id DESC
                """,
                (owner_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_memory(
        self, owner_id: str, key: str, value: str, category: str = "preference"
    ) -> dict[str, Any]:
        if not owner_id:
            raise PermissionError("Owner session required.")
        now = _now_iso()
        clean_key = key.strip()[:80]
        clean_val = value.strip()[:500]
        clean_cat = category.strip()[:40] or "preference"
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO user_memories (owner_id, key, value, category, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(owner_id, key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    updated_at = excluded.updated_at
                """,
                (owner_id, clean_key, clean_val, clean_cat, now, now),
            )
            row = conn.execute(
                """
                SELECT id, key, value, category, created_at, updated_at
                FROM user_memories WHERE owner_id = ? AND key = ?
                """,
                (owner_id, clean_key),
            ).fetchone()
        return dict(row)

    def update_memory(
        self, owner_id: str, memory_id: int, value: str, category: str | None = None
    ) -> dict[str, Any] | None:
        if not owner_id:
            return None
        now = _now_iso()
        clean_val = value.strip()[:500]
        with self._tx() as conn:
            if category is not None:
                cur = conn.execute(
                    """
                    UPDATE user_memories
                    SET value = ?, category = ?, updated_at = ?
                    WHERE id = ? AND owner_id = ?
                    """,
                    (clean_val, category.strip()[:40] or "preference", now, memory_id, owner_id),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE user_memories
                    SET value = ?, updated_at = ?
                    WHERE id = ? AND owner_id = ?
                    """,
                    (clean_val, now, memory_id, owner_id),
                )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT id, key, value, category, created_at, updated_at
                FROM user_memories WHERE id = ? AND owner_id = ?
                """,
                (memory_id, owner_id),
            ).fetchone()
        return dict(row)

    def delete_memory(self, owner_id: str, memory_id: int) -> bool:
        if not owner_id:
            return False
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM user_memories WHERE id = ? AND owner_id = ?",
                (memory_id, owner_id),
            )
            return cur.rowcount > 0

    def clear_all_owner_data(self, owner_id: str) -> dict[str, Any]:
        """Securely delete all sessions (cascading messages/docs) and memories for an owner."""
        if not owner_id:
            return {"session_ids": [], "memories_deleted": 0, "sessions_deleted": 0}
        with self._tx() as conn:
            srows = conn.execute(
                "SELECT id FROM sessions WHERE owner_id = ?", (owner_id,)
            ).fetchall()
            sids = [str(r["id"]) for r in srows]
            scur = conn.execute("DELETE FROM sessions WHERE owner_id = ?", (owner_id,))
            mcur = conn.execute("DELETE FROM user_memories WHERE owner_id = ?", (owner_id,))
        return {
            "session_ids": sids,
            "sessions_deleted": scur.rowcount,
            "memories_deleted": mcur.rowcount,
        }
