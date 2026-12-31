"""Owner-scoped Document Workspace persistence (additive SQLite schema, safe file cleanup)."""

from __future__ import annotations

import json
import re
import secrets
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from ..config import settings
from .document_models import DocumentElement, UnifiedDocument

_WS_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_workspace_id(workspace_id: str) -> str:
    if not workspace_id or not _WS_ID_RE.fullmatch(workspace_id):
        raise ValueError("Invalid workspace_id.")
    return workspace_id


def resolve_workspace_dir(base_dir: Path, workspace_id: str) -> Path:
    wid = validate_workspace_id(workspace_id)
    base_resolved = base_dir.resolve()
    target = (base_resolved / f"workspace_{wid}").resolve()
    if base_resolved not in target.parents:
        raise ValueError("Unsafe workspace path.")
    return target


class WorkspaceManager:
    """Additive SQLite store & file lifecycle manager for Universal Document Workspaces."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.sessions_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA foreign_keys=ON")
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
                CREATE TABLE IF NOT EXISTS document_workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workspace_documents (
                    document_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    detected_format TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    document_hash TEXT NOT NULL,
                    parser_name TEXT NOT NULL,
                    extraction_method TEXT NOT NULL,
                    processing_status TEXT NOT NULL,
                    page_count INTEGER,
                    slide_count INTEGER,
                    sheet_names_json TEXT NOT NULL DEFAULT '[]',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    upload_timestamp TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES document_workspaces(workspace_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS document_elements (
                    element_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    element_index INTEGER NOT NULL,
                    element_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    page_number INTEGER,
                    slide_number INTEGER,
                    sheet_name TEXT,
                    cell_range TEXT,
                    extraction_method TEXT NOT NULL,
                    extraction_confidence REAL NOT NULL DEFAULT 1.0,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    FOREIGN KEY (document_id) REFERENCES workspace_documents(document_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS document_chat_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'ask',
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES document_workspaces(workspace_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS document_processing_errors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL,
                    document_id TEXT,
                    filename TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    error_message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_ws_owner ON document_workspaces(owner_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_ws_docs ON workspace_documents(workspace_id, upload_timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_ws_elems ON document_elements(workspace_id, document_id, element_index);
                CREATE INDEX IF NOT EXISTS idx_ws_chat ON document_chat_sessions(workspace_id, id);
                """
            )

    def create_workspace(self, owner_id: str, name: str = "My Document Workspace") -> dict[str, Any]:
        wid = f"ws_{uuid.uuid4().hex[:10]}"
        now = _now_iso()
        clean_name = (name or "My Document Workspace").strip()[:100]
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO document_workspaces (workspace_id, owner_id, name, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (wid, owner_id, clean_name, now, now),
            )
        return {"workspace_id": wid, "name": clean_name, "created_at": now, "updated_at": now, "document_count": 0}

    def list_workspaces(self, owner_id: str) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT w.workspace_id, w.name, w.created_at, w.updated_at,
                       COUNT(d.document_id) AS document_count
                FROM document_workspaces w
                LEFT JOIN workspace_documents d ON d.workspace_id = w.workspace_id
                WHERE w.owner_id = ?
                GROUP BY w.workspace_id
                ORDER BY w.updated_at DESC
                """,
                (owner_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_workspace_owner(self, workspace_id: str) -> str | None:
        wid = validate_workspace_id(workspace_id)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT owner_id FROM document_workspaces WHERE workspace_id = ?", (wid,)
            ).fetchone()
        return str(row["owner_id"]) if row else None

    def get_workspace(self, workspace_id: str, owner_id: str) -> dict[str, Any] | None:
        wid = validate_workspace_id(workspace_id)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT workspace_id, owner_id, name, created_at, updated_at FROM document_workspaces WHERE workspace_id = ?",
                (wid,),
            ).fetchone()
        if not row:
            return None
        if not secrets.compare_digest(str(row["owner_id"]), owner_id):
            raise PermissionError("Access denied for this workspace.")
        ws = dict(row)
        ws.pop("owner_id", None)
        ws["documents"] = self.list_documents(wid, owner_id)
        ws["history"] = self.get_chat_history(wid, owner_id)
        return ws

    def delete_workspace(self, workspace_id: str, owner_id: str) -> bool:
        wid = validate_workspace_id(workspace_id)
        existing_owner = self.get_workspace_owner(wid)
        if existing_owner is None:
            return False
        if not secrets.compare_digest(existing_owner, owner_id):
            raise PermissionError("Access denied for this workspace.")
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM document_workspaces WHERE workspace_id = ?", (wid,))
        for base in (settings.uploads_dir / "workspaces", settings.vector_store_dir):
            target = resolve_workspace_dir(base, wid)
            if target.exists() and not target.is_symlink():
                shutil.rmtree(target, ignore_errors=True)
        return cur.rowcount > 0

    def save_document(self, doc: UnifiedDocument, stored_path: str) -> None:
        now = _now_iso()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO workspace_documents (
                    document_id, workspace_id, owner_id, filename, stored_path,
                    detected_format, mime_type, file_size, document_hash,
                    parser_name, extraction_method, processing_status,
                    page_count, slide_count, sheet_names_json, warnings_json, upload_timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    parser_name = excluded.parser_name,
                    extraction_method = excluded.extraction_method,
                    processing_status = excluded.processing_status,
                    page_count = excluded.page_count,
                    slide_count = excluded.slide_count,
                    sheet_names_json = excluded.sheet_names_json,
                    warnings_json = excluded.warnings_json
                """,
                (
                    doc.document_id, doc.workspace_id, doc.owner_id, doc.filename, stored_path,
                    doc.detected_format, doc.mime_type, doc.file_size, doc.document_hash,
                    doc.parser_name, doc.extraction_method, doc.processing_status,
                    doc.page_count, doc.slide_count,
                    json.dumps(doc.sheet_names, ensure_ascii=False),
                    json.dumps(doc.warnings, ensure_ascii=False),
                    doc.upload_timestamp,
                ),
            )
            conn.execute("DELETE FROM document_elements WHERE document_id = ?", (doc.document_id,))
            for idx, el in enumerate(doc.elements, start=1):
                conn.execute(
                    """
                    INSERT INTO document_elements (
                        element_id, document_id, workspace_id, element_index, element_type,
                        content, page_number, slide_number, sheet_name, cell_range,
                        extraction_method, extraction_confidence, warnings_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        el.element_id, doc.document_id, doc.workspace_id, idx, el.element_type,
                        el.content, el.page_number, el.slide_number, el.sheet_name, el.cell_range,
                        el.extraction_method, el.extraction_confidence,
                        json.dumps(el.warnings, ensure_ascii=False),
                    ),
                )
            conn.execute(
                "UPDATE document_workspaces SET updated_at = ? WHERE workspace_id = ?",
                (now, doc.workspace_id),
            )

    def list_documents(self, workspace_id: str, owner_id: str) -> list[dict[str, Any]]:
        wid = validate_workspace_id(workspace_id)
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT d.*, (SELECT COUNT(*) FROM document_elements e WHERE e.document_id = d.document_id) AS element_count
                FROM workspace_documents d
                WHERE d.workspace_id = ? AND d.owner_id = ?
                ORDER BY d.upload_timestamp DESC
                """,
                (wid, owner_id),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["sheet_names"] = json.loads(item.pop("sheet_names_json", "[]") or "[]")
            item["warnings"] = json.loads(item.pop("warnings_json", "[]") or "[]")
            item.pop("stored_path", None)
            item.pop("owner_id", None)
            out.append(item)
        return out

    def get_document(
        self, workspace_id: str, document_id: str, owner_id: str, include_elements: bool = True
    ) -> dict[str, Any] | None:
        wid = validate_workspace_id(workspace_id)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM workspace_documents WHERE workspace_id = ? AND document_id = ?",
                (wid, document_id),
            ).fetchone()
            if not row:
                return None
            if not secrets.compare_digest(str(row["owner_id"]), owner_id):
                raise PermissionError("Access denied for this document.")
            doc = dict(row)
            doc["sheet_names"] = json.loads(doc.pop("sheet_names_json", "[]") or "[]")
            doc["warnings"] = json.loads(doc.pop("warnings_json", "[]") or "[]")
            if include_elements:
                erows = conn.execute(
                    "SELECT * FROM document_elements WHERE document_id = ? ORDER BY element_index ASC",
                    (document_id,),
                ).fetchall()
                doc["elements"] = [
                    DocumentElement(
                        element_id=er["element_id"],
                        element_type=er["element_type"],
                        content=er["content"],
                        page_number=er["page_number"],
                        slide_number=er["slide_number"],
                        sheet_name=er["sheet_name"],
                        cell_range=er["cell_range"],
                        source_document_id=er["document_id"],
                        extraction_method=er["extraction_method"],
                        extraction_confidence=er["extraction_confidence"],
                        warnings=json.loads(er["warnings_json"] or "[]"),
                    ).model_dump()
                    for er in erows
                ]
        return doc

    def get_workspace_elements(
        self, workspace_id: str, owner_id: str, document_ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        wid = validate_workspace_id(workspace_id)
        owner = self.get_workspace_owner(wid)
        if owner is None:
            raise KeyError("Workspace not found.")
        if not secrets.compare_digest(owner, owner_id):
            raise PermissionError("Access denied for this workspace.")

        with self._tx() as conn:
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                rows = conn.execute(
                    f"""
                    SELECT e.*, d.filename, d.detected_format
                    FROM document_elements e
                    JOIN workspace_documents d ON d.document_id = e.document_id
                    WHERE e.workspace_id = ? AND d.owner_id = ? AND e.document_id IN ({placeholders})
                    ORDER BY d.upload_timestamp ASC, e.element_index ASC
                    """,
                    (wid, owner_id, *document_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT e.*, d.filename, d.detected_format
                    FROM document_elements e
                    JOIN workspace_documents d ON d.document_id = e.document_id
                    WHERE e.workspace_id = ? AND d.owner_id = ?
                    ORDER BY d.upload_timestamp ASC, e.element_index ASC
                    """,
                    (wid, owner_id),
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, workspace_id: str, document_id: str, owner_id: str) -> bool:
        doc = self.get_document(workspace_id, document_id, owner_id, include_elements=False)
        if not doc:
            return False
        stored_path = doc.get("stored_path")
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM workspace_documents WHERE workspace_id = ? AND document_id = ? AND owner_id = ?",
                (workspace_id, document_id, owner_id),
            )
        if stored_path:
            ws_dir = resolve_workspace_dir(settings.uploads_dir / "workspaces", workspace_id)
            target = Path(stored_path).resolve()
            if ws_dir in target.parents:
                target.unlink(missing_ok=True)
        return cur.rowcount > 0

    def record_error(
        self, workspace_id: str, filename: str, stage: str, error_message: str, document_id: str | None = None
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO document_processing_errors (workspace_id, document_id, filename, stage, error_message, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (workspace_id, document_id, filename, stage, error_message[:500], _now_iso()),
            )

    def add_chat_message(
        self,
        workspace_id: str,
        owner_id: str,
        role: str,
        content: str,
        mode: str = "ask",
        citations: list[dict[str, Any]] | None = None,
    ) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO document_chat_sessions (workspace_id, owner_id, role, mode, content, citations_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workspace_id,
                    owner_id,
                    role,
                    mode,
                    content,
                    json.dumps(citations or [], ensure_ascii=False),
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_chat_history(self, workspace_id: str, owner_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT id, role, mode, content, citations_json, created_at
                FROM document_chat_sessions
                WHERE workspace_id = ? AND owner_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (workspace_id, owner_id, limit),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "role": r["role"],
                "mode": r["mode"],
                "content": r["content"],
                "citations": json.loads(r["citations_json"] or "[]"),
                "created_at": r["created_at"],
            }
            for r in reversed(rows)
        ]
