"""Isolated per-workspace Document Indexer & Multi-Document Retriever (Mode A)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ..config import settings
from ..rag.document_loader import DocumentChunk, _chunk_segment
from ..rag.vector_store import create_vector_store
from .workspace_manager import resolve_workspace_dir, validate_workspace_id


class WorkspaceIndexer:
    """Maintains an isolated vector store per document workspace.

    Strictly separate from Citizen Service Navigator's `approved_pack` and `session_<id>` stores.
    """

    def __init__(self) -> None:
        self._stores: dict[str, Any] = {}
        self._lock = threading.RLock()

    def _get_store(self, workspace_id: str) -> Any:
        wid = validate_workspace_id(workspace_id)
        with self._lock:
            if wid not in self._stores:
                ws_dir = resolve_workspace_dir(settings.vector_store_dir, wid)
                self._stores[wid] = create_vector_store(
                    store_dir=ws_dir, namespace=f"workspace:{wid}"
                )
            return self._stores[wid]

    def rebuild_workspace_index(
        self, workspace_id: str, elements: list[dict[str, Any]]
    ) -> int:
        wid = validate_workspace_id(workspace_id)
        chunks: list[DocumentChunk] = []

        for el in elements:
            content = str(el.get("content") or "").strip()
            if not content:
                continue
            doc_id = str(el["document_id"])
            fname = str(el.get("filename") or doc_id)
            page = el.get("page_number")
            slide = el.get("slide_number")
            sheet = el.get("sheet_name")
            cell_range = el.get("cell_range")
            el_type = str(el.get("element_type") or "TEXT")
            method = str(el.get("extraction_method") or "native")

            if slide:
                loc = f"Slide {slide}"
            elif sheet:
                loc = f"Sheet {sheet}" + (f" ({cell_range})" if cell_range else "")
            elif page:
                loc = f"Page {page}"
            else:
                loc = el_type

            # Encode provenance cleanly in section so BM25/citations keep full context
            section = f"{loc} | {method}"
            for seq, piece in enumerate(
                _chunk_segment(content, chunk_size=settings.rag_chunk_size, overlap=settings.rag_chunk_overlap),
                start=1,
            ):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{el['element_id']}#{seq}",
                        document_name=fname,
                        source_folder=f"workspace:{wid}",
                        page=page or slide,
                        section=section,
                        text=piece,
                        document_id=doc_id,
                        version=el_type,
                        source_layer="citizen_upload",
                    )
                )

        store = self._get_store(wid)
        store.build_index(chunks)
        return len(chunks)

    def search_workspace(
        self,
        workspace_id: str,
        query: str,
        top_k: int = 8,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        store = self._get_store(workspace_id)
        if not store.chunks:
            return []
        raw_hits = store.search(query, top_k=max(top_k * 3, 20))
        if document_ids:
            allowed = set(document_ids)
            raw_hits = [h for h in raw_hits if h.get("document_id") in allowed]
        return raw_hits[:top_k]

    def drop_workspace(self, workspace_id: str) -> None:
        wid = validate_workspace_id(workspace_id)
        with self._lock:
            self._stores.pop(wid, None)
