"""Safe, versioned migration script re-indexing stale vector stores to E5 ONNX.

Preserves every existing index via `.backups/<timestamp>/` before writing,
re-embeds directly from persisted `chunks.json` metadata/text (zero user data loss),
and verifies `embedder`, `dimension == 384`, `chunk_count == vector_count`, and
FAISS + BM25 consistency before completing.

Usage:
    HF_HUB_OFFLINE=1 backend/.venv/bin/python scripts/migrate_vector_stores.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings
from app.rag.document_loader import DocumentChunk
from app.rag.embeddings import OnnxMultilingualE5Backend
from app.rag.vector_store import HybridVectorStore


def _chunks_from_persisted_json(chunks_path: Path) -> list[DocumentChunk]:
    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    out: list[DocumentChunk] = []
    for item in raw:
        out.append(
            DocumentChunk(
                chunk_id=str(item["chunk_id"]),
                document_name=str(item["document_name"]),
                source_folder=str(item.get("source_folder") or "migrated"),
                page=item.get("page"),
                section=item.get("section"),
                text=str(item["text"]),
                document_id=item.get("document_id"),
                version=item.get("version"),
                source_layer=str(item.get("source_layer") or "citizen_upload"),
            )
        )
    return out


def migrate_namespace(store_dir: Path, embedder: OnnxMultilingualE5Backend) -> dict:
    meta_path = store_dir / "meta.json"
    chunks_path = store_dir / "chunks.json"
    if not (meta_path.exists() and chunks_path.exists()):
        return {"namespace": store_dir.name, "action": "skipped_incomplete"}

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    old_embedder = meta.get("embedder")
    old_dim = meta.get("dimension")
    if old_embedder == embedder.name and old_dim == embedder.dimension:
        return {
            "namespace": store_dir.name,
            "action": "already_migrated",
            "embedder": old_embedder,
            "dimension": old_dim,
            "chunks": meta.get("chunk_count", 0),
        }

    doc_chunks = _chunks_from_persisted_json(chunks_path)
    store = HybridVectorStore(store_dir=store_dir, embedder=embedder)
    store.build_index(doc_chunks)
    health = store.get_index_health()
    assert health["consistent"], f"Consistency check failed for {store_dir}: {health}"
    assert health["embedder"] == embedder.name
    assert health["stored_dimension"] == embedder.dimension
    assert len(health["backups"]) >= 1, f"Backup missing for {store_dir}"

    return {
        "namespace": store_dir.name,
        "action": "migrated",
        "from": f"{old_embedder} (dim={old_dim})",
        "to": f"{health['embedder']} (dim={health['stored_dimension']})",
        "chunks": health["chunk_count"],
        "faiss_enabled": health["faiss_enabled"],
        "backup": health["backups"][-1],
    }


def main() -> None:
    embedder = OnnxMultilingualE5Backend(settings.embedding_model)
    base = settings.vector_store_dir
    targets = [base]
    for child in sorted(base.iterdir()):
        if child.is_dir() and not child.name.startswith(".") and (child / "meta.json").exists():
            targets.append(child)

    report = [migrate_namespace(t, embedder) for t in targets]
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
