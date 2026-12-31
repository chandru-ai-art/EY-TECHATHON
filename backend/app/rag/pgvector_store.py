"""PostgreSQL + pgvector hybrid retrieval store with HNSW cosine + FTS/BM25 RRF fusion.

Preserves strict authority/workspace isolation via `namespace` column:
- `default` (legacy admin/regression KB)
- `approved_pack` (Layer 1 organizer-approved docs)
- `session:<session_id>` (Layer 2 citizen session uploads)
- `workspace:<workspace_id>` (Mode A universal document workspace)

License: PostgreSQL License (psycopg / pgvector).
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any

import numpy as np

from ..config import settings
from .document_loader import DocumentChunk
from .embeddings import EmbeddingBackend, LocalHashMultilingualEmbedding, build_embedding_backend

logger = logging.getLogger(__name__)

_SAFE_SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,40}$")
_TOKEN_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)


def _tokenize_simple(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 1]


def check_pgvector_available(dsn: str | None = None) -> tuple[bool, str]:
    """Verify PostgreSQL connectivity and pgvector extension presence."""
    conn_dsn = (dsn if dsn is not None else settings.pg_dsn).strip()
    if not conn_dsn:
        return False, "PG_DSN not configured"
    try:
        import psycopg  # type: ignore
        from pgvector.psycopg import register_vector  # type: ignore
    except ImportError:
        return False, "psycopg or pgvector Python package not installed"

    try:
        with psycopg.connect(conn_dsn, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                row = cur.fetchone()
                if row is None:
                    return False, "pgvector extension not enabled in database (run CREATE EXTENSION vector)"
                register_vector(conn)
                return True, f"pgvector {row[0]}"
    except Exception as exc:
        return False, f"PostgreSQL unavailable: {exc}"


class PgVectorStore:
    """Hybrid pgvector (HNSW cosine) + FTS/BM25 store fused with Reciprocal Rank Fusion (RRF)."""

    def __init__(self, namespace: str = "default", dsn: str | None = None) -> None:
        import psycopg  # type: ignore
        from pgvector.psycopg import register_vector  # noqa: F401, type: ignore

        self._psycopg = psycopg
        self.dsn = (dsn or settings.pg_dsn).strip()
        if not self.dsn:
            raise ValueError("PG_DSN must be set to use PgVectorStore.")
        schema = settings.pg_schema
        if not _SAFE_SCHEMA_RE.fullmatch(schema):
            raise ValueError(f"Invalid PG_SCHEMA identifier: {schema!r}")
        self.schema = schema
        self.namespace = namespace
        self._lock = threading.RLock()
        self.embedder: EmbeddingBackend = build_embedding_backend()
        self.chunks: list[dict[str, Any]] = []
        self._ensure_schema()
        self.load()

    @property
    def backend_name(self) -> str:
        return f"pgvector-HNSW + FTS/BM25-RRF ({self.embedder.name})"

    def _connect(self):
        from pgvector.psycopg import register_vector  # type: ignore

        conn = self._psycopg.connect(self.dsn, autocommit=False)
        register_vector(conn)
        return conn

    def _ensure_schema(self) -> None:
        dim = int(self.embedder.dimension)
        with self._psycopg.connect(self.dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(f"CREATE SCHEMA IF NOT EXISTS {self.schema}")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.schema}.chunks (
                        id BIGSERIAL PRIMARY KEY,
                        namespace TEXT NOT NULL,
                        chunk_id TEXT NOT NULL,
                        document_name TEXT NOT NULL,
                        source_folder TEXT NOT NULL,
                        page INTEGER,
                        section TEXT,
                        text TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        version TEXT NOT NULL DEFAULT '1.0',
                        source_layer TEXT NOT NULL DEFAULT 'citizen_upload',
                        embedder_name TEXT NOT NULL,
                        embedding vector({dim}),
                        tsv tsvector GENERATED ALWAYS AS (
                            to_tsvector('simple', coalesce(section, '') || ' ' || text)
                        ) STORED,
                        UNIQUE (namespace, chunk_id)
                    )
                    """
                )
                cur.execute(
                    f"""
                    CREATE INDEX IF NOT EXISTS idx_nami_chunks_ns
                    ON {self.schema}.chunks (namespace)
                    """
                )
                cur.execute(
                    f"""
                    CREATE INDEX IF NOT EXISTS idx_nami_chunks_tsv
                    ON {self.schema}.chunks USING GIN (tsv)
                    """
                )
                try:
                    cur.execute(
                        f"""
                        CREATE INDEX IF NOT EXISTS idx_nami_chunks_vec
                        ON {self.schema}.chunks USING hnsw (embedding vector_cosine_ops)
                        """
                    )
                except Exception as exc:
                    logger.debug("HNSW index creation skipped (%s); exact scan still works.", exc)

    def load(self) -> bool:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        SELECT chunk_id, document_name, source_folder, page, section,
                               text, document_id, version, source_layer, embedder_name
                        FROM {self.schema}.chunks
                        WHERE namespace = %s
                        ORDER BY id ASC
                        """,
                        (self.namespace,),
                    )
                    rows = cur.fetchall()
            if not rows:
                with self._lock:
                    self.chunks = []
                return False
            # If embedder changed, mark unloaded so caller triggers reindex cleanly
            if rows[0][9] != self.embedder.name:
                logger.info(
                    "pgvector namespace '%s' embedder mismatch (%s -> %s); will re-index.",
                    self.namespace,
                    rows[0][9],
                    self.embedder.name,
                )
                with self._lock:
                    self.chunks = []
                return False
            loaded = [
                {
                    "chunk_id": r[0],
                    "document_name": r[1],
                    "source_folder": r[2],
                    "page": r[3],
                    "section": r[4],
                    "text": r[5],
                    "document_id": r[6],
                    "version": r[7],
                    "source_layer": r[8],
                }
                for r in rows
            ]
            with self._lock:
                self.chunks = loaded
            return True
        except Exception as exc:
            logger.warning("Failed to load pgvector namespace '%s': %s", self.namespace, exc)
            return False

    def build_index(self, document_chunks: list[DocumentChunk]) -> None:
        texts = [c.text for c in document_chunks]
        with self._lock:
            embedder = self.embedder
        if texts:
            try:
                vectors = embedder.embed_documents(texts)
            except Exception as exc:
                logger.warning("Embedding failed (%s); falling back to local hash.", exc)
                embedder = LocalHashMultilingualEmbedding()
                vectors = embedder.embed_documents(texts)
        else:
            vectors = np.zeros((0, embedder.dimension), dtype=np.float32)

        new_chunks = [
            {
                "chunk_id": c.chunk_id,
                "document_name": c.document_name,
                "source_folder": c.source_folder,
                "page": c.page,
                "section": c.section,
                "text": c.text,
                "document_id": c.document_id or f"{c.source_folder}:{c.document_name}",
                "version": c.version or "1.0",
                "source_layer": c.source_layer,
            }
            for c in document_chunks
        ]

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"DELETE FROM {self.schema}.chunks WHERE namespace = %s", (self.namespace,))
                for item, vec in zip(new_chunks, vectors):
                    cur.execute(
                        f"""
                        INSERT INTO {self.schema}.chunks
                        (namespace, chunk_id, document_name, source_folder, page, section,
                         text, document_id, version, source_layer, embedder_name, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            self.namespace,
                            item["chunk_id"],
                            item["document_name"],
                            item["source_folder"],
                            item["page"],
                            item["section"],
                            item["text"],
                            item["document_id"],
                            item["version"],
                            item["source_layer"],
                            embedder.name,
                            vec.tolist(),
                        ),
                    )
            conn.commit()

        with self._lock:
            self.embedder = embedder
            self.chunks = new_chunks

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Hybrid HNSW cosine similarity + PostgreSQL simple-FTS fused with RRF."""
        if not query.strip():
            return []

        with self._lock:
            embedder = self.embedder
            if not self.chunks:
                return []

        try:
            q_vec = embedder.embed_query(query).astype(np.float32)
        except Exception:
            q_vec = None

        pool_k = max(top_k * 4, 20)
        vec_hits: dict[str, tuple[int, float, dict[str, Any]]] = {}
        fts_hits: dict[str, tuple[int, float, dict[str, Any]]] = {}

        with self._connect() as conn:
            with conn.cursor() as cur:
                if q_vec is not None:
                    cur.execute(
                        f"""
                        SELECT chunk_id, document_name, source_folder, page, section,
                               text, document_id, version, source_layer,
                               GREATEST(0.0, 1.0 - (embedding <=> %s::vector)) AS sim
                        FROM {self.schema}.chunks
                        WHERE namespace = %s AND embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s
                        """,
                        (q_vec.tolist(), self.namespace, q_vec.tolist(), pool_k),
                    )
                    for rank, r in enumerate(cur.fetchall(), start=1):
                        vec_hits[r[0]] = (
                            rank,
                            float(r[9]),
                            {
                                "chunk_id": r[0],
                                "document_name": r[1],
                                "source_folder": r[2],
                                "page": r[3],
                                "section": r[4],
                                "text": r[5],
                                "document_id": r[6],
                                "version": r[7],
                                "source_layer": r[8],
                            },
                        )

                tokens = _tokenize_simple(query)
                if tokens:
                    tsq = " | ".join(re.sub(r"[^0-9a-z\u0900-\u0dff]", "", t) for t in tokens[:24] if t)
                    tsq = " | ".join(p for p in tsq.split(" | ") if p)
                    if tsq:
                        cur.execute(
                            f"""
                            SELECT chunk_id, document_name, source_folder, page, section,
                                   text, document_id, version, source_layer,
                                   ts_rank_cd(tsv, to_tsquery('simple', %s)) AS fts_score
                            FROM {self.schema}.chunks
                            WHERE namespace = %s AND tsv @@ to_tsquery('simple', %s)
                            ORDER BY fts_score DESC
                            LIMIT %s
                            """,
                            (tsq, self.namespace, tsq, pool_k),
                        )
                        for rank, r in enumerate(cur.fetchall(), start=1):
                            fts_hits[r[0]] = (
                                rank,
                                float(r[9]),
                                {
                                    "chunk_id": r[0],
                                    "document_name": r[1],
                                    "source_folder": r[2],
                                    "page": r[3],
                                    "section": r[4],
                                    "text": r[5],
                                    "document_id": r[6],
                                    "version": r[7],
                                    "source_layer": r[8],
                                },
                            )

        # Fuse rankings with Reciprocal Rank Fusion (RRF) + preserve raw cosine & FTS scores
        rrf_k = max(1, settings.rag_rrf_k)
        all_ids = set(vec_hits) | set(fts_hits)
        scored: list[dict[str, Any]] = []
        is_neural = embedder.name.startswith(("onnx:", "st:"))

        for cid in all_ids:
            v_entry = vec_hits.get(cid)
            f_entry = fts_hits.get(cid)
            base = (v_entry or f_entry)[2]  # type: ignore[index]
            vec_score = v_entry[1] if v_entry else 0.0
            raw_fts = f_entry[1] if f_entry else 0.0
            bm25_norm = float(np.clip(raw_fts / (raw_fts + 0.35), 0.0, 1.0))
            rrf_score = (1.0 / (rrf_k + v_entry[0]) if v_entry else 0.0) + (
                1.0 / (rrf_k + f_entry[0]) if f_entry else 0.0
            )
            if is_neural:
                combined = 0.65 * vec_score + 0.25 * bm25_norm + 0.10 * min(1.0, rrf_score * (rrf_k / 2.0))
            else:
                combined = 0.42 * vec_score + 0.48 * bm25_norm + 0.10 * min(1.0, rrf_score * (rrf_k / 2.0))

            if combined <= 0.01:
                continue
            item = dict(base)
            item["score"] = round(float(combined), 4)
            item["vec_score"] = round(float(vec_score), 4)
            item["bm25_score"] = round(float(bm25_norm), 4)
            item["rrf_score"] = round(float(rrf_score), 6)
            scored.append(item)

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def chunk_counts_by_document(self) -> dict[str, int]:
        with self._lock:
            counts: dict[str, int] = {}
            for c in self.chunks:
                key = f"{c['source_folder']}/{c['document_name']}"
                counts[key] = counts.get(key, 0) + 1
            return counts
