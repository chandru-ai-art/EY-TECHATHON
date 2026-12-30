"""Persistent hybrid vector store: FAISS (when installed) or NumPy cosine + BM25 reranking."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from ..config import settings
from .document_loader import DocumentChunk
from .embeddings import EmbeddingBackend, LocalHashMultilingualEmbedding, build_embedding_backend

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)

_STOP_WORDS = {
    # English function words
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
    "in", "on", "at", "to", "for", "of", "by", "from", "with", "about", "as",
    "and", "or", "but", "if", "so", "no", "not", "do", "does", "did", "can",
    "could", "will", "would", "shall", "should", "may", "might", "must",
    "who", "what", "when", "where", "why", "how", "which", "whom", "whose",
    "this", "that", "these", "those", "it", "its", "i", "me", "my", "you",
    "your", "we", "our", "they", "their", "he", "she", "him", "her", "there",
    "here", "have", "has", "had", "get", "give", "tell", "need", "please",
    # Hindi / Hinglish function words
    "mujhe", "mera", "meri", "mere", "tum", "aap", "aapka", "hum", "kya",
    "kaise", "kaisa", "kaisi", "kab", "kahan", "kaun", "kitna", "kitni",
    "hai", "hain", "tha", "the", "thi", "ho", "hota", "hoti", "hoga", "hogi",
    "kar", "kare", "karein", "karna", "karne", "chahiye", "lagta", "lagte",
    "batao", "bataye", "batayein", "aur", "ya", "par", "se", "ko", "ka", "ki",
    "ke", "mein", "me", "ne", "bhi", "nahi", "ye", "yeh", "woh", "wo", "is",
    "us", "iska", "iski", "iske", "unke", "milega", "milegi", "milta", "milti",
    "मुझे", "मेरा", "मेरी", "मेरे", "आप", "आपका", "हम", "क्या", "कैसे", "कैसा",
    "कब", "कहाँ", "कहां", "कौन", "कितना", "कितनी", "है", "हैं", "था", "थे", "थी",
    "हो", "होता", "होती", "होगा", "करें", "करना", "चाहिए", "बताओ", "बताइए",
    "और", "या", "पर", "से", "को", "का", "की", "के", "में", "ने", "भी", "नहीं",
    "यह", "वह", "इस", "उस", "इसके", "मिलेगा", "मिलता", "मिलती", "लिए", "जाता",
    "आज", "कल", "अभी", "वाला", "वाली", "बारे", "कर", "सकते", "सकता",
    # Common regional question words
    "எப்படி", "என்ன", "ఎలా", "ఏమి", "ಹೇಗೆ", "ಏನು", "কীভাবে", "কী", "कसे", "काय", "કેવી", "શું", "ਕਿਵੇਂ", "ਕੀ",
}

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except Exception:
    faiss = None
    HAS_FAISS = False


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOP_WORDS and len(t) > 1]


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically write bytes to target using a same-directory temp file and os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp", delete=False
        ) as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = tmp.name
        os.replace(tmp_path, str(target))
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _atomic_save_npy(target: Path, array: np.ndarray) -> None:
    """Atomically save a NumPy array without appending an extra .npy suffix."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp", delete=False
        ) as tmp:
            np.save(tmp, array)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = tmp.name
        os.replace(tmp_path, str(target))
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


class HybridVectorStore:
    """Stores document chunks with dense/hashed vectors + BM25 lexical scoring."""

    def __init__(self, store_dir: Path | None = None) -> None:
        self.store_dir = store_dir or settings.vector_store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_path = self.store_dir / "chunks.json"
        self.meta_path = self.store_dir / "meta.json"
        self.vectors_path = self.store_dir / "vectors.npy"
        self.faiss_path = self.store_dir / "index.faiss"

        self._lock = threading.RLock()
        self.embedder: EmbeddingBackend = build_embedding_backend()
        self.chunks: list[dict[str, Any]] = []
        self.vectors: np.ndarray = np.zeros((0, self.embedder.dimension), dtype=np.float32)
        self._faiss_index: Any = None
        self._bm25: BM25Okapi | None = None

        self.load()

    @property
    def backend_name(self) -> str:
        with self._lock:
            engine = "FAISS" if (HAS_FAISS and self._faiss_index is not None) else "NumPy-Cosine"
            return f"{engine} + BM25 ({self.embedder.name})"

    def _build_runtime_structures(
        self, chunks: list[dict[str, Any]], vectors: np.ndarray
    ) -> tuple[BM25Okapi | None, Any]:
        if chunks:
            corpus = [_tokenize(f"{c.get('section', '')} {c['text']}") for c in chunks]
            bm25 = BM25Okapi(corpus)
        else:
            bm25 = None

        if HAS_FAISS and len(vectors) > 0:
            dim = int(vectors.shape[1])
            index = faiss.IndexFlatIP(dim)
            index.add(np.ascontiguousarray(vectors, dtype=np.float32))
            faiss_index = index
        else:
            faiss_index = None
        return bm25, faiss_index

    def _rebuild_runtime_structures(self) -> None:
        with self._lock:
            self._bm25, self._faiss_index = self._build_runtime_structures(
                self.chunks, self.vectors
            )

    def load(self) -> bool:
        """Load persisted index safely if available and uncorrupted."""
        if not (self.chunks_path.exists() and self.vectors_path.exists() and self.meta_path.exists()):
            return False
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("meta.json is not an object")
            if meta.get("embedder") != self.embedder.name:
                logger.info(
                    "Embedding backend changed (%s -> %s); will re-index.",
                    meta.get("embedder"),
                    self.embedder.name,
                )
                return False
            chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            vectors = np.load(str(self.vectors_path)).astype(np.float32)
            if not isinstance(chunks, list) or vectors.ndim != 2 or len(chunks) != len(vectors):
                raise ValueError("Persisted index files are inconsistent or corrupted")
            bm25, faiss_index = self._build_runtime_structures(chunks, vectors)
            with self._lock:
                self.chunks = chunks
                self.vectors = vectors
                self._bm25 = bm25
                self._faiss_index = faiss_index
            return True
        except Exception as exc:
            logger.warning("Failed to load persisted vector store (%s); starting empty.", exc)
            with self._lock:
                self.chunks = []
                self.vectors = np.zeros((0, self.embedder.dimension), dtype=np.float32)
                self._bm25 = None
                self._faiss_index = None
            return False

    def save(self) -> None:
        with self._lock:
            chunks_snapshot = list(self.chunks)
            vectors_snapshot = self.vectors.copy()
            embedder_name = self.embedder.name
            dim = (
                int(vectors_snapshot.shape[1])
                if vectors_snapshot.ndim == 2 and len(vectors_snapshot)
                else self.embedder.dimension
            )
            faiss_snapshot = self._faiss_index

            chunks_bytes = json.dumps(chunks_snapshot, ensure_ascii=False, indent=2).encode("utf-8")
            meta_bytes = json.dumps(
                {
                    "embedder": embedder_name,
                    "dimension": dim,
                    "chunk_count": len(chunks_snapshot),
                    "faiss_enabled": HAS_FAISS,
                },
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8")

            _atomic_write_bytes(self.chunks_path, chunks_bytes)
            _atomic_save_npy(self.vectors_path, vectors_snapshot)
            _atomic_write_bytes(self.meta_path, meta_bytes)
            if HAS_FAISS and faiss_snapshot is not None:
                tmp_faiss = self.faiss_path.with_suffix(".faiss.tmp")
                try:
                    faiss.write_index(faiss_snapshot, str(tmp_faiss))
                    os.replace(str(tmp_faiss), str(self.faiss_path))
                finally:
                    if tmp_faiss.exists():
                        try:
                            tmp_faiss.unlink()
                        except OSError:
                            pass

    def build_index(self, document_chunks: list[DocumentChunk]) -> None:
        """Embed all chunks and atomically swap + persist FAISS/NumPy + BM25 index."""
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
        texts = [c.text for c in document_chunks]
        with self._lock:
            embedder = self.embedder
        if texts:
            try:
                new_vectors = embedder.embed_documents(texts)
            except Exception as exc:
                logger.warning(
                    "Embedding backend %s failed (%s); falling back to local multilingual hash.",
                    embedder.name,
                    exc,
                )
                embedder = LocalHashMultilingualEmbedding()
                new_vectors = embedder.embed_documents(texts)
        else:
            new_vectors = np.zeros((0, embedder.dimension), dtype=np.float32)

        new_bm25, new_faiss = self._build_runtime_structures(new_chunks, new_vectors)
        with self._lock:
            self.embedder = embedder
            self.chunks = new_chunks
            self.vectors = new_vectors
            self._bm25 = new_bm25
            self._faiss_index = new_faiss
            self.save()

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Hybrid search combining normalized vector cosine similarity + BM25 lexical match."""
        with self._lock:
            chunks = self.chunks
            vectors = self.vectors
            bm25 = self._bm25
            faiss_index = self._faiss_index
            embedder = self.embedder

        if not chunks or len(vectors) == 0:
            return []

        try:
            q_vec = embedder.embed_query(query).astype(np.float32)
        except Exception as exc:
            logger.warning("Query embedding failed (%s); using BM25 only.", exc)
            q_vec = None

        n = len(chunks)
        vec_scores = np.zeros(n, dtype=np.float32)
        if q_vec is not None and q_vec.shape[0] == vectors.shape[1]:
            if HAS_FAISS and faiss_index is not None:
                sims, idxs = faiss_index.search(q_vec.reshape(1, -1), n)
                for sim, idx in zip(sims[0], idxs[0]):
                    if 0 <= idx < n:
                        vec_scores[idx] = max(0.0, float(sim))
            else:
                dots = vectors @ q_vec
                vec_scores = np.clip(dots, 0.0, 1.0)

        bm25_scores = np.zeros(n, dtype=np.float32)
        q_tokens = _tokenize(query)
        if bm25 is not None and q_tokens:
            raw_bm25 = np.asarray(bm25.get_scores(q_tokens), dtype=np.float32)
            # Soft saturation so a single keyword match never inflates unrelated queries
            bm25_scores = np.clip(raw_bm25 / (raw_bm25 + 4.5), 0.0, 1.0)

        # Combine lexical BM25 + semantic cosine score
        # When using a dense neural embedder, favor semantics slightly more
        is_neural = embedder.name.startswith(("st:", "gemini:"))
        if is_neural:
            combined = 0.72 * vec_scores + 0.28 * bm25_scores
        else:
            combined = 0.48 * vec_scores + 0.52 * bm25_scores

        order = np.argsort(-combined)[:top_k]
        results: list[dict[str, Any]] = []
        for idx in order:
            score = float(combined[idx])
            if score <= 0.01:
                continue
            item = dict(chunks[int(idx)])
            item["score"] = round(score, 4)
            item["vec_score"] = round(float(vec_scores[int(idx)]), 4)
            item["bm25_score"] = round(float(bm25_scores[int(idx)]), 4)
            results.append(item)
        return results

    def chunk_counts_by_document(self) -> dict[str, int]:
        with self._lock:
            counts: dict[str, int] = {}
            for c in self.chunks:
                key = f"{c['source_folder']}/{c['document_name']}"
                counts[key] = counts.get(key, 0) + 1
            return counts
