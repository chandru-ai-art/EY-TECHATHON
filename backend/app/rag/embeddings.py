"""Pluggable multilingual embeddings with graceful offline fallback.

Priority when EMBEDDING_PROVIDER=auto:
1. Local sentence-transformers (e.g. intfloat/multilingual-e5-large or BAAI/bge-m3) if installed.
2. Google Gemini text-embedding-004 API if GEMINI_API_KEY is configured.
3. Fast deterministic multilingual hashed word + char-ngram embeddings (zero external deps).
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import httpx
import numpy as np

from ..config import settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)


class EmbeddingBackend(Protocol):
    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class LocalHashMultilingualEmbedding:
    """Lightweight L2-normalized word + character n-gram hashing embedder.

    Handles Unicode Indic scripts and English/Hinglish spelling variations without
    requiring PyTorch or an internet connection.
    """

    def __init__(self, dimension: int = 1024) -> None:
        self.name = "local-multilingual-hash"
        self.dimension = dimension

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)
        for tok in tokens:
            h = int(hashlib.blake2b(f"w:{tok}".encode("utf-8"), digest_size=8).hexdigest(), 16)
            idx = h % self.dimension
            sign = 1.0 if (h & 1) == 0 else -1.0
            vec[idx] += sign * 1.8

            # Add character trigrams/4-grams for fuzzy Hinglish / morphology matching
            padded = f"<{tok}>"
            for n in (3, 4):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        gram = padded[i : i + n]
                        hg = int(
                            hashlib.blake2b(f"c:{gram}".encode("utf-8"), digest_size=8).hexdigest(),
                            16,
                        )
                        vec[hg % self.dimension] += (1.0 if (hg & 1) == 0 else -1.0) * 0.45

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode_one(text)


class GeminiEmbeddingBackend:
    """Google Gemini embedding backend via REST API (supports gemini-embedding-001)."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001") -> None:
        self.api_key = api_key
        self.model = model
        self.name = f"gemini:{model}"
        self.dimension = 3072

    def _call_batch(self, texts: list[str], task_type: str) -> np.ndarray:
        candidates = [self.model]
        if "gemini-embedding-001" not in candidates:
            candidates.append("gemini-embedding-001")

        last_exc: Exception | None = None
        for model_name in candidates:
            endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:batchEmbedContents"
            )
            requests = [
                {
                    "model": f"models/{model_name}",
                    "content": {"parts": [{"text": t[:4000]}]},
                    "taskType": task_type,
                }
                for t in texts
            ]
            try:
                all_vecs: list[list[float]] = []
                for i in range(0, len(requests), 50):
                    resp = httpx.post(
                        endpoint,
                        headers={"x-goog-api-key": self.api_key},
                        json={"requests": requests[i : i + 50]},
                        timeout=30.0,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    for item in data.get("embeddings", []):
                        all_vecs.append(item["values"])
                arr = np.array(all_vecs, dtype=np.float32)
                self.dimension = arr.shape[1]
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                return arr / norms
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return self._call_batch(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._call_batch([text], task_type="RETRIEVAL_QUERY")[0]


class SentenceTransformerBackend:
    """Local dense multilingual embeddings (e.g. intfloat/multilingual-e5-large or BAAI/bge-m3)."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model_name = model_name
        self.name = f"st:{model_name}"
        self._model = SentenceTransformer(model_name)
        self._is_e5 = "e5" in model_name.lower()
        sample = self._model.encode(["test"], normalize_embeddings=True)
        self.dimension = int(sample.shape[1])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        prepared = [f"passage: {t}" for t in texts] if self._is_e5 else texts
        arr = self._model.encode(prepared, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(arr, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        prepared = f"query: {text}" if self._is_e5 else text
        arr = self._model.encode([prepared], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(arr[0], dtype=np.float32)


def build_embedding_backend() -> EmbeddingBackend:
    """Select the best available embedding backend according to config and environment."""
    pref = settings.embedding_provider

    if pref in ("auto", "sentence_transformers", "e5", "bge"):
        try:
            import sentence_transformers  # noqa: F401

            return SentenceTransformerBackend(settings.embedding_model)
        except Exception as exc:
            if pref != "auto":
                logger.warning("Requested sentence-transformers failed (%s); falling back.", exc)

    if pref in ("auto", "gemini") and settings.gemini_api_key:
        try:
            backend = GeminiEmbeddingBackend(
                settings.gemini_api_key, settings.gemini_embedding_model
            )
            # Light validation probe deferred until index build / fallback on network error
            return backend
        except Exception as exc:
            logger.warning("Gemini embeddings unavailable (%s); falling back to local.", exc)

    return LocalHashMultilingualEmbedding()
