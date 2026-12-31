"""100% local pluggable multilingual embeddings with zero cloud APIs.

Priority when `EMBEDDING_PROVIDER=auto`:
1. Lightweight ONNX Runtime `intfloat/multilingual-e5-small` (quantized INT8 CPU, ~120 MB disk,
   zero PyTorch dependency) when model files exist locally or can be cached once from HF.
2. Local `sentence-transformers` if explicitly installed in the environment.
3. Fast deterministic multilingual hashed word + char n-gram embeddings (zero extra deps).
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..config import settings
from ..runtime.model_manager import model_manager

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)


class EmbeddingBackend(Protocol):
    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class LocalHashMultilingualEmbedding:
    """Lightweight L2-normalized word + character n-gram hashing embedder.

    Handles Unicode Indic scripts and English/code-mix spelling variations without
    requiring neural weights or an internet connection.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.name = "local-multilingual-hash"
        self.dimension = dimension

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)
        for tok in tokens:
            h = int(hashlib.blake2b(f"w:{tok}".encode("utf-8"), digest_size=8).hexdigest(), 16)
            vec[h % self.dimension] += (1.0 if (h & 1) == 0 else -1.0) * 1.8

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


def _find_local_e5_onnx_dir(model_name: str) -> tuple[Path, Path] | None:
    """Locate locally cached tokenizer.json and ONNX model file for E5."""
    slug = model_name.replace("/", "__")
    search_roots = [
        settings.models_dir / "embeddings" / slug,
        settings.models_dir / "embeddings" / model_name.split("/")[-1],
    ]
    onnx_candidates = (
        (
            "model_quint8_avx2.onnx",
            "model_qint8_avx512_vnni.onnx",
            "model_qint8_avx512.onnx",
            "model_quantized.onnx",
            "model_O4.onnx",
            "model.onnx",
        )
        if settings.embedding_onnx_quantized
        else ("model.onnx", "model_O4.onnx", "model_qint8_avx512_vnni.onnx", "model_quantized.onnx")
    )
    for root in search_roots:
        if not root.exists():
            continue
        tok = root / "tokenizer.json"
        if not tok.exists():
            continue
        for fname in onnx_candidates:
            for sub in (root / "onnx" / fname, root / fname):
                if sub.exists():
                    return sub, tok
    return None


class OnnxMultilingualE5Backend:
    """Lightweight CPU ONNX Runtime backend for `intfloat/multilingual-e5-small` (MIT, 384-dim)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        self.model_name = model_name
        self.name = f"onnx:{model_name}"
        self.dimension = 384
        self._is_e5 = "e5" in model_name.lower()
        self._lock = threading.RLock()
        self._session: Any = None
        self._tokenizer: Any = None

        found = _find_local_e5_onnx_dir(model_name)
        if found is None:
            raise FileNotFoundError(
                f"Local ONNX files for '{model_name}' not found under {settings.models_dir / 'embeddings'}."
            )
        self._onnx_path, self._tokenizer_path = found
        self._load()
        model_manager.register("embedder", self.unload)

    def _load(self) -> None:
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, settings.whisper_cpu_threads)
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
        self._tokenizer.enable_truncation(max_length=512)
        self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self._session = ort.InferenceSession(
            str(self._onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        model_manager.mark_used("embedder", True)

    def unload(self) -> None:
        with self._lock:
            self._session = None
            self._tokenizer = None

    def _encode_batch(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        with self._lock:
            if self._session is None or self._tokenizer is None:
                self._load()
            model_manager.mark_used("embedder", True)
            assert self._session is not None and self._tokenizer is not None

            all_vecs: list[np.ndarray] = []
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = self._tokenizer.encode_batch(batch)
                input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
                attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
                feed: dict[str, np.ndarray] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                }
                if "token_type_ids" in self._input_names:
                    feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

                outputs = self._session.run(None, feed)
                token_emb = np.asarray(outputs[0], dtype=np.float32)  # (B, L, D)
                mask = attention_mask[:, :, None].astype(np.float32)
                pooled = (token_emb * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                normed = pooled / norms
                self.dimension = int(normed.shape[1])
                all_vecs.append(normed.astype(np.float32))
            return np.vstack(all_vecs).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        prepared = [f"passage: {t}" for t in texts] if self._is_e5 else texts
        return self._encode_batch(prepared)

    def embed_query(self, text: str) -> np.ndarray:
        prepared = f"query: {text}" if self._is_e5 else text
        return self._encode_batch([prepared])[0]


class SentenceTransformerBackend:
    """Optional local `sentence-transformers` backend (for hosts with PyTorch installed)."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model_name = model_name
        self.name = f"st:{model_name}"
        self._model = SentenceTransformer(
            model_name,
            device="cpu",
            local_files_only=settings.embedding_offline_only,
        )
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


def get_embedding_status() -> dict[str, Any]:
    onnx_found = _find_local_e5_onnx_dir(settings.embedding_model)
    st_installed = False
    try:
        import sentence_transformers  # noqa: F401

        st_installed = True
    except Exception:
        pass
    return {
        "configured_provider": settings.embedding_provider,
        "configured_model": settings.embedding_model,
        "onnx_model_ready": onnx_found is not None,
        "onnx_model_path": str(onnx_found[0]) if onnx_found else None,
        "sentence_transformers_installed": st_installed,
    }


def build_embedding_backend() -> EmbeddingBackend:
    """Select the best available 100% local embedding backend."""
    pref = settings.embedding_provider
    if pref in ("local", "hash", "local_hash"):
        return LocalHashMultilingualEmbedding()

    # 1. Preferred lightweight ONNX Runtime backend (zero PyTorch!)
    if pref in ("auto", "onnx", "e5"):
        try:
            return OnnxMultilingualE5Backend(settings.embedding_model)
        except Exception as exc:
            if pref == "onnx":
                logger.warning("ONNX embeddings unavailable (%s); falling back to local hash.", exc)

    # 2. Optional sentence-transformers (if installed)
    if pref in ("auto", "sentence_transformers", "e5", "bge"):
        try:
            import sentence_transformers  # noqa: F401

            return SentenceTransformerBackend(settings.embedding_model)
        except Exception as exc:
            if pref not in ("auto",):
                logger.warning("Requested sentence-transformers failed (%s); falling back.", exc)

    return LocalHashMultilingualEmbedding()
