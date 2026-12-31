"""Lightweight lazy-loading and memory-guard manager for local AI models.

Critical for constrained CPU hosts (e.g. 7 GiB RAM laptops): tracks registered
heavy models (Whisper STT, IndicConformer, ONNX embedders, Piper voices), exposes
`/proc/meminfo` headroom snapshots, and releases idle/competing models before
loading another heavy model (such as Ollama Qwen3).
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..config import settings

logger = logging.getLogger(__name__)


def get_memory_snapshot() -> dict[str, Any]:
    """Read Linux memory headroom without psutil dependency."""
    total_mb = 0.0
    avail_mb = 0.0
    swap_total_mb = 0.0
    swap_free_mb = 0.0
    rss_mb = 0.0

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 2:
                    continue
                val_mb = int(parts[1]) / 1024.0
                if parts[0] == "MemTotal:":
                    total_mb = val_mb
                elif parts[0] == "MemAvailable:":
                    avail_mb = val_mb
                elif parts[0] == "SwapTotal:":
                    swap_total_mb = val_mb
                elif parts[0] == "SwapFree:":
                    swap_free_mb = val_mb
        except Exception:
            pass

    status_path = Path("/proc/self/status")
    if status_path.exists():
        try:
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    rss_mb = int(line.split()[1]) / 1024.0
                    break
        except Exception:
            pass

    swap_used_mb = max(0.0, swap_total_mb - swap_free_mb)
    swap_used_pct = (swap_used_mb / swap_total_mb * 100.0) if swap_total_mb > 0 else 0.0

    return {
        "total_mb": round(total_mb, 1),
        "available_mb": round(avail_mb, 1),
        "swap_total_mb": round(swap_total_mb, 1),
        "swap_used_mb": round(swap_used_mb, 1),
        "swap_used_pct": round(swap_used_pct, 1),
        "process_rss_mb": round(rss_mb, 1),
        "low_memory": (avail_mb > 0 and avail_mb < settings.low_memory_mb_threshold) or swap_used_pct >= 80.0,
    }


class LocalModelManager:
    """Registry coordinating lazy model unloading and sequential heavy inference."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._unload_hooks: dict[str, Callable[[], None]] = {}
        self._last_used: dict[str, float] = {}
        self._loaded: dict[str, bool] = {}
        self._inference_sem = threading.BoundedSemaphore(1)

    def can_load_heavy_model(self, required_mb: float = 400.0) -> tuple[bool, dict[str, Any]]:
        """Check whether host has enough available RAM to safely load a heavy model."""
        snap = get_memory_snapshot()
        avail = float(snap.get("available_mb") or 0.0)
        if avail <= 0:
            return True, snap
        ok = avail >= required_mb
        return ok, snap

    @contextmanager
    def inference_slot(
        self, name: str, *, required_mb: float = 0.0, timeout_s: float = 30.0
    ) -> Iterator[None]:
        """Serialize heavy inference jobs on low-RAM CPU hosts to avoid swap thrash/OOM."""
        if not settings.sequential_heavy_models:
            yield
            return
        acquired = self._inference_sem.acquire(timeout=timeout_s)
        if not acquired:
            raise RuntimeError(
                f"Another local AI inference task is still running; timed out waiting for '{name}'."
            )
        try:
            if required_mb > 0:
                ok, snap = self.can_load_heavy_model(required_mb)
                if not ok:
                    self.prepare_for_heavy_model(name)
                    ok, snap = self.can_load_heavy_model(required_mb)
                    if not ok:
                        raise MemoryError(
                            f"Insufficient free RAM for '{name}' "
                            f"({snap['available_mb']:.0f} MB free, need >= {required_mb:.0f} MB)."
                        )
            yield
        finally:
            self._inference_sem.release()

    def register(self, name: str, unload_fn: Callable[[], None]) -> None:
        with self._lock:
            self._unload_hooks[name] = unload_fn
            self._loaded.setdefault(name, False)

    def mark_used(self, name: str, loaded: bool = True) -> None:
        with self._lock:
            self._last_used[name] = time.monotonic()
            self._loaded[name] = loaded

    def unload(self, name: str) -> bool:
        with self._lock:
            hook = self._unload_hooks.get(name)
            was_loaded = self._loaded.get(name, False)
            if hook is None or not was_loaded:
                return False
            try:
                hook()
                self._loaded[name] = False
                gc.collect()
                logger.info("Released local model '%s' to reclaim RAM.", name)
                return True
            except Exception as exc:
                logger.warning("Failed to unload model '%s': %s", name, exc)
                return False

    def prepare_for_heavy_model(self, name: str, *, exclude: set[str] | None = None) -> list[str]:
        """Evict idle or competing heavy models when RAM headroom is tight."""
        released: list[str] = []
        snap = get_memory_snapshot()
        should_evict = settings.sequential_heavy_models or snap["low_memory"]
        if not should_evict:
            return released

        skip = set(exclude or set())
        skip.add(name)
        now = time.monotonic()

        with self._lock:
            for model_name, is_loaded in list(self._loaded.items()):
                if model_name in skip or not is_loaded:
                    continue
                age = now - self._last_used.get(model_name, 0.0)
                if snap["low_memory"] or age >= settings.model_idle_ttl_s or settings.sequential_heavy_models:
                    if self.unload(model_name):
                        released.append(model_name)
        return released

    def evict_idle(self) -> list[str]:
        released: list[str] = []
        now = time.monotonic()
        with self._lock:
            for model_name, is_loaded in list(self._loaded.items()):
                if not is_loaded:
                    continue
                if (now - self._last_used.get(model_name, 0.0)) >= settings.model_idle_ttl_s:
                    if self.unload(model_name):
                        released.append(model_name)
        return released

    def status(self) -> dict[str, Any]:
        with self._lock:
            models = {
                name: {
                    "loaded": self._loaded.get(name, False),
                    "idle_s": round(time.monotonic() - self._last_used[name], 1)
                    if name in self._last_used and self._loaded.get(name, False)
                    else None,
                }
                for name in sorted(self._unload_hooks)
            }
        return {"memory": get_memory_snapshot(), "models": models}


model_manager = LocalModelManager()
