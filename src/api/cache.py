"""HybridCache: Redis with a thread-safe in-memory TTL fallback."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Sequence

logger = logging.getLogger(__name__)


class HybridCache:
    """Thread-safe cache supporting Redis or an in-memory TTL fallback."""

    def __init__(self, redis_client: Any | None = None, default_ttl_seconds: int = 300) -> None:
        self._redis = redis_client
        self._default_ttl = default_ttl_seconds
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, str]] = {}
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    @property
    def backend(self) -> str:
        """Return active cache backend identifier."""
        return "redis" if self._redis is not None else "memory"

    def get(self, key: str) -> Any | None:
        """Retrieve a JSON-deserialized value if present and not expired."""
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                if raw is None:
                    with self._lock:
                        self._misses += 1
                    return None
                with self._lock:
                    self._hits += 1
                return json.loads(raw)
            except Exception as exc:
                logger.warning("Redis get failed for %s; falling back to memory: %s", key, exc)

        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            expires_at, raw = entry
            if time.monotonic() >= expires_at:
                self._store.pop(key, None)
                self._misses += 1
                return None
            self._hits += 1
            return json.loads(raw)

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Store a JSON-serializable value with TTL."""
        ttl = max(int(ttl_seconds if ttl_seconds is not None else self._default_ttl), 1)
        payload = json.dumps(value)
        if self._redis is not None:
            try:
                self._redis.set(key, payload, ex=ttl)
                return
            except Exception as exc:
                logger.warning("Redis set failed for %s; falling back to memory: %s", key, exc)

        with self._lock:
            self._store[key] = (time.monotonic() + ttl, payload)

    def delete(self, key: str) -> bool:
        """Delete a single key from the active cache backend."""
        if self._redis is not None:
            deleted = False
            if hasattr(self._redis, "delete"):
                deleted = bool(self._redis.delete(key))
            elif hasattr(self._redis, "data") and isinstance(self._redis.data, dict):
                deleted = self._redis.data.pop(key, None) is not None
            if deleted:
                with self._lock:
                    self._invalidations += 1
            return deleted

        with self._lock:
            existed = self._store.pop(key, None) is not None
            if existed:
                self._invalidations += 1
            return existed

    def invalidate(
        self,
        prefix: str | None = None,
        keys: Sequence[str] | None = None,
    ) -> int:
        """Invalidate explicit keys, prefix-matched keys, or the entire cache."""
        if keys is not None:
            count = sum(1 for key in keys if self.delete(key))
            return count

        if self._redis is not None:
            matched_keys: list[str] = []
            pattern = f"{prefix}*" if prefix else "*"
            if hasattr(self._redis, "scan_iter"):
                matched_keys = [
                    k.decode("utf-8") if isinstance(k, bytes) else str(k)
                    for k in self._redis.scan_iter(match=pattern)
                ]
            elif hasattr(self._redis, "keys"):
                raw_keys = self._redis.keys(pattern)
                matched_keys = [
                    k.decode("utf-8") if isinstance(k, bytes) else str(k)
                    for k in raw_keys
                ]
            elif hasattr(self._redis, "data") and isinstance(self._redis.data, dict):
                matched_keys = [
                    str(k)
                    for k in list(self._redis.data.keys())
                    if prefix is None or str(k).startswith(prefix)
                ]

            if matched_keys:
                if hasattr(self._redis, "delete"):
                    removed = int(self._redis.delete(*matched_keys))
                elif hasattr(self._redis, "data") and isinstance(self._redis.data, dict):
                    removed = 0
                    for k in matched_keys:
                        if self._redis.data.pop(k, None) is not None:
                            removed += 1
                else:
                    removed = 0
                with self._lock:
                    self._invalidations += removed
                return removed

            return 0

        with self._lock:
            if prefix is None:
                removed = len(self._store)
                self._store.clear()
            else:
                target_keys = [k for k in self._store if k.startswith(prefix)]
                for k in target_keys:
                    self._store.pop(k, None)
                removed = len(target_keys)
            self._invalidations += removed
            return removed

    def stats(self) -> dict[str, Any]:
        """Return cache backend and hit/miss counters."""
        with self._lock:
            if self._redis is not None and hasattr(self._redis, "data") and isinstance(self._redis.data, dict):
                size = len(self._redis.data)
            else:
                size = len(self._store)
            return {
                "backend": self.backend,
                "entries": size,
                "hits": self._hits,
                "misses": self._misses,
                "invalidations": self._invalidations,
            }
