"""HybridCache: Redis with a thread-safe in-memory TTL fallback."""

from __future__ import annotations

import json
import threading
import time
from typing import Any


class HybridCache:
    """Thread-safe cache supporting Redis or an in-memory TTL fallback."""

    def __init__(self, redis_client: Any | None = None, default_ttl_seconds: int = 300) -> None:
        self._redis = redis_client
        self._default_ttl = default_ttl_seconds
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, str]] = {}

    def get(self, key: str) -> Any | None:
        """Retrieve a JSON-deserialized value if present and not expired."""
        if self._redis is not None:
            raw = self._redis.get(key)
            return json.loads(raw) if raw is not None else None

        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, raw = entry
            if time.monotonic() >= expires_at:
                self._store.pop(key, None)
                return None
            return json.loads(raw)

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Store a JSON-serializable value with TTL."""
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl
        payload = json.dumps(value)
        if self._redis is not None:
            self._redis.set(key, payload, ex=ttl)
            return

        with self._lock:
            self._store[key] = (time.monotonic() + ttl, payload)
