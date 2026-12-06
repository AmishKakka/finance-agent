"""In-process TTL cache with a byte budget, LRU eviction, and in-flight coalescing.

KiteBrief's report cache returns FRESH, STALE, or MISS and collapses concurrent
misses for one key. v1's EDGAR cache does none of the size limits: a stale
companyfacts document stays until that CIK is fetched again. This cache evicts.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Awaitable, Callable, Generic, TypeVar

T = TypeVar("T")


@dataclass
class CacheHit(Generic[T]):
    state: str  # FRESH, STALE, or MISS
    value: T | None = None
    age_seconds: float = 0.0


def _size_of(value: object) -> int:
    try:
        encoded = json.dumps(value, default=str, ensure_ascii=False)
    except TypeError:
        encoded = str(value)
    return len(encoded.encode("utf-8"))


class TtlCache(Generic[T]):
    def __init__(self, max_entries: int, max_bytes: int, ttl_seconds: float) -> None:
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.ttl_seconds = ttl_seconds
        self._items: OrderedDict[str, tuple[float, int, T]] = OrderedDict()
        self._inflight: dict[str, asyncio.Future] = {}
        self.resident_bytes = 0
        self.hits = 0
        self.misses = 0
        self.stale_hits = 0
        self.evictions = 0
        self.rejected_oversize = 0

    def lookup(self, key: str, now: float | None = None) -> CacheHit[T]:
        now = time.monotonic() if now is None else now
        item = self._items.get(key)
        if item is None:
            self.misses += 1
            return CacheHit(state="MISS")
        stored_at, _size, value = item
        age = now - stored_at
        self._items.move_to_end(key)
        if age <= self.ttl_seconds:
            self.hits += 1
            return CacheHit(state="FRESH", value=value, age_seconds=age)
        self.stale_hits += 1
        return CacheHit(state="STALE", value=value, age_seconds=age)

    def store(self, key: str, value: T, now: float | None = None) -> bool:
        size = _size_of(value)
        if size > self.max_bytes:
            self.rejected_oversize += 1
            self.invalidate(key)
            return False
        now = time.monotonic() if now is None else now
        previous = self._items.pop(key, None)
        if previous is not None:
            self.resident_bytes -= previous[1]
        self._items[key] = (now, size, value)
        self.resident_bytes += size
        self._evict(now)
        return True

    def invalidate(self, key: str) -> None:
        previous = self._items.pop(key, None)
        if previous is not None:
            self.resident_bytes -= previous[1]

    def _evict(self, now: float) -> None:
        # Drop expired entries first, oldest first, then the least recently used.
        expired = [
            key
            for key, (stored_at, _size, _value) in self._items.items()
            if now - stored_at > self.ttl_seconds
        ]
        for key in expired:
            if len(self._items) <= self.max_entries and self.resident_bytes <= self.max_bytes:
                break
            self.invalidate(key)
            self.evictions += 1
        while self._items and (
            len(self._items) > self.max_entries or self.resident_bytes > self.max_bytes
        ):
            key, _item = self._items.popitem(last=False)
            self.resident_bytes -= _item[1]
            self.evictions += 1

    async def coalesce(
        self,
        key: str,
        producer: Callable[[], Awaitable[T]],
        *,
        force: bool = False,
        now: float | None = None,
    ) -> tuple[T, str]:
        """Return a fresh value. Concurrent callers for one key share one producer."""
        if not force:
            hit = self.lookup(key, now=now)
            if hit.state == "FRESH" and hit.value is not None:
                return hit.value, "HIT"
        existing = self._inflight.get(key)
        if existing is not None:
            value = await asyncio.shield(existing)
            return value, "COALESCED"
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._inflight[key] = future
        try:
            value = await producer()
            self.store(key, value, now=now)
            if not future.done():
                future.set_result(value)
            return value, "MISS"
        except Exception as exc:
            hit = self.lookup(key, now=now)
            if hit.state == "STALE" and hit.value is not None and not force:
                if not future.done():
                    future.set_result(hit.value)
                return hit.value, "STALE_FALLBACK"
            if not future.done():
                future.set_exception(exc)
                future.exception()
            raise
        finally:
            self._inflight.pop(key, None)

    def stats(self) -> dict:
        return {
            "entries": len(self._items),
            "resident_bytes": self.resident_bytes,
            "max_entries": self.max_entries,
            "max_bytes": self.max_bytes,
            "ttl_seconds": self.ttl_seconds,
            "hits": self.hits,
            "misses": self.misses,
            "stale_hits": self.stale_hits,
            "evictions": self.evictions,
            "rejected_oversize": self.rejected_oversize,
        }
