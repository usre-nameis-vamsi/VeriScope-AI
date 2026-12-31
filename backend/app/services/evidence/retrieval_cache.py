"""Process-local bounded TTL retrieval cache and single-flight request coalescing."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Callable, Sequence

from .search_provider import RawSearchResult, SearchProviderResponse

RETRIEVAL_CACHE_VERSION = "p8.8-v2"


@dataclass(frozen=True)
class CacheLookupResult:
    """Result returned from cache or coordinated single-flight execution."""

    response: SearchProviderResponse
    retrieved_at: datetime
    cache_hit: bool
    coalesced: bool
    external_request_executed: bool


@dataclass
class _CacheEntry:
    response: SearchProviderResponse
    retrieved_at: datetime
    expires_at_mono: float
    time_sensitive: bool


class _InFlightSlot:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.response: SearchProviderResponse | None = None
        self.retrieved_at: datetime = datetime.now(timezone.utc)
        self.error: BaseException | None = None


def _clone_response_with_cache_meta(
    resp: SearchProviderResponse,
    *,
    retrieved_at: datetime,
    cache_hit: bool,
) -> SearchProviderResponse:
    cloned_results = [
        RawSearchResult(
            title=r.title,
            url=r.url,
            snippet=r.snippet,
            published_date=r.published_date,
            author=r.author,
            score=r.score,
            raw_metadata={
                **(dict(r.raw_metadata) if isinstance(r.raw_metadata, dict) else {}),
                "_retrieved_at": retrieved_at,
                "_cache_hit": cache_hit,
            },
        )
        for r in resp.results
    ]
    return replace(resp, results=cloned_results)


class BoundedRetrievalCache:
    """
    Thread-safe, bounded, process-local in-memory TTL cache with single-flight coalescing
    for public external search retrieval.

    Note: Because this cache is process-local (requiring no Redis/external cache service),
    entries are not shared across independent worker processes. Never store authentication
    tokens, user profiles, private reports, or failed responses here.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        ttl_seconds: float = 300.0,
        time_sensitive_ttl_seconds: float = 60.0,
        max_entries: int = 256,
        retrieval_version: str = RETRIEVAL_CACHE_VERSION,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.enabled = bool(enabled) and ttl_seconds > 0 and max_entries > 0
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.time_sensitive_ttl_seconds = max(0.0, float(time_sensitive_ttl_seconds))
        self.max_entries = max(0, int(max_entries))
        self.retrieval_version = retrieval_version
        self._clock = clock or time.monotonic

        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()

        self._inflight_lock = threading.Lock()
        self._inflight: dict[str, _InFlightSlot] = {}

        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0
        self._coalesced_hits = 0

    @staticmethod
    def build_key(
        *,
        provider_name: str,
        query: str,
        max_results: int,
        include_domains: Sequence[str] | None = None,
        is_mock: bool = False,
        time_sensitive: bool = False,
        cache_scope: str = "request",
        retrieval_version: str = RETRIEVAL_CACHE_VERSION,
    ) -> str:
        """
        Build a privacy-scoped retrieval cache key.

        Authenticated requests use `user:<uuid>`, arbitrary/untrusted queries use an
        ephemeral request/batch scope (`req:<uuid>`), and only sanitized public-topic
        anonymous lookups share `anon:public` so user-submitted queries never leak across users.
        """
        norm_query = " ".join(query.strip().lower().split())
        norm_domains = ",".join(
            sorted({d.strip().lower() for d in (include_domains or ()) if d and d.strip()})
        )
        safe_scope = cache_scope.strip().lower() or "request"
        return (
            f"{retrieval_version}|scope={safe_scope}|prov={provider_name.strip().lower()}|"
            f"mock={int(is_mock)}|ts={int(time_sensitive)}|"
            f"max={max_results}|dom={norm_domains}|q={norm_query}"
        )

    def get(self, key: str) -> tuple[SearchProviderResponse, datetime] | None:
        if not self.enabled:
            with self._lock:
                self._misses += 1
            return None

        now_mono = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            if now_mono >= entry.expires_at_mono:
                self._entries.pop(key, None)
                self._expirations += 1
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return (
                _clone_response_with_cache_meta(
                    entry.response,
                    retrieved_at=entry.retrieved_at,
                    cache_hit=True,
                ),
                entry.retrieved_at,
            )

    def put(
        self,
        key: str,
        response: SearchProviderResponse,
        *,
        time_sensitive: bool = False,
        retrieved_at: datetime | None = None,
    ) -> bool:
        if not self.enabled:
            return False
        # Never cache failed, timed-out, rate-limited, or unavailable responses
        if response.status != "ok":
            return False
        # Mock misses include an informational error_message; do not pollute cache with them
        if response.is_mock and response.error_message:
            return False

        eff_ttl = (
            min(self.ttl_seconds, self.time_sensitive_ttl_seconds)
            if time_sensitive
            else self.ttl_seconds
        )
        if eff_ttl <= 0:
            return False

        ts = retrieved_at or datetime.now(timezone.utc)
        snapshot = _clone_response_with_cache_meta(
            response, retrieved_at=ts, cache_hit=False
        )
        expires_mono = self._clock() + eff_ttl

        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = _CacheEntry(
                response=snapshot,
                retrieved_at=ts,
                expires_at_mono=expires_mono,
                time_sensitive=time_sensitive,
            )
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1
        return True

    def invalidate(self, key: str) -> bool:
        with self._lock:
            return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict[str, int | bool]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "size": len(self._entries),
                "max_entries": self.max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "expirations": self._expirations,
                "coalesced_hits": self._coalesced_hits,
            }

    def get_or_execute(
        self,
        key: str,
        fetch_fn: Callable[[], SearchProviderResponse],
        *,
        time_sensitive: bool = False,
        wait_timeout_seconds: float = 15.0,
    ) -> CacheLookupResult:
        """
        Return cached public retrieval or coalesce concurrent duplicate in-flight requests
        so at most one leader executes `fetch_fn` per cache key.
        """
        cached = self.get(key)
        if cached is not None:
            resp, orig_ts = cached
            return CacheLookupResult(
                response=resp,
                retrieved_at=orig_ts,
                cache_hit=True,
                coalesced=False,
                external_request_executed=False,
            )

        with self._inflight_lock:
            slot = self._inflight.get(key)
            is_leader = slot is None
            if is_leader:
                slot = _InFlightSlot()
                self._inflight[key] = slot

        if not is_leader and slot is not None:
            finished = slot.event.wait(timeout=wait_timeout_seconds)
            if finished and slot.error is None and slot.response is not None:
                with self._lock:
                    self._coalesced_hits += 1
                return CacheLookupResult(
                    response=_clone_response_with_cache_meta(
                        slot.response,
                        retrieved_at=slot.retrieved_at,
                        cache_hit=True,
                    ),
                    retrieved_at=slot.retrieved_at,
                    cache_hit=True,
                    coalesced=True,
                    external_request_executed=False,
                )
            # If the leader timed out or failed, allow caller to handle fallback safely
            if slot.error is not None:
                raise slot.error

        assert slot is not None
        try:
            resp = fetch_fn()
            now_utc = datetime.now(timezone.utc)
            self.put(
                key,
                resp,
                time_sensitive=time_sensitive,
                retrieved_at=now_utc,
            )
            slot.response = resp
            slot.retrieved_at = now_utc
            return CacheLookupResult(
                response=_clone_response_with_cache_meta(
                    resp,
                    retrieved_at=now_utc,
                    cache_hit=False,
                ),
                retrieved_at=now_utc,
                cache_hit=False,
                coalesced=False,
                external_request_executed=True,
            )
        except BaseException as exc:
            slot.error = exc
            raise
        finally:
            with self._inflight_lock:
                if self._inflight.get(key) is slot:
                    self._inflight.pop(key, None)
                slot.event.set()
