"""Phase 8.6 performance, caching, deduplication, resilience, and DB index tests."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import requests
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from backend.app.core.config import BackendSettings
from backend.app.main import create_app
from backend.app.services.evidence.retrieval_cache import BoundedRetrievalCache
from backend.app.services.evidence.fact_check_service import FactCheckService
from backend.app.services.evidence.search_provider import (
    RawSearchResult,
    SearchProvider,
    SearchProviderResponse,
    TavilySearchProvider,
)
from backend.tests.test_db_and_history import _migrate_sqlite_db


def test_retrieval_cache_expiration_lru_eviction_isolation_and_disabled() -> None:
    now = [100.0]
    cache = BoundedRetrievalCache(
        enabled=True,
        ttl_seconds=300.0,
        time_sensitive_ttl_seconds=30.0,
        max_entries=2,
        clock=lambda: now[0],
    )

    ok_resp = SearchProviderResponse(
        provider_name="tavily",
        is_mock=False,
        status="ok",
        results=[
            RawSearchResult(
                title="NASA Earth",
                url="https://science.nasa.gov/earth/",
                snippet="Earth revolves around the Sun.",
                published_date="2024-01-01",
                score=0.95,
            )
        ],
    )
    k1 = BoundedRetrievalCache.build_key(
        provider_name="tavily", query="earth sun", max_results=5, include_domains=["nasa.gov"]
    )
    k2 = BoundedRetrievalCache.build_key(
        provider_name="tavily", query="mars moons", max_results=5, include_domains=["nasa.gov"]
    )
    k3 = BoundedRetrievalCache.build_key(
        provider_name="tavily", query="pacific ocean", max_results=5, include_domains=["noaa.gov"]
    )

    assert cache.put(k1, ok_resp, time_sensitive=False) is True
    assert cache.put(k2, ok_resp, time_sensitive=True) is True

    # Time-sensitive entry expires at +30s while general entry stays alive at +35s
    now[0] = 135.0
    assert cache.get(k2) is None
    hit1 = cache.get(k1)
    assert hit1 is not None
    resp1, orig_ts1 = hit1
    assert resp1.results[0].raw_metadata.get("_cache_hit") is True
    assert resp1.results[0].raw_metadata.get("_retrieved_at") == orig_ts1

    # Failed / rate-limited / timeout responses are never cached
    for bad_status in ("error", "timeout", "rate_limited", "unavailable"):
        bad_resp = SearchProviderResponse(
            provider_name="tavily",
            is_mock=False,
            status=bad_status,  # type: ignore[arg-type]
            results=[],
            error_message="Transient failure",
        )
        assert cache.put("bad-key", bad_resp) is False

    # Re-insert k2 and then insert k3 -> exceeds max_entries=2 -> evicts oldest LRU
    assert cache.put(k2, ok_resp, time_sensitive=False) is True
    assert cache.get(k1) is not None  # touch k1 so k2 becomes LRU
    assert cache.put(k3, ok_resp, time_sensitive=False) is True
    assert cache.get(k2) is None  # k2 evicted
    assert cache.get(k1) is not None
    assert cache.get(k3) is not None
    stats = cache.stats()
    assert stats["evictions"] >= 1
    assert stats["expirations"] >= 1

    # Disabled mode never caches or returns hits
    disabled = BoundedRetrievalCache(enabled=False, ttl_seconds=300.0, max_entries=10)
    assert disabled.put(k1, ok_resp) is False
    assert disabled.get(k1) is None


def test_single_flight_dedup_concurrent_requests_and_timestamp_preservation() -> None:
    call_counter = 0
    counter_lock = threading.Lock()

    class CountingDelayedProvider(SearchProvider):
        name = "tavily"
        is_mock = False

        def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
            nonlocal call_counter
            time.sleep(0.06)
            with counter_lock:
                call_counter += 1
            return SearchProviderResponse(
                provider_name="tavily",
                is_mock=False,
                status="ok",
                results=[
                    RawSearchResult(
                        title="Official Orbit Facts",
                        url="https://science.nasa.gov/earth/",
                        snippet="The Earth revolves around the Sun once every year.",
                        published_date="2024-02-01",
                        score=0.95,
                    )
                ],
            )

        def search_domains(
            self,
            query: str,
            *,
            include_domains: list[str],
            max_results: int = 5,
        ) -> SearchProviderResponse:
            return self.search(query, max_results=max_results)

    provider = CountingDelayedProvider()
    settings = BackendSettings(
        environment="development",
        database_url=None,
        evidence_cache_enabled=True,
        evidence_cache_ttl_seconds=120.0,
        evidence_cache_max_entries=64,
        evidence_rate_limit_per_minute=200,
    )
    svc = FactCheckService(settings, provider=provider, resolve_dns=False)

    # 5 concurrent threads submit the exact same claim -> single-flight coalescing avoids 5x provider calls
    def _run_once(idx: int):
        return svc.analyze(
            text="The Earth revolves around the Sun.",
            client_key=f"test:conc:{idx}",
            include_ml_comparison=False,
        )

    with ThreadPoolExecutor(max_workers=5) as pool:
        reports = list(pool.map(_run_once, range(5)))

    assert all(r.overall_verdict == "SUPPORTED" for r in reports)
    # Stage 1 targeted + Stage 2 general = at most 2 external calls total across all 5 concurrent callers!
    assert call_counter == 2

    # Second sequential repeat hits cache with zero external calls and preserves original retrieved_at
    t0 = time.perf_counter()
    rep_cached = svc.analyze(
        text="The Earth revolves around the Sun.",
        client_key="test:conc:repeat",
        include_ml_comparison=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert call_counter == 2
    assert rep_cached.coverage is not None
    assert rep_cached.coverage.provider_requests_used == 0
    assert elapsed_ms < 50.0
    cached_ev = rep_cached.claims[0].supporting_evidence[0]
    assert cached_ev.source_metadata.get("cache_hit") is True
    assert cached_ev.retrieved_at == reports[0].claims[0].supporting_evidence[0].retrieved_at

    # Different negation/qualifier is NEVER conflated under cache keys
    rep_neg = svc.analyze(
        text="The Earth does not revolve around the Sun.",
        client_key="test:conc:neg",
        include_ml_comparison=False,
    )
    assert rep_neg.overall_verdict == "CONTRADICTED"
    svc.close()


def test_batch_ordering_failure_isolation_and_bounded_transient_retry() -> None:
    class MixedOutcomeProvider(SearchProvider):
        name = "tavily"
        is_mock = False

        def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
            if "explode" in query.lower():
                raise RuntimeError("Unexpected provider boom")
            return SearchProviderResponse(
                provider_name="tavily",
                is_mock=False,
                status="ok",
                results=[
                    RawSearchResult(
                        title="Verified Reference",
                        url="https://science.nasa.gov/earth/",
                        snippet="The Earth revolves around the Sun once every year.",
                        published_date="2024-02-01",
                        score=0.95,
                    )
                ],
            )

    settings = BackendSettings(
        environment="development",
        database_url=None,
        evidence_batch_max_concurrency=3,
        evidence_rate_limit_per_minute=100,
    )
    svc = FactCheckService(settings, provider=MixedOutcomeProvider(), resolve_dns=False)
    batch = svc.analyze_batch(
        items=[
            "The Earth revolves around the Sun.",
            "Trigger explode failure item.",
            "   ",
            "The Earth revolves around the Sun.",
        ],
        client_key="test:batch-p86",
        include_ml_comparison=False,
    )
    assert [it.index for it in batch.items] == [0, 1, 2, 3]
    assert batch.items[0].status == "completed"
    assert batch.items[1].status == "failed"
    assert batch.items[2].status == "invalid_input"
    assert batch.items[3].status == "completed"
    assert batch.completed_count == 2
    assert batch.failed_count == 1
    assert batch.invalid_count == 1

    # Bounded 429 retry respects short Retry-After and stops at 1 retry; does not retry 400
    tav = TavilySearchProvider("dummy-key", timeout_seconds=2.0)
    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0.02"})
    resp_200 = MagicMock(status_code=200, headers={})
    resp_200.json.return_value = {"results": []}
    tav._session.request = MagicMock(side_effect=[resp_429, resp_200])  # type: ignore[method-assign]
    retried = tav.search("test query")
    assert retried.status == "ok"
    assert tav._session.request.call_count == 2

    resp_400 = MagicMock(status_code=400, headers={})
    tav._session.request = MagicMock(return_value=resp_400)  # type: ignore[method-assign]
    non_retried = tav.search("bad query")
    assert non_retried.status == "error"
    assert tav._session.request.call_count == 1
    tav.close()


def test_phase86_db_composite_indexes_and_paginated_history_ownership(tmp_path: Path) -> None:
    db_file = tmp_path / "phase86_db.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        environment="development",
        database_url=db_url,
        jwt_secret_key="test-only-veriscope-jwt-secret-key-minimum-32-chars",
        jwt_secret_configured=True,
        evidence_search_provider="mock",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        insp = inspect(app.state.db_manager.engine)
        ah_idx = {ix["name"] for ix in insp.get_indexes("analysis_history")}
        fc_idx = {ix["name"] for ix in insp.get_indexes("fact_check_reports")}
        assert "ix_analysis_history_user_created_id" in ah_idx
        assert "ix_analysis_history_user_type_created" in ah_idx
        assert "ix_fact_check_reports_user_created_id" in fc_idx
        assert "ix_fact_check_reports_user_type_created" in fc_idx

        reg_a = client.post(
            "/api/v1/auth/register",
            json={"full_name": "Perf User A", "email": "perfa@example.com", "password": "StrongPassword123"},
        )
        hdr_a = {"Authorization": f"Bearer {reg_a.json()['access_token']}"}
        reg_b = client.post(
            "/api/v1/auth/register",
            json={"full_name": "Perf User B", "email": "perfb@example.com", "password": "StrongPassword123"},
        )
        hdr_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}

        for idx in range(5):
            r = client.post(
                "/api/v1/fact-check/analyze",
                headers=hdr_a,
                json={"text": f"The Earth is flat claim #{idx}.", "include_ml_comparison": False},
            )
            assert r.status_code == 200

        page1 = client.get("/api/v1/fact-check/history?page=1&page_size=2", headers=hdr_a)
        assert page1.status_code == 200
        body1 = page1.json()
        assert body1["total"] == 5
        assert len(body1["items"]) == 2
        assert all(item["claim_count"] >= 1 for item in body1["items"])
        assert all(item["user_id"] == reg_a.json()["user"]["id"] for item in body1["items"])

        other = client.get("/api/v1/fact-check/history?page=1&page_size=20", headers=hdr_b)
        assert other.status_code == 200
        assert other.json()["total"] == 0
