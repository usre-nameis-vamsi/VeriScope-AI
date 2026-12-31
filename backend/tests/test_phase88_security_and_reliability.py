"""Phase 8.8 reliability, security, privacy, rate-limiting, and regression tests."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from backend.app.core.config import BackendSettings
from backend.app.core.rate_limit import BoundedRateLimiter, RateLimitExceededError
from backend.app.db.database import DatabaseManager
from backend.app.db.models import AnalysisHistory
from backend.app.main import create_app
from backend.app.services.evidence.claim_extractor import ExtractedClaimDraft
from backend.app.services.evidence.evidence_analyzer import EvidenceAnalyzer
from backend.app.services.evidence.evidence_normalizer import NormalizedEvidence
from backend.app.services.evidence.evidence_retriever import EvidenceRetriever
from backend.app.services.evidence.retrieval_cache import BoundedRetrievalCache
from backend.app.services.evidence.search_provider import (
    RawSearchResult,
    SearchProvider,
    SearchProviderResponse,
    TavilySearchProvider,
)
from backend.tests.test_db_and_history import _migrate_sqlite_db

TEST_JWT_SECRET = "phase88-unit-test-hmac-signing-value-2026-abcd1234"


def _make_evidence(
    *,
    eid: str = "ev-1",
    claim_id: str = "c-1",
    title: str,
    domain: str,
    excerpt: str,
    publication_date: str | None = "2025-12-01",
    source_tier: str = "primary_official",
) -> NormalizedEvidence:
    return NormalizedEvidence(
        evidence_id=eid,
        claim_id=claim_id,
        title=title,
        publisher_domain=domain,
        normalized_domain=domain,
        publisher=domain,
        url=f"https://{domain}/report/{eid}",
        excerpt=excerpt,
        publication_date=publication_date,
        author="Official Desk",
        retrieved_at=datetime.now(timezone.utc),
        relevance_score=0.92,
        rank_score=0.95,
        source_tier=source_tier,  # type: ignore[arg-type]
        official_status="official_government" if source_tier == "primary_official" else "non_official",
        source_quality_level="high" if source_tier == "primary_official" else "moderate",
        source_quality_rationale="Test fixture source.",
        metadata_completeness="complete",
        is_syndicated_duplicate=False,
        independence_note=None,
        is_mock=False,
    )


def _run_zero_claim(
    claim_text: str,
    evidences: list[NormalizedEvidence],
):
    analyzer = EvidenceAnalyzer()
    draft = ExtractedClaimDraft(
        claim_id="c-1",
        claim_index=0,
        original_text=claim_text,
        cleaned_claim=claim_text,
        search_query=claim_text,
    )
    return analyzer.assess_claim(
        draft,
        evidences,
        provider_status="ok",
        provider_name="tavily",
        is_mock=False,
        reference_year=2026,
    )


# ---------------------------------------------------------------------------
# Part A: Zero-quantity & elimination claim reasoning
# ---------------------------------------------------------------------------


def test_zero_national_debt_contradicted_by_positive_official_debt() -> None:
    res = _run_zero_claim(
        "The United States has zero national debt.",
        [
            _make_evidence(
                eid="treasury-1",
                title="Debt to the Penny | U.S. Treasury Fiscal Data",
                domain="fiscaldata.treasury.gov",
                excerpt=(
                    "As of December 2025, total U.S. national debt stood at "
                    "$36 trillion, up from the prior fiscal year."
                ),
                publication_date="2025-12-15",
            )
        ],
    )
    assert res.verdict == "CONTRADICTED"
    assert res.contradicting_evidence
    assert "36" in res.contradicting_evidence[0].classification_reason


def test_zero_debt_respects_year_metric_projection_and_foreign_scope() -> None:
    # 1) Historical 1990 snippet must NOT trigger a contradiction for current-state zero claim
    hist_res = _run_zero_claim(
        "The United States currently has zero national debt.",
        [
            _make_evidence(
                eid="hist-1",
                title="Historical Treasury Archive 1990",
                domain="treasury.gov",
                excerpt="In 1990, the U.S. federal debt was roughly $3.2 trillion.",
                publication_date="1995-01-01",
            )
        ],
    )
    assert hist_res.verdict != "CONTRADICTED"

    # 2) Household debt must NOT be confused with national debt
    household_res = _run_zero_claim(
        "The United States has zero national debt.",
        [
            _make_evidence(
                eid="hh-1",
                title="Federal Reserve Household Credit Report",
                domain="federalreserve.gov",
                excerpt="Total U.S. household debt reached $18 trillion in 2025.",
                publication_date="2025-11-01",
            )
        ],
    )
    assert household_res.verdict != "CONTRADICTED"

    # 3) Future projection ("projected to reach") must NOT contradict current zero claim
    proj_res = _run_zero_claim(
        "Country X has zero public debt.",
        [
            _make_evidence(
                eid="proj-1",
                title="IMF Outlook",
                domain="imf.org",
                excerpt="Public debt is projected to reach $50 billion by 2032.",
                publication_date="2025-10-01",
            )
        ],
    )
    assert proj_res.verdict != "CONTRADICTED"

    # 4) Foreign sovereign country debt must NOT contradict United States claim
    foreign_res = _run_zero_claim(
        "The United States has zero national debt.",
        [
            _make_evidence(
                eid="jp-1",
                title="Japan Ministry of Finance",
                domain="mof.go.jp",
                excerpt="Japan national debt reached $9 trillion in 2025.",
                publication_date="2025-11-20",
            )
        ],
    )
    assert foreign_res.verdict != "CONTRADICTED"


def test_non_numeric_elimination_not_falsely_flagged_and_company_loans_contradicted() -> None:
    # Non-numeric historical abolition should never falsely match a random money/figure
    abolish_res = _run_zero_claim(
        "The country eliminated slavery in 1865.",
        [
            _make_evidence(
                eid="hist-2",
                title="Economic History Overview",
                domain="archives.gov",
                excerpt="Federal expenditures exceeded $1.2 billion during reconstruction in 2024 review.",
                publication_date="2024-06-01",
            )
        ],
    )
    assert abolish_res.verdict != "CONTRADICTED"

    # Corporate zero-debt / loan repayment claim contradicted by positive outstanding debt
    loan_res = _run_zero_claim(
        "Acme Corp has fully repaid its outstanding loans.",
        [
            _make_evidence(
                eid="sec-1",
                title="Acme Corp Form 10-K",
                domain="sec.gov",
                excerpt="Acme Corp reported $2.4 billion in outstanding loans as of Q4 2025.",
                publication_date="2026-02-01",
            )
        ],
    )
    assert loan_res.verdict == "CONTRADICTED"


# ---------------------------------------------------------------------------
# Part B / D / E: Persistence policy, rate limiting, OAuth & body caps
# ---------------------------------------------------------------------------


def test_anonymous_prediction_persistence_disabled_in_production_and_user_isolation(tmp_path: Path) -> None:
    db_file = tmp_path / "phase88_prod_policy.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        environment="production",
        database_url=db_url,
        jwt_secret_key=TEST_JWT_SECRET,
        jwt_secret_configured=True,
        cors_origins=["http://localhost:8080"],
        trusted_hosts=["testserver", "localhost"],
    )
    app = create_app(settings)
    with TestClient(app) as client:
        assert settings.persist_anonymous_predictions is False

        anon_res = client.post(
            "/api/v1/predict",
            json={"statement": "Officials released quarterly inflation statistics yesterday."},
        )
        assert anon_res.status_code == 200
        assert anon_res.json()["persisted"] is False
        assert anon_res.json()["analysis_id"] is None

        batch_res = client.post(
            "/api/v1/predict/batch",
            json={
                "statements": [
                    "Central bank released monetary policy minutes today.",
                    "National unemployment fell by 0.2 percent in Q3.",
                ]
            },
        )
        assert batch_res.status_code == 200
        assert batch_res.json()["persisted_count"] == 0

        # DB remains completely untouched for anonymous traffic
        mgr = DatabaseManager(db_url)
        session = mgr.get_session()
        try:
            count = session.scalar(select(func.count(AnalysisHistory.id)))
            assert count == 0
        finally:
            session.close()
            mgr.dispose()

        # Register two users and confirm authenticated persistence + strict ownership isolation
        u1 = client.post(
            "/api/v1/auth/register",
            json={"full_name": "User One", "email": "u1@example.com", "password": "StrongPassword123"},
        ).json()
        u2 = client.post(
            "/api/v1/auth/register",
            json={"full_name": "User Two", "email": "u2@example.com", "password": "StrongPassword123"},
        ).json()

        auth_pred = client.post(
            "/api/v1/predict",
            headers={"Authorization": f"Bearer {u1['access_token']}"},
            json={"statement": "Congress approved the bipartisan infrastructure bill."},
        )
        assert auth_pred.status_code == 200
        assert auth_pred.json()["persisted"] is True
        aid = auth_pred.json()["analysis_id"]
        assert aid is not None

        # User 2 cannot fetch User 1's analysis record
        cross = client.get(
            f"/api/v1/history/{aid}",
            headers={"Authorization": f"Bearer {u2['access_token']}"},
        )
        assert cross.status_code == 404


def test_rate_limiter_trusted_proxy_and_http_429_headers(tmp_path: Path) -> None:
    # Bounded limiter enforces sliding window and LRU eviction of oldest keys
    limiter = BoundedRateLimiter(max_requests=2, window_seconds=60, max_keys=64, bucket="login")
    limiter.check("ip:1.1.1.1")
    limiter.check("ip:1.1.1.1")
    with pytest.raises(RateLimitExceededError) as exc_info:
        limiter.check("ip:1.1.1.1")
    assert exc_info.value.retry_after_seconds >= 1

    db_file = tmp_path / "phase88_ratelimit.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        environment="development",
        database_url=db_url,
        jwt_secret_key=TEST_JWT_SECRET,
        jwt_secret_configured=True,
        rate_limit_enabled=True,
        rate_limit_login_max=2,
        rate_limit_general_max=50,
        rate_limit_ml_batch_max=1,
        rate_limit_fact_check_batch_max=1,
        trusted_hosts=["testserver"],
        trusted_proxy_ips=["127.0.0.1"],
    )
    app = create_app(settings)
    with TestClient(app) as client:
        # Untrusted X-Forwarded-For from TestClient ("testclient") must not spoof identity
        for _ in range(2):
            r = client.post(
                "/api/v1/auth/login",
                headers={"X-Forwarded-For": f"10.0.0.{_ + 1}"},
                json={"email": "missing@example.com", "password": "Password123"},
            )
            assert r.status_code == 401

        blocked = client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "203.0.113.99"},
            json={"email": "missing@example.com", "password": "Password123"},
        )
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers
        assert int(blocked.headers["Retry-After"]) >= 1
        assert blocked.json()["error"]["code"] == "HTTP_429"

        # Batch rate limit enforcement
        r_batch_1 = client.post("/api/v1/predict/batch", json={"statements": ["Test claim one."]})
        assert r_batch_1.status_code == 200
        r_batch_2 = client.post("/api/v1/predict/batch", json={"statements": ["Test claim two."]})
        assert r_batch_2.status_code == 429
        assert "Retry-After" in r_batch_2.headers

        # Request payload body limit returns 413 cleanly
        oversized = "x" * (settings.max_request_body_bytes + 128)
        r_413 = client.post("/api/v1/predict", content=oversized, headers={"Content-Type": "application/json"})
        assert r_413.status_code == 413

        # TrustedHostMiddleware blocks unrecognized Host headers
        bad_host = client.get("/api/v1/health", headers={"Host": "evil.attacker.example"})
        assert bad_host.status_code == 400


def test_google_oauth_code_flow_rejects_mismatched_redirect_uri(tmp_path: Path) -> None:
    db_file = tmp_path / "phase88_oauth.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        environment="development",
        database_url=db_url,
        jwt_secret_key=TEST_JWT_SECRET,
        jwt_secret_configured=True,
        google_client_id="1234567890-abc.apps.googleusercontent.com",
        google_client_secret="test-google-client-secret",
        google_redirect_uri="http://localhost:8080/auth/google/callback",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        res = client.post(
            "/api/v1/auth/google",
            json={
                "code": "mock-auth-code-123456",
                "redirect_uri": "https://evil.example/steal-token",
            },
        )
        assert res.status_code == 422
        assert "redirect_uri" in res.json()["error"]["message"]


# ---------------------------------------------------------------------------
# Part D: Retrieval cache privacy, global provider minute budget & 2MB cap
# ---------------------------------------------------------------------------


class _CountingProvider(SearchProvider):
    name = "counting"
    is_mock = False

    def __init__(self, fail_next: bool = False) -> None:
        self.calls = 0
        self.fail_next = fail_next

    def search(self, query: str, *, max_results: int = 5, include_domains=None) -> SearchProviderResponse:
        self.calls += 1
        if self.fail_next:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="error",
                error_message="Simulated upstream timeout",
                results=[],
            )
        return SearchProviderResponse(
            provider_name=self.name,
            is_mock=False,
            status="ok",
            results=[
                RawSearchResult(
                    title="Official NASA Solar System Overview",
                    url=f"https://science.nasa.gov/earth-{self.calls}",
                    snippet="Earth revolves around the Sun once every 365.25 days.",
                    published_date="2025-05-01",
                    score=0.95,
                )
            ],
        )


def test_retrieval_cache_user_isolation_and_global_minute_budget() -> None:
    cache = BoundedRetrievalCache(enabled=True, ttl_seconds=300.0, max_entries=32)
    provider = _CountingProvider()
    retriever = EvidenceRetriever(
        provider=provider,
        cache=cache,
        provider_max_concurrent=2,
        provider_minute_budget=2,
    )
    claim = ExtractedClaimDraft(
        claim_id="c1",
        claim_index=0,
        original_text="Private draft claim about Acme merger.",
        cleaned_claim="Private draft claim about Acme merger.",
        search_query="Private draft claim Acme merger",
    )

    # Distinct authenticated user scopes MUST NOT share cache entries
    b1 = retriever.retrieve_for_claims([claim], cache_scope="user:user-alpha")[0]
    b2 = retriever.retrieve_for_claims([claim], cache_scope="user:user-beta")[0]
    assert provider.calls == 2
    assert b1.cache_misses == 1
    assert b2.cache_misses == 1

    # Third external call within minute budget=2 hits global quota cap cleanly without crashing
    claim_2 = ExtractedClaimDraft(
        claim_id="c2",
        claim_index=1,
        original_text="Another external query over quota.",
        cleaned_claim="Another external query over quota.",
        search_query="Another external query over quota",
    )
    b3 = retriever.retrieve_for_claims([claim_2], cache_scope="user:user-gamma")[0]
    assert b3.provider_status == "rate_limited"
    assert provider.calls == 2  # external provider was NOT invoked beyond budget


def test_provider_failures_not_cached_and_tavily_rejects_oversized_response() -> None:
    cache = BoundedRetrievalCache(enabled=True, ttl_seconds=300.0, max_entries=32)
    provider = _CountingProvider(fail_next=True)
    retriever = EvidenceRetriever(provider=provider, cache=cache)
    claim = ExtractedClaimDraft(
        claim_id="c1",
        claim_index=0,
        original_text="Transient network failure test claim.",
        cleaned_claim="Transient network failure test claim.",
        search_query="Transient network failure test claim",
    )
    failed = retriever.retrieve_for_claims([claim], cache_scope="user:user-1")[0]
    assert failed.provider_status == "error"

    provider.fail_next = False
    recovered = retriever.retrieve_for_claims([claim], cache_scope="user:user-1")[0]
    assert recovered.provider_status == "ok"
    assert provider.calls == 2

    # 2 MB upstream response cap in TavilySearchProvider
    class _HugeResp:
        status_code = 200
        content = b"a" * (2 * 1024 * 1024 + 5)

        def json(self):
            return {"results": []}

    tavily = TavilySearchProvider(api_key="test-key-never-logged")
    with patch("backend.app.services.evidence.search_provider.requests.post", return_value=_HugeResp()):
        resp = tavily.search("test query")
    assert resp.status == "error"
    assert "size limit" in (resp.error_message or "").lower()


def test_chunked_oversized_body_without_content_length_rejected_with_413(tmp_path: Path) -> None:
    db_file = tmp_path / "phase90_chunked.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        environment="development",
        database_url=db_url,
        jwt_secret_key=TEST_JWT_SECRET,
        jwt_secret_configured=True,
        max_request_body_bytes=1024,
    )
    app = create_app(settings)

    def _chunk_stream():
        yield b'{"statement": "'
        for _ in range(16):
            yield b"a" * 100
        yield b'"}'

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/predict",
            content=_chunk_stream(),
            headers={"Content-Type": "application/json"},
        )
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_provider_budget_counts_and_blocks_http_retries_plus_rate_limiter_eviction() -> None:
    # 1) Retries inside TavilySearchProvider consume multiple global budget slots
    class _Retry503Then200:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                class _R503:
                    status_code = 503
                    headers = {}
                    content = b""

                    def close(self):
                        return None

                return _R503()

            class _R200:
                status_code = 200
                headers = {}
                content = b'{"results": []}'

                def json(self):
                    return {"results": []}

            return _R200()

    # With budget=2, initial attempt + 1 retry both succeed and record provider_requests_used=2
    fake_post = _Retry503Then200()
    retriever = EvidenceRetriever(
        provider=TavilySearchProvider(api_key="test-key-never-logged"),
        cache=BoundedRetrievalCache(enabled=False),
        provider_minute_budget=2,
    )
    claim = ExtractedClaimDraft(
        claim_id="c-retry",
        claim_index=0,
        original_text="Ordinary non-domain claim retry test.",
        cleaned_claim="Ordinary non-domain claim retry test.",
        search_query="Ordinary non-domain claim retry test",
    )
    with patch("backend.app.services.evidence.search_provider.requests.post", side_effect=fake_post):
        bundle = retriever.retrieve_for_claims([claim], cache_scope="req:r1")[0]
    assert fake_post.calls == 2
    assert bundle.provider_requests_used == 2
    assert bundle.provider_status == "ok"

    # With budget=1, initial attempt returns 503 and retry MUST NOT execute a 2nd HTTP request
    fake_post_blocked = _Retry503Then200()
    retriever_strict = EvidenceRetriever(
        provider=TavilySearchProvider(api_key="test-key-never-logged"),
        cache=BoundedRetrievalCache(enabled=False),
        provider_minute_budget=1,
    )
    with patch("backend.app.services.evidence.search_provider.requests.post", side_effect=fake_post_blocked):
        blocked_bundle = retriever_strict.retrieve_for_claims([claim], cache_scope="req:r2")[0]
    assert fake_post_blocked.calls == 1
    assert blocked_bundle.provider_status == "rate_limited"

    # 2) Rate limiter bounds memory strictly at max_keys (clamped >= 64) via LRU eviction
    limiter = BoundedRateLimiter(max_requests=5, window_seconds=60, max_keys=64, bucket="evict")
    for idx in range(200):
        limiter.check(f"ip:10.0.0.{idx}")
    assert len(limiter._hits) == 64

    # 3) Managed PostgreSQL TLS query parameter passes cleanly through DatabaseManager URL builder
    tls_mgr = DatabaseManager("postgresql+psycopg://appuser:pass@pg.example.com:5432/veriscope_db?sslmode=require")
    assert tls_mgr.is_configured
    assert "sslmode=require" in str(tls_mgr.engine.url)
    tls_mgr.dispose()
