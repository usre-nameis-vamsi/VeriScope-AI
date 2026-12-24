"""Phase 6 tests for claim extraction, search providers, SSRF guard, analyzer, and user-scoped DB reports."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import requests
from fastapi.testclient import TestClient

from backend.app.core.config import BackendSettings
from backend.app.main import create_app
from backend.app.services.evidence.claim_extractor import HeuristicClaimExtractor
from backend.app.services.evidence.evidence_analyzer import EvidenceAnalyzer
from backend.app.services.evidence.evidence_normalizer import EvidenceNormalizer
from backend.app.services.evidence.search_provider import (
    RawSearchResult,
    SearchProvider,
    SearchProviderResponse,
    TavilySearchProvider,
    create_search_provider,
    validate_external_url,
)
from backend.tests.test_db_and_history import _migrate_sqlite_db


@pytest.fixture
def fact_check_client(tmp_path: Path):
    db_file = tmp_path / "veriscope_fact_check.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        environment="development",
        database_url=db_url,
        evidence_search_provider="mock",
        evidence_rate_limit_per_minute=20,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


def _register_headers(client: TestClient, email: str) -> dict[str, str]:
    res = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": email.split("@")[0],
            "email": email,
            "password": "StrongPassword123",
        },
    )
    assert res.status_code == 201, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_claim_extraction_single_multiple_and_validation() -> None:
    extractor = HeuristicClaimExtractor(max_input_length=500)

    with pytest.raises(ValueError):
        extractor.extract("   ")

    with pytest.raises(ValueError):
        extractor.extract("x" * 501)

    single = extractor.extract("Breaking: Official data shows unemployment fell below 5 percent.")
    assert len(single) == 1
    assert "Breaking:" in single[0].original_text
    assert single[0].cleaned_claim.startswith("Official data")
    assert "unemployment" in single[0].search_query.lower()

    multi = extractor.extract(
        "U.S. unemployment fell below 5 percent in Q4. "
        "State education spending rose by 4.5 percent in 2025; "
        "Congress passed the infrastructure bill."
    )
    assert len(multi) == 3
    assert [c.claim_index for c in multi] == [0, 1, 2]
    assert "U.S." in multi[0].original_text
    assert "4.5" in multi[1].original_text


def test_url_ssrf_validation_and_normalization_dedup() -> None:
    for unsafe in [
        "http://127.0.0.1/admin",
        "http://localhost:8000/api",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.5/secret",
        "http://service.internal/data",
        "ftp://example.org/file",
        "https://user:pass@example.org/private",
    ]:
        ok, _, _ = validate_external_url(unsafe, resolve_dns=False)
        assert ok is False, f"Expected SSRF/invalid URL to be rejected: {unsafe}"

    ok, clean_url, domain = validate_external_url(
        "https://www.reuters.com/world/article-123?utm_source=x",
        resolve_dns=False,
    )
    assert ok is True
    assert domain == "www.reuters.com"
    assert clean_url is not None

    normalizer = EvidenceNormalizer()
    raw = [
        RawSearchResult(
            title="<b>Source One</b>",
            url="https://reuters.com/article?utm_source=newsletter",
            snippet="<p>Confirmed official &amp; verified report.</p>",
            published_date="2025-02-01",
            score=0.70,
        ),
        RawSearchResult(
            title="Source One Higher Score",
            url="https://www.reuters.com/article/?utm_medium=social",
            snippet="Higher relevance duplicate",
            published_date=None,
            score=0.92,
        ),
        RawSearchResult(
            title="Localhost Injection",
            url="http://127.0.0.1:5432/leak",
            snippet="Bad SSRF target",
            score=0.99,
        ),
    ]
    normalized, stats = normalizer.normalize_results(
        claim_id="claim-1",
        raw_results=raw,
        provider_name="tavily",
        is_mock=False,
    )
    assert len(normalized) == 1
    assert normalized[0].title == "Source One Higher Score"
    assert normalized[0].publication_date is None
    assert normalized[0].source_metadata["metadata_status"] == "partial_or_unavailable"
    assert stats.duplicate_urls_removed == 1
    assert stats.invalid_urls_filtered == 1


def test_evidence_analyzer_classifications_and_verdicts() -> None:
    extractor = HeuristicClaimExtractor()
    analyzer = EvidenceAnalyzer()
    normalizer = EvidenceNormalizer()

    claim = extractor.extract("The Earth is flat.")[0]
    raw_contradicting = [
        RawSearchResult(
            title="NASA Geodesy",
            url="https://example.org/earth",
            snippet="Satellite data confirms the Earth is an oblate spheroid, contradicting false claims that Earth is flat.",
            published_date="2024-01-01",
            score=0.9,
        )
    ]
    norm, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw_contradicting,
        provider_name="mock",
        is_mock=True,
    )
    assessed = analyzer.assess_claim(
        claim, norm, provider_status="ok", provider_name="mock", is_mock=True
    )
    assert assessed.verdict == "CONTRADICTED"
    assert len(assessed.contradicting_evidence) == 1
    assert assessed.citations[0]["url"] == "https://example.org/earth"

    # Insufficient evidence when empty
    empty_assess = analyzer.assess_claim(
        claim, [], provider_status="ok", provider_name="mock", is_mock=True
    )
    assert empty_assess.verdict == "INSUFFICIENT_EVIDENCE"


def test_search_provider_timeout_rate_limit_and_missing_credentials() -> None:
    unavailable = create_search_provider(provider_mode="tavily", tavily_api_key=None)
    res_unavail = unavailable.search("test query")
    assert res_unavail.status == "unavailable"
    assert res_unavail.results == []

    tavily = TavilySearchProvider(api_key="dummy-key", timeout_seconds=2.0)
    with patch("backend.app.services.evidence.search_provider.requests.post") as mock_post:
        mock_post.side_effect = requests.Timeout("timed out")
        res_timeout = tavily.search("climate policy")
        assert res_timeout.status == "timeout"
        assert res_timeout.results == []

    with patch("backend.app.services.evidence.search_provider.requests.post") as mock_post:
        mock_post.return_value.status_code = 429
        res_rate = tavily.search("climate policy")
        assert res_rate.status == "rate_limited"
        assert res_rate.results == []


def test_fact_check_analyze_mixed_evidence_mock_and_ml_separation(
    fact_check_client: TestClient,
) -> None:
    # Anonymous analysis runs cleanly without persisting
    res_anon = fact_check_client.post(
        "/api/v1/fact-check/analyze",
        json={
            "text": "The state education budget increased by 4 percent this fiscal year.",
            "include_ml_comparison": True,
        },
    )
    assert res_anon.status_code == 200
    body = res_anon.json()
    assert body["persisted"] is False
    assert body["report_id"] is None
    assert body["provider_name"] == "mock"
    assert body["provider_is_mock"] is True
    assert body["overall_verdict"] == "MIXED_EVIDENCE"
    assert body["ml_linguistic_assessment"] is not None
    assert "separate" in body["ml_linguistic_assessment"]["separation_notice"].lower()
    claim = body["claims"][0]
    assert len(claim["supporting_evidence"]) == 1
    assert len(claim["contradicting_evidence"]) == 1


def test_fact_check_persistence_ownership_and_cross_user_isolation(
    fact_check_client: TestClient,
) -> None:
    headers_a = _register_headers(fact_check_client, "fc_alpha@example.com")
    headers_b = _register_headers(fact_check_client, "fc_beta@example.com")

    # Missing auth on history returns 401
    assert fact_check_client.get("/api/v1/fact-check/history").status_code == 401

    res_a = fact_check_client.post(
        "/api/v1/fact-check/analyze",
        headers=headers_a,
        json={"text": "Unemployment fell below 5 percent in Q4.", "include_ml_comparison": False},
    )
    assert res_a.status_code == 200
    body_a = res_a.json()
    assert body_a["persisted"] is True
    assert body_a["overall_verdict"] == "SUPPORTED"
    report_id = body_a["report_id"]
    assert report_id is not None

    # User A lists and opens report
    hist_a = fact_check_client.get("/api/v1/fact-check/history", headers=headers_a)
    assert hist_a.status_code == 200
    assert hist_a.json()["total"] == 1

    detail_a = fact_check_client.get(
        f"/api/v1/fact-check/history/{report_id}", headers=headers_a
    )
    assert detail_a.status_code == 200
    assert detail_a.json()["report_id"] == report_id

    # User B sees 0 reports and receives 404 on User A's report GET/DELETE
    hist_b = fact_check_client.get("/api/v1/fact-check/history", headers=headers_b)
    assert hist_b.status_code == 200
    assert hist_b.json()["total"] == 0
    assert (
        fact_check_client.get(
            f"/api/v1/fact-check/history/{report_id}", headers=headers_b
        ).status_code
        == 404
    )
    assert (
        fact_check_client.delete(
            f"/api/v1/fact-check/history/{report_id}", headers=headers_b
        ).status_code
        == 404
    )

    # User A deletes their report cleanly
    del_a = fact_check_client.delete(
        f"/api/v1/fact-check/history/{report_id}", headers=headers_a
    )
    assert del_a.status_code == 200
    assert del_a.json()["deleted"] is True
    assert (
        fact_check_client.get(
            f"/api/v1/fact-check/history/{report_id}", headers=headers_a
        ).status_code
        == 404
    )


def test_fact_check_rate_limit_enforced(tmp_path: Path) -> None:
    db_url = _migrate_sqlite_db(tmp_path / "rate_limit.db")
    settings = BackendSettings(
        environment="development",
        database_url=db_url,
        evidence_search_provider="mock",
        evidence_rate_limit_per_minute=2,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        for _ in range(2):
            ok = client.post(
                "/api/v1/fact-check/analyze",
                json={"text": "No-evidence-fixture obscure claim.", "include_ml_comparison": False},
            )
            assert ok.status_code == 200
            assert ok.json()["overall_verdict"] == "INSUFFICIENT_EVIDENCE"

        blocked = client.post(
            "/api/v1/fact-check/analyze",
            json={"text": "Third call should trip rate limiter.", "include_ml_comparison": False},
        )
        assert blocked.status_code == 429


class _ErrorSearchProvider(SearchProvider):
    name = "broken"
    is_mock = False

    def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
        return SearchProviderResponse(
            provider_name=self.name,
            is_mock=False,
            status="error",
            results=[],
            error_message="Simulated upstream failure",
        )


def test_provider_failure_yields_insufficient_evidence_gracefully(tmp_path: Path) -> None:
    from backend.app.services.evidence.fact_check_service import FactCheckService

    settings = BackendSettings(environment="development", database_url=None)
    svc = FactCheckService(settings, provider=_ErrorSearchProvider(), resolve_dns=False)
    res = svc.analyze(text="Taxes increased last year.", client_key="test")
    assert res.overall_verdict == "INSUFFICIENT_EVIDENCE"
    assert res.provider_status == "error"


def test_domain_normalization_and_source_credibility_assessment() -> None:
    from backend.app.services.evidence.source_credibility import (
        assess_source_credibility,
        normalize_publisher_domain,
    )

    assert normalize_publisher_domain("www.nasa.gov") == "nasa.gov"
    assert normalize_publisher_domain("science.nasa.gov") == "nasa.gov"
    assert normalize_publisher_domain("www.isro.gov.in") == "isro.gov.in"
    assert normalize_publisher_domain("m.bbc.co.uk") == "bbc.co.uk"

    primary_cred = assess_source_credibility(
        raw_domain="www.isro.gov.in",
        url="https://www.isro.gov.in/Chandrayaan3_New.html",
        title="ISRO Chandrayaan-3 Mission Release",
        excerpt="Official mission overview confirming soft landing near lunar south pole.",
        publication_date=None,
        author=None,
        is_mock=False,
    )
    assert primary_cred.source_tier == "primary"
    assert primary_cred.official_status == "official_primary_record"
    assert primary_cred.author is None
    assert "publication date unavailable" in primary_cred.source_quality_rationale.lower()

    # Springer academic literature must NOT auto-receive primary status
    springer_cred = assess_source_credibility(
        raw_domain="link.springer.com",
        url="https://link.springer.com/article/10.1007/s12345-023",
        title="A Review of Pandemic Preparedness Responses",
        excerpt="Literature review examining international health policy responses.",
        publication_date="2023-05-10",
        author="Dr. A. Scholar",
        is_mock=False,
    )
    assert springer_cred.normalized_domain == "springer.com"
    assert springer_cred.source_tier == "secondary"
    assert springer_cred.official_status == "secondary_academic_literature"

    # Generic .edu news/overview page without original research/dataset stays secondary
    edu_news_cred = assess_source_credibility(
        raw_domain="news.harvard.edu",
        url="https://news.harvard.edu/gazette/story/2020/03/covid-overview",
        title="Faculty Commentary on Global Outbreaks",
        excerpt="Interview discussing historical public health milestones.",
        publication_date="2020-03-12",
        author=None,
        is_mock=False,
    )
    assert edu_news_cred.source_tier == "secondary"

    # Original research dataset / clinical trial qualifies as primary
    trial_cred = assess_source_credibility(
        raw_domain="nature.com",
        url="https://www.nature.com/articles/s41586-021-0001",
        title="Randomized Controlled Trial of Vaccine Efficacy",
        excerpt="We conducted a randomized controlled trial measuring primary dataset outcomes.",
        publication_date="2021-04-01",
        author="Research Consortium",
        is_mock=False,
    )
    assert trial_cred.source_tier == "primary"
    assert trial_cred.official_status == "original_research_or_dataset"

    secondary_cred = assess_source_credibility(
        raw_domain="www.reuters.com",
        url="https://www.reuters.com/science/moon-mission-2023",
        title="Reuters Space Report",
        excerpt="Wire report on lunar exploration milestones.",
        publication_date="2023-08-23",
        author="Jane Reporter",
        is_mock=False,
    )
    assert secondary_cred.source_tier == "secondary"
    assert secondary_cred.metadata_completeness == "complete"
    assert secondary_cred.author == "Jane Reporter"


def test_primary_source_ranking_for_space_claims_keeps_secondary_sources() -> None:
    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    claim = extractor.extract("Chandrayaan-3 achieved a soft landing near the Moon south pole.")[0]
    assert "ISRO" in claim.search_query

    raw = [
        RawSearchResult(
            title="Space Blog Summary on Lunar Landing",
            url="https://spaceblog.example.com/chandrayaan-news",
            snippet="Secondary commentary discussing Chandrayaan-3 lunar south pole landing.",
            published_date="2023-08-24",
            score=0.98,
        ),
        RawSearchResult(
            title="NASA Science Mission Reference: Chandrayaan-3",
            url="https://science.nasa.gov/mission/chandrayaan-3",
            snippet="NASA overview confirming Chandrayaan-3 lunar south pole landing.",
            published_date="2023-08-25",
            score=0.72,
        ),
        RawSearchResult(
            title="ISRO Official Chandrayaan-3 Release",
            url="https://www.isro.gov.in/Chandrayaan3.html",
            snippet="Official ISRO statement confirming Chandrayaan-3 soft landing near lunar south pole.",
            published_date="2023-08-23",
            score=0.75,
        ),
    ]
    ranked, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw,
        provider_name="tavily",
        is_mock=False,
        is_space_claim=True,
    )
    assert len(ranked) == 3
    assert ranked[0].source_tier == "primary"
    assert ranked[1].source_tier == "primary"
    assert ranked[2].source_tier == "secondary"


def test_same_publisher_and_syndicated_duplicates_never_counted_as_independent() -> None:
    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()
    claim = extractor.extract("Unemployment fell below 5 percent in the fourth quarter.")[0]

    # Four different URLs all from the exact same publisher
    raw_same_pub = [
        RawSearchResult(
            title=f"Quarterly Labor Market Dispatch Part {idx}",
            url=f"https://newsportal.example.com/labor-report-{idx}",
            snippet=f"Confirmed official data reported unemployment fell below 5 percent in fourth quarter dispatch #{idx} with payroll data.",
            published_date="2025-01-18",
            score=0.9 - idx * 0.05,
        )
        for idx in range(4)
    ]
    norm_same, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw_same_pub,
        provider_name="tavily",
        is_mock=False,
    )
    assessed = analyzer.assess_claim(
        claim, norm_same, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert assessed.total_source_count == 4
    assert assessed.unique_publisher_count == 1
    assert "single-publisher corroboration" in assessed.explanation.lower()
    assert "1 unique publisher" in assessed.evidence_coverage.lower()
    assert "4 independent" not in assessed.explanation.lower()

    # Cross-domain wire syndication with identical headline/body
    raw_syndicated = [
        RawSearchResult(
            title="Unemployment Fell Below 5 Percent in Fourth Quarter Labor Report",
            url="https://apnews.com/article/unemployment-q4",
            snippet="Official quarterly labor data confirmed unemployment fell below 5 percent in the fourth quarter.",
            published_date="2025-01-18",
            score=0.91,
        ),
        RawSearchResult(
            title="Unemployment Fell Below 5 Percent in Fourth Quarter Labor Report",
            url="https://localmirror.example.org/reprint/unemployment-q4",
            snippet="Official quarterly labor data confirmed unemployment fell below 5 percent in the fourth quarter.",
            published_date="2025-01-18",
            score=0.85,
        ),
    ]
    norm_syn, stats = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw_syndicated,
        provider_name="tavily",
        is_mock=False,
    )
    assert stats.syndicated_duplicates_flagged == 1
    assert sum(1 for item in norm_syn if item.is_syndicated_duplicate) == 1


def test_persisted_report_hydrates_credibility_and_unique_publishers(
    fact_check_client: TestClient,
) -> None:
    headers = _register_headers(fact_check_client, "cred_history@example.com")
    create_res = fact_check_client.post(
        "/api/v1/fact-check/analyze",
        headers=headers,
        json={
            "text": "The state education budget increased by 4 percent this fiscal year.",
            "include_ml_comparison": False,
        },
    )
    assert create_res.status_code == 200
    created = create_res.json()
    report_id = created["report_id"]
    assert created["claims"][0]["unique_publisher_count"] >= 1
    assert created["claims"][0]["total_source_count"] == 2
    assert len(created["claims"][0]["primary_sources"]) == 1
    assert len(created["claims"][0]["secondary_sources"]) == 1

    fetched = fact_check_client.get(
        f"/api/v1/fact-check/history/{report_id}", headers=headers
    )
    assert fetched.status_code == 200
    rehydrated = fetched.json()
    assert rehydrated["claims"][0]["total_source_count"] == 2
    assert len(rehydrated["claims"][0]["primary_sources"]) == 1
    assert len(rehydrated["claims"][0]["secondary_sources"]) == 1
    assert rehydrated["claims"][0]["primary_sources"][0]["source_quality_rationale"]


def test_who_covid_statement_and_negation_context_polarity() -> None:
    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()

    claim = extractor.extract(
        "The World Health Organization characterized COVID-19 as a pandemic on March 11, 2020."
    )[0]

    raw = [
        # Exact WHO excerpt required by Phase 6.2 — MUST be SUPPORTING, not CONTRADICTING
        RawSearchResult(
            title="WHO COVID-19 Pandemic Characterization Fact Check",
            url="https://www.who.int/news/item/11-03-2020-who-timeline",
            snippet=(
                "The statement is true: the World Health Organization officially characterized "
                "COVID-19 as a pandemic on March 11, 2020."
            ),
            published_date="2020-03-11",
            score=0.95,
        ),
        # Benign negation in unrelated background sentence & idiom must NOT trigger contradiction
        RawSearchResult(
            title="Global Health Timeline 2020",
            url="https://www.reuters.com/article/who-pandemic-2020",
            snippet=(
                "The World Health Organization officially declared COVID-19 a pandemic on March 11, 2020. "
                "Previously, officials had not only tracked clusters, there was no immediate travel ban."
            ),
            published_date="2020-03-11",
            score=0.88,
        ),
        # Question / hypothetical framing should be NEUTRAL, not CONTRADICTING
        RawSearchResult(
            title="Media Briefing Q&A",
            url="https://news.example.org/qa-pandemic",
            snippet="Did the World Health Organization characterize COVID-19 as a pandemic on March 11, 2020?",
            published_date="2020-03-12",
            score=0.60,
        ),
    ]

    norm, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw,
        provider_name="tavily",
        is_mock=False,
    )
    assessed = analyzer.assess_claim(
        claim, norm, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert assessed.verdict == "SUPPORTED"
    assert len(assessed.contradicting_evidence) == 0
    assert len(assessed.supporting_evidence) == 2
    assert len(assessed.neutral_evidence) == 1

    # Direct predicate negation or conflicting event year still classifies as CONTRADICTING
    raw_contradict = [
        RawSearchResult(
            title="Chronology Correction",
            url="https://archive.example.org/correction",
            snippet="The World Health Organization did not characterize COVID-19 as a pandemic on March 11, 2020.",
            published_date="2021-01-01",
            score=0.85,
        ),
        RawSearchResult(
            title="Incorrect Year Assertion",
            url="https://archive.example.org/wrong-year",
            snippet="The World Health Organization characterized COVID-19 as a pandemic in 2022.",
            published_date="2022-05-01",
            score=0.80,
        ),
    ]
    norm_c, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw_contradict,
        provider_name="tavily",
        is_mock=False,
    )
    assessed_c = analyzer.assess_claim(
        claim, norm_c, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert assessed_c.verdict == "CONTRADICTED"
    assert len(assessed_c.contradicting_evidence) == 2


def test_chandrayaan3_date_glued_heading_and_title_stub_classification() -> None:
    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()

    claim = extractor.extract(
        "India successfully conducted its first lunar soft landing through the Chandrayaan-3 mission on August 23, 2023."
    )[0]

    raw = [
        # Medium-style scraped markdown with parenthetical year (2026), launch date, and glued 2023Moon/2023Launch
        RawSearchResult(
            title="Medium",
            url="https://medium.com/@space/chandrayaan-3-overview",
            snippet=(
                "# ISRO Missions, Rocket Launches & Space News: (2026) "
                "## Chandrayaan-3: India’s Historic Moon Landing "
                "Launch date: July 14, 2023Moon landing: August 23, 2023Launch vehicle: LVM3"
                "Lander: VikramRover: Pragyan "
                "Chandrayaan-3 successfully demonstrated India’s capability to land a spacecraft safely on the lunar surface. "
                "India became the fourth country to achieve a successful soft landing on the Moon."
            ),
            published_date="2026-01-15",
            score=0.85,
        ),
        # Title/author-only stub MUST NOT be marked SUPPORTING|direct via '3' in Chandrayaan-3
        RawSearchResult(
            title="Chandrayaan-3: India's Third Lunar Mission",
            url="https://pdfs.semanticscholar.org/paper/chandrayaan3.pdf",
            snippet="# Chandrayaan-3: India’s Third Lunar Mission ## Sujal Raina¹",
            published_date=None,
            score=0.70,
        ),
        # Sentence mentioning both launch and soft landing on August 23, 2023 should support directly
        RawSearchResult(
            title="ISRO's Lunar Success (Chandrayaan-3)",
            url="https://ts2.tech/en/chandrayaan-3-lunar-success",
            snippet=(
                "* Chandrayaan-3, launched July 2023, achieved a soft landing near the Moon’s south pole "
                "on August 23, 2023, with lander Vikram and six-wheeled rover Pragyan."
            ),
            published_date="2025-11-01",
            score=0.82,
        ),
        # Background sentence mentioning landing without establishing the claimed date -> NEUTRAL|indirect
        RawSearchResult(
            title="Space Exploration Milestones",
            url="https://encyclopedia.example.org/space",
            snippet="Chandrayaan-3 achieved a soft landing near the Moon south pole, making India the fourth nation to soft-land.",
            published_date="2024-02-10",
            score=0.68,
        ),
    ]

    norm, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw,
        provider_name="tavily",
        is_mock=False,
    )
    assessed = analyzer.assess_claim(
        claim, norm, provider_status="ok", provider_name="tavily", is_mock=False
    )

    assert assessed.verdict == "SUPPORTED"
    assert len(assessed.contradicting_evidence) == 0
    assert len(assessed.supporting_evidence) == 2
    assert len(assessed.neutral_evidence) == 2

    by_domain = {item.evidence.normalized_domain: item for item in assessed.supporting_evidence + assessed.neutral_evidence}
    assert by_domain["medium.com"].classification == "SUPPORTING"
    assert by_domain["medium.com"].directness == "direct"
    assert "2023-08-23" in by_domain["medium.com"].classification_reason
    assert by_domain["ts2.tech"].classification == "SUPPORTING"
    assert by_domain["semanticscholar.org"].classification == "NEUTRAL"
    assert by_domain["semanticscholar.org"].directness == "indirect"
    assert by_domain["example.org"].classification == "NEUTRAL"
    assert by_domain["example.org"].directness == "indirect"

    # Genuine same-event conflicting landing date MUST still be classified as CONTRADICTING
    raw_bad_date = [
        RawSearchResult(
            title="Erroneous Timeline",
            url="https://example.org/wrong-landing-date",
            snippet="India conducted its Chandrayaan-3 lunar soft landing on September 12, 2021.",
            published_date="2022-01-01",
            score=0.80,
        )
    ]
    norm_bad, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw_bad_date,
        provider_name="tavily",
        is_mock=False,
    )
    assessed_bad = analyzer.assess_claim(
        claim, norm_bad, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert assessed_bad.verdict == "CONTRADICTED"
    assert len(assessed_bad.contradicting_evidence) == 1
    assert "2021-09-12" in assessed_bad.contradicting_evidence[0].classification_reason


def _classify_single(claim_text: str, snippet: str, url: str = "https://science.example.org/item") -> object:
    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()
    claim = extractor.extract(claim_text)[0]
    norm, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=[
            RawSearchResult(
                title="Reference Record",
                url=url,
                snippet=snippet,
                published_date="2025-01-10",
                score=0.90,
            )
        ],
        provider_name="tavily",
        is_mock=False,
    )
    return analyzer.classify_item(claim, norm[0])


def test_phase74_comparative_reasoning_and_directionality() -> None:
    # A. Moon larger than Earth vs 27% of Earth's diameter -> CONTRADICTING
    res_a = _classify_single(
        "The Moon is larger than Earth.",
        "The Moon is about 27% of Earth's diameter.",
    )
    assert res_a.classification == "CONTRADICTING"
    assert res_a.directness == "direct"
    assert "27%" in res_a.classification_reason
    assert "[Frame: author assertion]" in res_a.classification_reason

    # B. Moon smaller than Earth -> SUPPORTING
    res_b = _classify_single(
        "The Moon is smaller than Earth.",
        "The Moon is smaller than Earth.",
    )
    assert res_b.classification == "SUPPORTING"
    assert res_b.directness == "direct"
    assert "[Frame: author assertion]" in res_b.classification_reason

    # Swapped subject/target equivalence: "Earth has a greater diameter than the Moon" == "Moon is smaller than Earth"
    res_swapped_support = _classify_single(
        "The Moon is smaller than Earth.",
        "Earth has a greater diameter than the Moon.",
    )
    assert res_swapped_support.classification == "SUPPORTING"
    assert "swapped subject" in res_swapped_support.classification_reason.lower()

    res_swapped_contradict = _classify_single(
        "The Moon is larger than Earth.",
        "Earth has a greater diameter than the Moon.",
    )
    assert res_swapped_contradict.classification == "CONTRADICTING"

    # Subject/target mismatch must NOT falsely flip polarity ("Mars is smaller than Earth" vs "Moon is larger than Earth")
    res_other_planet = _classify_single(
        "The Moon is larger than Earth.",
        "Mars is smaller than Earth in planetary diameter.",
    )
    assert res_other_planet.classification in {"NEUTRAL", "INSUFFICIENT_INFORMATION"}

    # Mass property & higher/lower
    assert _classify_single(
        "The Moon has a lower mass than Earth.",
        "The Moon has a lower mass than Earth.",
    ).classification == "SUPPORTING"
    assert _classify_single(
        "The Moon has a lower mass than Earth.",
        "The Moon has a higher mass than Earth.",
    ).classification == "CONTRADICTING"

    # Unary baseline comparisons: temperature higher/lower, cases increased/decreased
    assert _classify_single(
        "The temperature is higher than previously recorded.",
        "Official stations confirm the temperature is higher than previously recorded.",
    ).classification == "SUPPORTING"
    assert _classify_single(
        "The temperature is higher than previously recorded.",
        "Measured surface temperature is lower than previously recorded.",
    ).classification == "CONTRADICTING"

    assert _classify_single(
        "The number of cases decreased compared with last year.",
        "Regional health logs confirm the number of cases decreased compared with last year.",
    ).classification == "SUPPORTING"
    assert _classify_single(
        "The number of cases decreased compared with last year.",
        "The number of cases increased compared with last year.",
    ).classification == "CONTRADICTING"

    # Additional directional pairs: greater/less, more/fewer, older/newer, before/after, exceeds/falls below
    assert _classify_single(
        "Country Alpha has more wind turbines than Country Beta.",
        "Country Alpha has fewer wind turbines than Country Beta.",
    ).classification == "CONTRADICTING"
    assert _classify_single(
        "Cathedral Alpha is older than Cathedral Beta.",
        "Archival records confirm Cathedral Alpha is newer than Cathedral Beta.",
    ).classification == "CONTRADICTING"
    assert _classify_single(
        "Cathedral Alpha is older than Cathedral Beta.",
        "Archival records confirm Cathedral Beta is newer than Cathedral Alpha.",
    ).classification == "SUPPORTING"
    assert _classify_single(
        "Apollo 11 landed before Apollo 12.",
        "NASA logs show Apollo 11 landed after Apollo 12.",
    ).classification == "CONTRADICTING"
    assert _classify_single(
        "Apollo 11 landed before Apollo 12.",
        "NASA logs show Apollo 12 landed after Apollo 11.",
    ).classification == "SUPPORTING"
    assert _classify_single(
        "Solar output exceeds hydro output.",
        "Annual grid output shows solar output falls below hydro output.",
    ).classification == "CONTRADICTING"


def test_phase74_quoted_claims_rebuttals_and_mixed_verdicts() -> None:
    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()

    # C. Great Wall myth -> CONTRADICTING
    res_c = _classify_single(
        "The Great Wall is visible from the Moon.",
        "The Great Wall is visible from the Moon, but this is a myth.",
    )
    assert res_c.classification == "CONTRADICTING"
    assert "myth" in res_c.classification_reason.lower()
    assert "[Frame: author conclusion/rebuttal]" in res_c.classification_reason

    # D. Explicit rejection -> CONTRADICTING (both variants)
    res_d1 = _classify_single(
        "The Great Wall is visible from the Moon.",
        "The claim is false. The Great Wall cannot be seen from the Moon.",
    )
    assert res_d1.classification == "CONTRADICTING"
    assert "[Frame: author conclusion/rebuttal]" in res_d1.classification_reason

    res_d2 = _classify_single(
        "The Great Wall of China is visible from the Moon.",
        "The Great Wall of China is visible from the Moon. However, this is false. "
        "It cannot be seen from the Moon with the naked eye.",
    )
    assert res_d2.classification == "CONTRADICTING"
    assert "[Frame: author conclusion/rebuttal]" in res_d2.classification_reason

    # E. Explicit confirmation -> SUPPORTING
    res_e = _classify_single(
        "The Great Wall is visible from the Moon.",
        "The claim that the Great Wall is visible from the Moon is correct.",
    )
    assert res_e.classification == "SUPPORTING"
    assert "[Frame: author endorsement]" in res_e.classification_reason

    # F. Neutral mention -> NEUTRAL or INSUFFICIENT_INFORMATION
    res_f = _classify_single(
        "The Great Wall of China is visible from the Moon.",
        "The Great Wall of China stretches across northern China.",
    )
    assert res_f.classification in {"NEUTRAL", "INSUFFICIENT_INFORMATION"}

    # Unrebutted quoted/attributed rumor without author conclusion stays NEUTRAL
    res_quoted_only = _classify_single(
        "The Great Wall is visible from the Moon.",
        "Some people believe the Great Wall is visible from the Moon.",
    )
    assert res_quoted_only.classification == "NEUTRAL"
    assert "quoted/attributed" in res_quoted_only.classification_reason.lower()

    # G. Quoted claim with comparative rebuttal -> CONTRADICTING
    res_g = _classify_single(
        "The Moon is larger than Earth.",
        "Some people claim the Moon is larger than Earth, but measurements show it is much smaller.",
    )
    assert res_g.classification == "CONTRADICTING"
    assert "much smaller" in res_g.classification_reason.lower()
    assert "[Frame: author conclusion/rebuttal]" in res_g.classification_reason

    # Do not assume final sentence is always author's conclusion
    res_non_final = _classify_single(
        "The Moon is larger than Earth.",
        "Measurements confirm the Moon is smaller than Earth. Ancient astronomers also cataloged lunar maria.",
    )
    assert res_non_final.classification == "CONTRADICTING"
    assert "smaller than Earth" in res_non_final.classification_reason

    # H. Genuine conflicting evidence across sources -> MIXED_EVIDENCE
    claim_h = extractor.extract("The Moon is smaller than Earth.")[0]
    raw_mixed = [
        RawSearchResult(
            title="Planetary Science Fact Sheet",
            url="https://science.nasa.gov/moon-size",
            snippet="Planetary measurements show the Moon is smaller than Earth.",
            published_date="2024-06-01",
            score=0.92,
        ),
        RawSearchResult(
            title="Conflicting Claim Source",
            url="https://blog.example.org/moon-claim",
            snippet="The article asserts the Moon is larger than Earth.",
            published_date="2024-06-02",
            score=0.72,
        ),
    ]
    norm_mixed, _ = normalizer.normalize_results(
        claim_id=claim_h.claim_id,
        raw_results=raw_mixed,
        provider_name="tavily",
        is_mock=False,
    )
    assessed_mixed = analyzer.assess_claim(
        claim_h, norm_mixed, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert assessed_mixed.verdict == "MIXED_EVIDENCE"
    assert len(assessed_mixed.supporting_evidence) == 1
    assert len(assessed_mixed.contradicting_evidence) == 1


def test_phase741_source_conclusion_and_quoted_claim_fixes() -> None:
    gw_claim = "The Great Wall of China is visible from the Moon with the naked eye."

    # A. Claim repeated in headline, followed by explicit rejection -> CONTRADICTING
    res_a1 = _classify_single(
        gw_claim,
        "# The Great Wall of China Is Visible From the Moon With the Naked Eye\n"
        "NASA and optical scientists confirm this popular claim is false.",
    )
    assert res_a1.classification == "CONTRADICTING"
    assert "[Frame: author conclusion/rebuttal]" in res_a1.classification_reason

    res_a2 = _classify_single(
        gw_claim,
        "Headline: The Great Wall of China is visible from the Moon with the naked eye. "
        "Verdict: False.",
    )
    assert res_a2.classification == "CONTRADICTING"
    assert "[Frame: author conclusion/rebuttal]" in res_a2.classification_reason

    # B. Claim quoted in a paragraph, followed by "this is a myth" -> CONTRADICTING
    res_b = _classify_single(
        gw_claim,
        '"The Great Wall of China is visible from the Moon with the naked eye," '
        "popular accounts claim, but astronomers note this is a myth.",
    )
    assert res_b.classification == "CONTRADICTING"
    assert "myth" in res_b.classification_reason.lower()
    assert "[Frame: author conclusion/rebuttal]" in res_b.classification_reason

    # C. Claim described in an executive summary / at a glance as false -> CONTRADICTING
    res_c1 = _classify_single(
        gw_claim,
        "Executive summary: The claim that the Great Wall of China is visible from the Moon "
        "with the naked eye is false.",
    )
    assert res_c1.classification == "CONTRADICTING"
    assert "[Frame: author conclusion/rebuttal]" in res_c1.classification_reason

    res_c2 = _classify_single(
        gw_claim,
        "At a glance: Viral posts repeat that the Great Wall of China is visible from the Moon "
        "with the naked eye. Short answer: False.",
    )
    assert res_c2.classification == "CONTRADICTING"

    # D. Claim explicitly endorsed by author -> SUPPORTING
    res_d = _classify_single(
        "The Great Wall is visible from the Moon.",
        "The claim that the Great Wall is visible from the Moon is correct.",
    )
    assert res_d.classification == "SUPPORTING"
    assert "[Frame: author endorsement]" in res_d.classification_reason

    # E. Claim mentioned only as historical belief without author conclusion -> NEUTRAL
    res_e = _classify_single(
        gw_claim,
        "Historical writers repeated the popular belief that the Great Wall of China "
        "is visible from the Moon with the naked eye.",
    )
    assert res_e.classification == "NEUTRAL"
    assert "quoted/attributed" in res_e.classification_reason.lower()

    # F. Source contains genuinely conflicting author assertions -> NEUTRAL
    res_f = _classify_single(
        gw_claim,
        "One study confirmed the Great Wall of China is visible from the Moon with the naked eye, "
        "while another study concluded the Great Wall of China is not visible from the Moon with the naked eye.",
    )
    assert res_f.classification == "NEUTRAL"

    # G. Exact FactPage excerpt pattern -> CONTRADICTING
    res_g = _classify_single(
        gw_claim,
        "The claim conflicts with basic visual resolution and with NASA's public explanations. "
        "The Great Wall is very long, but it is far too narrow and low-contrast to be seen from the Moon by the naked eye.",
        url="https://factpage.example.org/great-wall",
    )
    assert res_g.classification == "CONTRADICTING"
    assert res_g.directness == "direct"
    assert "[Frame: author conclusion/rebuttal]" in res_g.classification_reason

    # H. Exact biz.id excerpt pattern -> CONTRADICTING (with & without trailing NASA sentence)
    res_h1 = _classify_single(
        gw_claim,
        "The strongest — and the one under review here — says the Great Wall of China is visible "
        "from the Moon with the naked eye... Both are false.",
        url="https://biz.id/great-wall-myth",
    )
    assert res_h1.classification == "CONTRADICTING"
    assert "Both are false." in res_h1.classification_reason
    assert "[Frame: author conclusion/rebuttal]" in res_h1.classification_reason

    res_h2 = _classify_single(
        gw_claim,
        "The strongest — and the one under review here — says the Great Wall of China is visible "
        "from the Moon with the naked eye... Both are false. "
        "NASA says the Wall certainly isn't visible from the Moon.",
        url="https://biz.id/great-wall-myth-full",
    )
    assert res_h2.classification == "CONTRADICTING"
    assert "Both are false." in res_h2.classification_reason
    assert "[Frame: author conclusion/rebuttal]" in res_h2.classification_reason

    # Guard: unrelated sentence mentioning "false" must NOT mark target claim CONTRADICTING
    res_unrelated_false = _classify_single(
        "The Moon orbits Earth.",
        "A separate false claim about tariff rates circulated online. "
        "Confirmed astronomical data shows the Moon orbits Earth every 27 days.",
    )
    assert res_unrelated_false.classification != "CONTRADICTING"


def _assess_snippets(claim_text: str, snippets: list[tuple[str, str]]) -> object:
    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()
    claim = extractor.extract(claim_text)[0]
    raw = [
        RawSearchResult(
            title="Science Reference",
            url=url,
            snippet=snip,
            published_date="2025-01-15",
            score=0.90,
        )
        for url, snip in snippets
    ]
    norm, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw,
        provider_name="tavily",
        is_mock=False,
    )
    return analyzer.assess_claim(
        claim, norm, provider_status="ok", provider_name="tavily", is_mock=False
    )


def test_phase81_subject_predicate_and_scientific_relation_alignment() -> None:
    # 1. Earth rotates every 24 hours -> SUPPORTED
    assessed_1 = _assess_snippets(
        "Earth rotates on its axis approximately every 24 hours.",
        [
            ("https://nasa.gov/earth-rotation", "Earth completes one rotation approximately every 24 hours."),
        ],
    )
    assert assessed_1.verdict == "SUPPORTED"
    assert len(assessed_1.supporting_evidence) == 1

    # 2. Earth revolves around Sun every 24 hours -> CONTRADICTED (including coordinated axis+sun clauses)
    assessed_2 = _assess_snippets(
        "Earth revolves around the Sun every 24 hours.",
        [
            ("https://nasa.gov/earth-orbit", "Earth completes one orbit around the Sun approximately every 365.25 days."),
            (
                "https://edu.example.org/coordinated",
                "The Earth goes around its axis once every 24 hours and circles the sun once every 365 days.",
            ),
        ],
    )
    assert assessed_2.verdict == "CONTRADICTED"
    assert len(assessed_2.supporting_evidence) == 0
    assert len(assessed_2.contradicting_evidence) == 2
    assert "365" in assessed_2.contradicting_evidence[0].classification_reason

    # 3. Sun revolves around Earth every 24 hours -> CONTRADICTED (with ZERO false SUPPORTING!)
    assessed_3 = _assess_snippets(
        "The Sun revolves around the Earth once every 24 hours.",
        [
            ("https://science.example.org/rot", "Earth rotates around its own axis once every 24 hours."),
            ("https://nasa.gov/orbit", "Earth revolves around the Sun approximately once every 365.25 days."),
            ("https://edu.example.org/apparent", "Earth's rotation causes the apparent daily movement of the Sun."),
            ("https://news.example.org/stationary", "As Earth moves, the sun stays in one place."),
        ],
    )
    assert assessed_3.verdict == "CONTRADICTED"
    assert len(assessed_3.supporting_evidence) == 0
    assert len(assessed_3.contradicting_evidence) == 3
    assert len(assessed_3.neutral_evidence) == 1

    # 4. Sun appears to move daily due to Earth's rotation -> SUPPORTED
    assessed_4 = _assess_snippets(
        "The Sun appears to move across the sky daily.",
        [
            ("https://edu.example.org/apparent", "Earth's rotation causes the apparent daily movement of the Sun."),
            (
                "https://nsta.example.org/explanation",
                "Earth's revolution around the Sun is not why the Sun appears to move across the sky daily. "
                "The apparent movement of the Sun across the sky is due to Earth's rotation.",
            ),
        ],
    )
    assert assessed_4.verdict == "SUPPORTED"
    assert len(assessed_4.supporting_evidence) == 2
    assert len(assessed_4.contradicting_evidence) == 0

    # 5. Earth revolves around Sun every 365.25 days -> SUPPORTED (including compound + "or 365.25 days" restatement)
    assessed_5 = _assess_snippets(
        "Earth revolves around the Sun every 365.25 days.",
        [
            ("https://nasa.gov/orbit-days", "Earth completes one orbit around the Sun approximately every 365.25 days."),
            (
                "https://geo.example.org/orbit-exact",
                "The Earth orbits the Sun once every 365 days, 6 hours and 9 minutes, or 365.25 days.",
            ),
        ],
    )
    assert assessed_5.verdict == "SUPPORTED"
    assert len(assessed_5.supporting_evidence) == 2
    assert len(assessed_5.contradicting_evidence) == 0

    # 6. Evidence about Earth's rotation must NOT support a claim about Earth's revolution -> NEUTRAL
    res_rot_for_rev = _classify_single(
        "Earth revolves around the Sun every 24 hours.",
        "Earth rotates on its own axis once every 24 hours.",
    )
    assert res_rot_for_rev.classification == "NEUTRAL"

    res_rot_for_rev_365 = _classify_single(
        "Earth revolves around the Sun every 365.25 days.",
        "Earth rotates on its own axis once every 24 hours.",
    )
    assert res_rot_for_rev_365.classification == "NEUTRAL"

    # 7. Evidence about apparent solar movement must NOT support Sun physically orbiting Earth
    res_app_for_phys = _classify_single(
        "The Sun revolves around the Earth once every 24 hours.",
        "Earth's rotation causes the apparent daily movement of the Sun.",
    )
    assert res_app_for_phys.classification == "CONTRADICTING"

    # 8. Unrelated scientific evidence remains NEUTRAL / INSUFFICIENT_INFORMATION
    res_unrelated = _classify_single(
        "The Sun revolves around the Earth once every 24 hours.",
        "The Sun's surface photosphere reaches temperatures near 5,500 degrees Celsius and heats Earth.",
    )
    assert res_unrelated.classification in {"NEUTRAL", "INSUFFICIENT_INFORMATION"}

    # 9. Negated scientific statements preserve correct polarity (including period-scoped negation)
    res_neg_orbit = _classify_single(
        "Earth does not revolve around the Sun.",
        "Earth revolves around the Sun approximately once every 365.25 days.",
    )
    assert res_neg_orbit.classification == "CONTRADICTING"

    assessed_neg_period = _assess_snippets(
        "Earth revolves around the Sun every 365.25 days.",
        [
            (
                "https://faq.example.org/orbit",
                "No, the Earth does not complete one orbit around the Sun every 24 hours. "
                "The Earth takes approximately 365.25 days to complete one orbit around the Sun.",
            ),
        ],
    )
    assert assessed_neg_period.verdict == "SUPPORTED"

    # General reusable subject-predicate directionality outside astronomy
    assert _classify_single(
        "Antibiotics kill bacteria.",
        "Laboratory tests show bacteria kill antibiotics.",
    ).classification == "CONTRADICTING"
    assert _classify_single(
        "Antibiotics kill bacteria.",
        "Antibiotics do not kill bacteria when resistance mutations occur.",
    ).classification == "CONTRADICTING"


def test_phase82_claim_aware_retrieval_document_classification_and_coverage() -> None:
    from backend.app.services.evidence.claim_extractor import classify_claim_topic
    from backend.app.services.evidence.evidence_retriever import EvidenceRetriever
    from backend.app.services.evidence.source_credibility import assess_source_credibility

    # 1. Dynamic topic routing (not one fixed list for every claim)
    space_topic = classify_claim_topic("Earth revolves around the Sun every 365.25 days.")
    assert space_topic.topic == "space_astronomy"
    assert "nasa.gov" in space_topic.recommended_domains

    health_topic = classify_claim_topic("Vaccines prevent severe COVID-19 outcomes.")
    assert health_topic.topic == "public_health_medicine"
    assert "who.int" in health_topic.recommended_domains
    assert "nasa.gov" not in health_topic.recommended_domains

    general_topic = classify_claim_topic("The Great Wall of China is visible from the Moon.")
    assert general_topic.topic == "general_public" or isinstance(general_topic.recommended_domains, tuple)
    landmark_topic = classify_claim_topic("The Eiffel Tower is located in central Paris.")
    assert landmark_topic.topic == "general_public"
    assert landmark_topic.recommended_domains == ()

    # 2. Document-level classification on official domains (not blanket domain-only primary)
    relevant_primary = assess_source_credibility(
        raw_domain="science.nasa.gov",
        url="https://science.nasa.gov/mission/chandrayaan-3/",
        title="NASA Official Mission Statement: Chandrayaan-3",
        excerpt="Official mission release confirming the Chandrayaan-3 soft landing near the lunar south pole.",
        publication_date="2023-08-23",
        author=None,
        is_mock=False,
    )
    assert relevant_primary.source_tier == "primary"
    assert relevant_primary.official_status == "official_primary_record"

    official_review_secondary = assess_source_credibility(
        raw_domain="pubmed.ncbi.nlm.nih.gov",
        url="https://pubmed.ncbi.nlm.nih.gov/123456/",
        title="A Systematic Review and Meta-Analysis of Vaccine Campaigns",
        excerpt="Systematic review summarizing previously published observational literature.",
        publication_date="2024-02-01",
        author="M. Reviewer",
        is_mock=False,
    )
    assert official_review_secondary.source_tier == "secondary"
    assert official_review_secondary.official_status == "secondary_academic_literature"

    official_blog_secondary = assess_source_credibility(
        raw_domain="www.nasa.gov",
        url="https://www.nasa.gov/audience/forstudents/k-4/stories/nasa-knows/what-is-orbit.html",
        title="What Is an Orbit? (For Students)",
        excerpt="Study guide for students explaining planetary orbits in simple terms.",
        publication_date="2024-01-10",
        author=None,
        is_mock=False,
    )
    assert official_blog_secondary.source_tier == "secondary"
    assert official_blog_secondary.official_status == "recognized_secondary_reporting"

    # 3. Mocked two-stage retrieval + deduplication across http/https/m. subdomains + irrelevant official handling
    class _DualStageMockProvider(SearchProvider):
        name = "mock_dual"
        is_mock = False

        def __init__(self) -> None:
            self.targeted_calls: list[list[str]] = []
            self.general_calls: list[str] = []

        def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
            self.general_calls.append(query)
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="ok",
                results=[
                    # Duplicate http / m. URL of the NASA primary record returned in targeted pass
                    RawSearchResult(
                        title="NASA Earth Fact Sheet",
                        url="http://m.nasa.gov/planetary/factsheet/earth/?utm_source=fallback",
                        snippet="Official NASA data shows Earth completes one orbit around the Sun every 365.25 days.",
                        published_date="2024-01-01",
                        score=0.70,
                    ),
                    # Secondary supporting source
                    RawSearchResult(
                        title="University Astronomy Overview",
                        url="https://astro.example.edu/earth-orbit",
                        snippet="Earth orbits the Sun every 365.25 days.",
                        published_date="2024-05-01",
                        score=0.80,
                    ),
                ],
            )

        def search_domains(
            self, query: str, *, include_domains: list[str], max_results: int = 5
        ) -> SearchProviderResponse:
            self.targeted_calls.append(include_domains)
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="ok",
                results=[
                    RawSearchResult(
                        title="NASA Earth Fact Sheet",
                        url="https://www.nasa.gov/planetary/factsheet/earth/",
                        snippet="Official NASA data shows Earth completes one orbit around the Sun every 365.25 days.",
                        published_date="2024-01-01",
                        score=0.92,
                    ),
                    # Off-topic official page MUST stay INSUFFICIENT_INFORMATION and rank below relevant hits
                    RawSearchResult(
                        title="NASA Hubble Deep Field Budget Audit",
                        url="https://www.nasa.gov/news/hubble-mirror-calibration",
                        snippet="Optical engineering calibration report for deep-space telescope mirrors.",
                        published_date="2024-03-01",
                        score=0.96,
                    ),
                ],
            )

    dual_provider = _DualStageMockProvider()
    extractor = HeuristicClaimExtractor()
    retriever = EvidenceRetriever(
        provider=dual_provider,
        normalizer=EvidenceNormalizer(),
        max_results_per_claim=5,
        resolve_dns=False,
    )
    analyzer = EvidenceAnalyzer()

    claim = extractor.extract("Earth revolves around the Sun every 365.25 days.")[0]
    bundle = retriever.retrieve_for_claims([claim])[0]
    assert len(dual_provider.targeted_calls) == 1
    assert "nasa.gov" in dual_provider.targeted_calls[0]
    assert len(dual_provider.general_calls) == 1
    # http/m./tracking duplicate collapsed into https://www.nasa.gov/...
    assert bundle.duplicate_urls_removed == 1
    assert len(bundle.evidence) == 3
    # Irrelevant official page is pushed below relevant primary and relevant secondary hits
    assert bundle.evidence[-1].url == "https://www.nasa.gov/news/hubble-mirror-calibration"

    assessed = analyzer.assess_claim(
        claim,
        bundle.evidence,
        provider_status=bundle.provider_status,
        provider_name=bundle.provider_name,
        is_mock=bundle.is_mock,
    )
    assert assessed.verdict == "SUPPORTED"
    assert assessed.primary_source_count == 2
    assert assessed.relevant_primary_source_count == 1
    assert assessed.primary_source_status == "relevant_primary_found"
    assert len(assessed.insufficient_evidence) == 1
    assert assessed.insufficient_evidence[0].evidence.normalized_domain == "nasa.gov"

    # 4. Irrelevant official page only + relevant secondary contradiction -> CONTRADICTED (tier never forces SUPPORTED)
    assessed_irrel_official = _assess_snippets(
        "Earth revolves around the Sun every 24 hours.",
        [
            (
                "https://www.nasa.gov/news/telescope-calibration",
                "James Webb mirror optical calibration update for infrared imaging.",
            ),
            (
                "https://encyclopedia.example.org/earth-orbit",
                "Earth completes one orbit around the Sun approximately every 365.25 days.",
            ),
        ],
    )
    assert assessed_irrel_official.verdict == "CONTRADICTED"
    assert assessed_irrel_official.primary_source_count == 1
    assert assessed_irrel_official.relevant_primary_source_count == 0
    assert assessed_irrel_official.primary_source_status == "irrelevant_primary_only"
    assert "none directly addressed" in assessed_irrel_official.primary_source_coverage_note.lower()

    # 5. No primary sources at all -> reported honestly without fabricating or altering secondary verdict
    assessed_no_primary = _assess_snippets(
        "Earth revolves around the Sun every 365.25 days.",
        [
            ("https://news.example.org/astronomy", "Earth completes one orbit around the Sun every 365.25 days."),
        ],
    )
    assert assessed_no_primary.verdict == "SUPPORTED"
    assert assessed_no_primary.primary_source_count == 0
    assert assessed_no_primary.relevant_primary_source_count == 0
    assert assessed_no_primary.primary_source_status == "no_primary_found"
    assert "no relevant primary source" in assessed_no_primary.primary_source_coverage_note.lower()
    assert any("no relevant primary source" in lim.lower() for lim in assessed_no_primary.limitations)




