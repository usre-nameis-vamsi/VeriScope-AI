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


def test_phase83_conflicting_evidence_and_evidence_strength_ranking() -> None:
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()
    extractor = HeuristicClaimExtractor()
    claim = extractor.extract("Federal reserve data confirms inflation cooled below 2 percent in Q4.")[0]

    # Primary official record contradicts while 2 syndicated copies of 1 secondary blog support
    raw = [
        RawSearchResult(
            title="BLS Official Q4 CPI Summary",
            url="https://www.bls.gov/news.release/cpi-q4.htm",
            snippet="Official data shows inflation did not fall below 2 percent in Q4; CPI reached 3.1 percent.",
            published_date="2026-01-15",
            author="Bureau of Labor Statistics",
            score=0.90,
        ),
        RawSearchResult(
            title="Daily Market Wrap on Q4 Inflation",
            url="https://blogone.example.com/q4-cpi",
            snippet="Economic reports confirmed inflation cooled below 2 percent in Q4 according to early commentary.",
            published_date="2026-01-16",
            score=0.80,
        ),
        RawSearchResult(
            title="Daily Market Wrap on Q4 Inflation",
            url="https://mirrorblog.example.org/repost/q4-cpi",
            snippet="Economic reports confirmed inflation cooled below 2 percent in Q4 according to early commentary.",
            published_date="2026-01-16",
            score=0.75,
        ),
    ]
    norm, stats = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw,
        provider_name="mock",
        is_mock=False,
        claim_text=claim.cleaned_claim,
    )
    assert stats.syndicated_duplicates_flagged == 1
    assessed = analyzer.assess_claim(
        claim,
        norm,
        provider_status="ok",
        provider_name="mock",
        is_mock=False,
        reference_year=2026,
    )
    # Semantically MIXED_EVIDENCE (not INSUFFICIENT_EVIDENCE), with conflict summary showing real independent counts
    assert assessed.verdict == "MIXED_EVIDENCE"
    assert assessed.disagreement_summary is not None
    assert assessed.disagreement_summary.has_conflict is True
    assert assessed.disagreement_summary.supporting_independent_publishers == 1
    assert assessed.disagreement_summary.contradicting_independent_publishers == 1
    assert assessed.disagreement_summary.primary_contradicting_count == 1
    assert assessed.disagreement_summary.primary_supporting_count == 0
    assert "primary-source authority leans toward the contradicting side" in assessed.disagreement_summary.summary.lower()
    assert assessed.evidence_strength in {"weak", "moderate"}

    # Strong evidence requires >=1 relevant primary + >=2 independent consistent publishers
    strong_raw = [
        RawSearchResult(
            title="NASA Official Orbit Fact Sheet",
            url="https://www.nasa.gov/earth-orbit-fact-sheet",
            snippet="Official NASA data confirms Earth completes one orbit around the Sun every 365.25 days.",
            published_date="2025-05-01",
            author="NASA Science Team",
            score=0.95,
        ),
        RawSearchResult(
            title="University Planetary Mechanics Reference",
            url="https://astro.example.edu/orbit-period",
            snippet="Published data confirms Earth revolves around the Sun every 365.25 days.",
            published_date="2025-08-10",
            author="Dr. H. Lin",
            score=0.88,
        ),
    ]
    orbit_claim = extractor.extract("Earth revolves around the Sun every 365.25 days.")[0]
    strong_norm, _ = normalizer.normalize_results(
        claim_id=orbit_claim.claim_id,
        raw_results=strong_raw,
        provider_name="mock",
        is_mock=False,
        claim_text=orbit_claim.cleaned_claim,
    )
    strong_assessed = analyzer.assess_claim(
        orbit_claim,
        strong_norm,
        provider_status="ok",
        provider_name="mock",
        is_mock=False,
        reference_year=2026,
    )
    assert strong_assessed.verdict == "SUPPORTED"
    assert strong_assessed.evidence_strength == "strong"


def test_phase83_claim_specific_temporal_relevance() -> None:
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()
    extractor = HeuristicClaimExtractor()

    # 1. Historical fixed event: old/contemporary records are NOT flagged outdated
    hist_claim = extractor.extract("Apollo 11 achieved its lunar landing on July 20, 1969.")[0]
    hist_raw = [
        RawSearchResult(
            title="NASA Apollo 11 Mission Report",
            url="https://www.nasa.gov/mission/apollo-11/",
            snippet="Official NASA records confirm the Apollo 11 Moon landing occurred on July 20, 1969.",
            published_date="1969-07-21",
            score=0.95,
        ),
    ]
    hist_norm, _ = normalizer.normalize_results(
        claim_id=hist_claim.claim_id,
        raw_results=hist_raw,
        provider_name="mock",
        is_mock=False,
        claim_text=hist_claim.cleaned_claim,
    )
    hist_assessed = analyzer.assess_claim(
        hist_claim,
        hist_norm,
        provider_status="ok",
        provider_name="mock",
        is_mock=False,
        reference_year=2026,
    )
    assert hist_assessed.verdict == "SUPPORTED"
    assert hist_assessed.temporal_assessment is not None
    assert hist_assessed.temporal_assessment.is_historical_fixed_event is True
    assert hist_assessed.temporal_assessment.outdated_evidence_count == 0
    assert hist_assessed.supporting_evidence[0].temporal_relevance == "historical_appropriate"

    # 2. Time-sensitive current claim with ONLY outdated 2020 snapshot -> downgraded to INSUFFICIENT_EVIDENCE
    cur_claim = extractor.extract("The current unemployment rate is 3.5 percent today.")[0]
    stale_raw = [
        RawSearchResult(
            title="Archive 2020 Labor Snapshot",
            url="https://www.bls.gov/archive/2020-jobs",
            snippet="Official data confirmed the unemployment rate is 3.5 percent in early release.",
            published_date="2020-02-07",
            score=0.90,
        ),
    ]
    stale_norm, _ = normalizer.normalize_results(
        claim_id=cur_claim.claim_id,
        raw_results=stale_raw,
        provider_name="mock",
        is_mock=False,
        claim_text=cur_claim.cleaned_claim,
    )
    stale_assessed = analyzer.assess_claim(
        cur_claim,
        stale_norm,
        provider_status="ok",
        provider_name="mock",
        is_mock=False,
        reference_year=2026,
    )
    assert stale_assessed.verdict == "INSUFFICIENT_EVIDENCE"
    assert stale_assessed.temporal_assessment is not None
    assert stale_assessed.temporal_assessment.is_time_sensitive is True
    assert stale_assessed.temporal_assessment.temporal_status == "potentially_outdated_evidence"
    assert stale_assessed.temporal_assessment.outdated_evidence_count == 1
    assert stale_assessed.evidence_strength == "insufficient"


def test_phase83_conservative_compound_splitting_and_partial_truth() -> None:
    from backend.app.services.evidence.claim_extractor import split_compound_claim_components

    # Negative controls: NEVER split dates, multi-unit measurements, lists, or conditionals
    assert len(split_compound_claim_components("If inflation rises above 6 percent, central banks tighten rates.")) == 1
    assert len(split_compound_claim_components("Earth orbits the Sun once every 365 days, 6 hours and 9 minutes.")) == 1
    assert len(split_compound_claim_components("NASA, ISRO, and ESA published findings between July 14, 2023 and August 23, 2023.")) == 1

    # Partially true compound claim (Component 1 supported, Component 2 contradicted -> MIXED_EVIDENCE)
    compound_mixed = "Earth revolves around the Sun every 365.25 days, and the Sun revolves around the Earth every 24 hours."
    parts = split_compound_claim_components(compound_mixed)
    assert len(parts) == 2

    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()
    extractor = HeuristicClaimExtractor()
    claim = extractor.extract(compound_mixed)[0]
    raw = [
        RawSearchResult(
            title="NASA Planetary Fact Sheet",
            url="https://www.nasa.gov/planetary/factsheet",
            snippet="Earth revolves around the Sun approximately once every 365.25 days.",
            published_date="2025-02-01",
            score=0.92,
        ),
        RawSearchResult(
            title="Solar System Mechanics",
            url="https://astro.example.edu/rotation",
            snippet="Earth rotates around its own axis once every 24 hours, causing the apparent daily movement of the Sun.",
            published_date="2025-04-01",
            score=0.90,
        ),
    ]
    norm, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw,
        provider_name="mock",
        is_mock=False,
        claim_text=claim.cleaned_claim,
    )
    assessed = analyzer.assess_claim(
        claim,
        norm,
        provider_status="ok",
        provider_name="mock",
        is_mock=False,
        reference_year=2026,
    )
    assert assessed.verdict == "MIXED_EVIDENCE"
    assert len(assessed.component_assessments) == 2
    assert assessed.component_assessments[0].verdict == "SUPPORTED"
    assert assessed.component_assessments[1].verdict == "CONTRADICTED"

    # Partially supported + unverified component stays INSUFFICIENT_EVIDENCE (distinct from MIXED_EVIDENCE)
    compound_unverified = "Earth revolves around the Sun every 365.25 days, and Europa hosts a deep-space radio beacon."
    claim_unv = extractor.extract(compound_unverified)[0]
    assessed_unv = analyzer.assess_claim(
        claim_unv,
        [norm[0]],
        provider_status="ok",
        provider_name="mock",
        is_mock=False,
        reference_year=2026,
    )
    assert assessed_unv.verdict == "INSUFFICIENT_EVIDENCE"
    assert len(assessed_unv.component_assessments) == 2
    assert assessed_unv.component_assessments[0].verdict == "SUPPORTED"
    assert assessed_unv.component_assessments[1].verdict == "INSUFFICIENT_EVIDENCE"


def test_phase83_attribution_aware_shared_origin_and_adversarial_cases() -> None:
    normalizer = EvidenceNormalizer()
    extractor = HeuristicClaimExtractor()

    # 1. Plain mention of Reuters / NASA in independent reporting does NOT mark as syndicated
    c = extractor.extract("ISRO launched Chandrayaan-3 on July 14, 2023.")[0]
    non_syndicated_raw = [
        RawSearchResult(
            title="ISRO Official Launch Overview",
            url="https://www.isro.gov.in/chandrayaan3-launch",
            snippet="ISRO confirmed the LVM3-M4 rocket successfully launched Chandrayaan-3 on July 14, 2023.",
            score=0.95,
        ),
        RawSearchResult(
            title="Independent Aerospace Feature",
            url="https://thehindu.com/sci-tech/chandrayaan-launch-analysis",
            snippet="Aerospace engineers noted Reuters and NASA observers congratulated ISRO following the July 14, 2023 launch telemetry milestone.",
            score=0.85,
        ),
    ]
    norm_plain, stats_plain = normalizer.normalize_results(
        claim_id=c.claim_id,
        raw_results=non_syndicated_raw,
        provider_name="mock",
        is_mock=False,
        claim_text=c.cleaned_claim,
    )
    assert stats_plain.syndicated_duplicates_flagged == 0
    assert all(not ev.is_syndicated_duplicate for ev in norm_plain)

    # 2. Explicit wire attribution alongside Reuters original dispatch DOES record shared-origin + reason
    wire_raw = [
        RawSearchResult(
            title="Global Space Milestone Reported",
            url="https://www.reuters.com/science/chandrayaan-launch-2023",
            snippet="Reuters reported ISRO launched Chandrayaan-3 cleanly on July 14, 2023.",
            score=0.92,
        ),
        RawSearchResult(
            title="Local Daily Digest Space Brief",
            url="https://localpaper.example.com/wire/space-brief",
            snippet="BENGALURU (Reuters) - Spacecraft telemetry confirmed early orbital insertion after launch.",
            score=0.80,
        ),
    ]
    norm_wire, stats_wire = normalizer.normalize_results(
        claim_id=c.claim_id,
        raw_results=wire_raw,
        provider_name="mock",
        is_mock=False,
        claim_text=c.cleaned_claim,
    )
    assert stats_wire.syndicated_duplicates_flagged == 1
    flagged = [ev for ev in norm_wire if ev.is_syndicated_duplicate]
    assert len(flagged) == 1
    assert flagged[0].shared_origin_source is not None
    assert "Reuters" in flagged[0].shared_origin_source
    assert flagged[0].shared_origin_reason is not None

    # 3. Adversarial tests:
    # A. Missing qualifying context (animal-only study presented as human cure) -> NEVER SUPPORTING
    res_missing_ctx = _classify_single(
        "CureX is proven to eliminate tumors in humans.",
        "Laboratory research showed CureX reduced tumors in mice, and has not tested in humans.",
    )
    assert res_missing_ctx.classification == "CONTRADICTING"

    res_in_vitro = _classify_single(
        "Compound Y prevents viral infection.",
        "Early experiments confirmed Compound Y inhibited viral replication in vitro.",
    )
    assert res_in_vitro.classification == "NEUTRAL"
    assert "missing qualifying context" in res_in_vitro.classification_reason.lower()

    # B. Altered date on matching event -> CONTRADICTING
    res_altered_date = _classify_single(
        "India achieved its Chandrayaan-3 lunar soft landing on August 23, 2021.",
        "ISRO officially confirmed the Chandrayaan-3 lunar soft landing occurred on August 23, 2023.",
    )
    assert res_altered_date.classification == "CONTRADICTING"

    # C. Partial / attributed quotation without endorsement -> never SUPPORTING
    res_partial_quote = _classify_single(
        "Water boils at 50 degrees Celsius at standard sea level.",
        "A viral post claims water boils at 50 degrees Celsius at standard sea level, but critics say this contradicts physics.",
    )
    assert res_partial_quote.classification != "SUPPORTING"


def test_phase831_historical_report_compatibility_and_component_status(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "phase831_legacy.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        database_url=db_url,
        jwt_secret_key="phase831-legacy-report-secret-key-at-least-32",
        jwt_secret_configured=True,
        evidence_search_provider="mock",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Legacy Viewer",
                "email": "legacy@example.com",
                "password": "LegacyPass123",
            },
        )
        assert reg.status_code == 201
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        # 1. Single-claim saved report -> history detail marks not_applicable_single_claim
        single_res = client.post(
            "/api/v1/fact-check/analyze",
            headers=headers,
            json={"text": "Unemployment fell below 5 percent in the fourth quarter."},
        )
        assert single_res.status_code == 200
        single_id = single_res.json()["report_id"]
        assert single_res.json()["claims"][0]["component_analysis_status"] == "not_applicable_single_claim"

        single_hist = client.get(f"/api/v1/fact-check/history/{single_id}", headers=headers)
        assert single_hist.status_code == 200
        assert single_hist.json()["claims"][0]["component_analysis_status"] == "not_applicable_single_claim"
        assert single_hist.json()["claims"][0]["component_assessments"] == []

        # 2. Compound saved report -> live response has 'evaluated' components, while persisted snapshot marks unavailable_persisted_snapshot
        comp_res = client.post(
            "/api/v1/fact-check/analyze",
            headers=headers,
            json={
                "text": "Earth revolves around the Sun every 365.25 days, and the Sun revolves around the Earth every 24 hours."
            },
        )
        assert comp_res.status_code == 200
        comp_body = comp_res.json()
        assert comp_body["claims"][0]["component_analysis_status"] == "evaluated"
        assert len(comp_body["claims"][0]["component_assessments"]) == 2
        comp_id = comp_body["report_id"]

        comp_hist = client.get(f"/api/v1/fact-check/history/{comp_id}", headers=headers)
        assert comp_hist.status_code == 200
        hist_claim = comp_hist.json()["claims"][0]
        assert hist_claim["component_analysis_status"] == "unavailable_persisted_snapshot"
        assert hist_claim["component_assessments"] == []
        assert "saved snapshot" in (hist_claim["component_analysis_note"] or "").lower()
        assert "rerunning" in (hist_claim["component_analysis_note"] or "").lower()


def test_phase84_contextual_historical_beliefs_quotes_and_orbital_polarity() -> None:
    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()

    # A. Earth revolves around the Sun with historical-belief page + bulleted orbital page -> SUPPORTED
    earth_claim = extractor.extract("The Earth revolves around the Sun.")[0]
    raw_earth_sources = [
        RawSearchResult(
            title="Chapter 2: Reference Systems - Official Overview",
            url="https://official-agency.example.gov/reference-systems",
            snippet="Earth revolves in orbit around the Sun in 365 days, 6 hours, 9 minutes.",
            published_date="2024-01-10",
            score=0.92,
        ),
        RawSearchResult(
            title="Facts About Earth",
            url="https://official-agency.example.gov/earth/facts",
            snippet="Earth's axis of rotation is tilted 23.4 degrees with respect to the plane of Earth's orbit around the Sun.",
            published_date="2024-02-01",
            score=0.89,
        ),
        RawSearchResult(
            title="Planetary Energy Balance Curriculum Notes",
            url="https://observatory-portal.org/earth-energy",
            snippet="• Earth revolves around the Sun with its rotational axis tilted at 23.5 degrees to its orbit plane.",
            published_date="2023-09-12",
            score=0.85,
        ),
        RawSearchResult(
            title="Solar System Historical Overview",
            url="https://astronomy-archive.org/solar-system",
            snippet=(
                "Ancient observers believed that the Sun and all the other celestial bodies revolved around Earth. "
                "Astronomers gradually realized that the Earth-centered model did not account for the motions of the planets."
            ),
            published_date="2022-05-01",
            score=0.81,
        ),
    ]
    norm_earth, _ = normalizer.normalize_results(
        claim_id=earth_claim.claim_id,
        raw_results=raw_earth_sources,
        provider_name="tavily",
        is_mock=False,
        claim_text=earth_claim.cleaned_claim,
    )
    earth_assessed = analyzer.assess_claim(
        earth_claim, norm_earth, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert earth_assessed.verdict == "SUPPORTED"
    assert earth_assessed.contradicting_evidence == []
    assert earth_assessed.supporting_unique_publisher_count >= 2
    assert any(
        ev.evidence.normalized_domain == "observatory-portal.org"
        for ev in earth_assessed.supporting_evidence
    )
    assert any(
        ev.evidence.normalized_domain == "astronomy-archive.org"
        for ev in earth_assessed.neutral_evidence
    )

    # C. Explicit concessive correction of historical belief -> never CONTRADICTING
    concessive_res = _classify_single(
        "The Earth revolves around the Sun.",
        "Although ancient observers believed the Sun revolved around Earth, modern astronomy confirms Earth orbits the Sun.",
    )
    assert concessive_res.classification != "CONTRADICTING"
    assert concessive_res.classification == "SUPPORTING"

    # B. Sun revolves around Earth -> CONTRADICTED
    sun_claim = extractor.extract("The Sun revolves around the Earth.")[0]
    norm_sun, _ = normalizer.normalize_results(
        claim_id=sun_claim.claim_id,
        raw_results=[raw_earth_sources[0], raw_earth_sources[2]],
        provider_name="tavily",
        is_mock=False,
        claim_text=sun_claim.cleaned_claim,
    )
    sun_assessed = analyzer.assess_claim(
        sun_claim, norm_sun, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert sun_assessed.verdict == "CONTRADICTED"
    assert sun_assessed.contradicting_unique_publisher_count == 2

    # D. Source explicitly endorsing geocentric model as current fact -> CONTRADICTING
    geo_endorse_res = _classify_single(
        "The Earth revolves around the Sun.",
        "Modern observations confirm that the Sun revolves around Earth every year.",
    )
    assert geo_endorse_res.classification == "CONTRADICTING"

    # E. Negated scientific claims
    neg_earth = _classify_single(
        "The Earth does not revolve around the Sun.",
        "Earth revolves in orbit around the Sun once every year.",
    )
    assert neg_earth.classification == "CONTRADICTING"

    neg_sun = _classify_single(
        "The Sun does not revolve around Earth.",
        "Earth orbits the Sun while the Sun stays near the solar system center and does not orbit Earth.",
    )
    assert neg_sun.classification == "SUPPORTING"

    # F. Quoted and attributed misconceptions -> NEUTRAL
    quoted_res = _classify_single(
        "The Earth revolves around the Sun.",
        'A viral rumor claimed "the Sun revolves around Earth every day" without citing any evidence.',
    )
    assert quoted_res.classification == "NEUTRAL"
    assert quoted_res.classification != "CONTRADICTING"

    # J. Insufficient / hypothetical / unrelated rotational context -> NEUTRAL
    hyp_res = _classify_single(
        "The Earth revolves around the Sun.",
        "What if the Sun revolved around Earth instead of Earth orbiting the Sun?",
    )
    assert hyp_res.classification == "NEUTRAL"


def test_phase84_publisher_independence_dedup_syndication_and_ssrf_logging(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging
    from backend.app.services.evidence.evidence_normalizer import finalize_domain_independence
    from backend.app.services.evidence.search_provider import validate_external_url_with_reason

    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()
    claim = extractor.extract("The Earth revolves around the Sun.")[0]

    # G. Multiple NASA pages across subdomains -> 5 items, 1 unique publisher, shared identity note
    nasa_items = [
        (
            "Facts About Earth",
            "https://science.nasa.gov/earth/facts",
            "Earth's axis of rotation is tilted 23.4 degrees relative to its orbital plane as Earth revolves around the Sun.",
        ),
        (
            "Chapter 2: Reference Systems",
            "https://science.nasa.gov/chapter-2",
            "Heliocentric orbital mechanics describe Earth completing a revolution around the Sun every 365 days and 6 hours.",
        ),
        (
            "Solar System Overview",
            "https://www.nasa.gov/solar-system/overview",
            "In our planetary neighborhood, Earth orbits the Sun at roughly one astronomical unit distance across elliptical geometry.",
        ),
        (
            "Earth Energy Budget Research Note",
            "https://www.giss.nasa.gov/research/orbit",
            "Seasonal solar insolation shifts because Earth revolves around the Sun while maintaining axial tilt toward Polaris.",
        ),
        (
            "In-Depth Planetary Guide",
            "https://solarsystem.nasa.gov/planets/earth/in-depth",
            "Gravitational attraction binds Earth along a stable path around the Sun across consecutive calendar cycles.",
        ),
    ]
    raw_nasa = [
        RawSearchResult(
            title=title,
            url=url,
            snippet=snippet,
            published_date="2024-03-01",
            score=0.95 - idx * 0.03,
        )
        for idx, (title, url, snippet) in enumerate(nasa_items)
    ]
    norm_nasa, _ = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw_nasa,
        provider_name="tavily",
        is_mock=False,
        claim_text=claim.cleaned_claim,
    )
    norm_nasa = finalize_domain_independence(norm_nasa)
    nasa_assessed = analyzer.assess_claim(
        claim, norm_nasa, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert nasa_assessed.total_source_count == 5
    assert nasa_assessed.unique_publisher_count == 1
    assert nasa_assessed.supporting_unique_publisher_count == 1
    assert nasa_assessed.contradicting_unique_publisher_count == 0
    assert nasa_assessed.evidence_strength == "moderate"
    assert all(
        "share the same publisher identity" in (ev.evidence.independence_note or "")
        for ev in nasa_assessed.supporting_evidence
    )

    # H & I. Duplicate URLs (http/https + tracking params), syndicated wire copies, and independent publishers
    raw_mixed_pub = [
        RawSearchResult(
            title="NASA Earth Orbit Summary",
            url="https://science.nasa.gov/earth/orbit-summary?utm_source=test",
            snippet="Earth revolves around the Sun once per year.",
            published_date="2024-03-01",
            score=0.95,
        ),
        RawSearchResult(
            title="NASA Earth Orbit Summary Duplicate HTTP",
            url="http://www.science.nasa.gov/earth/orbit-summary/",
            snippet="Earth revolves around the Sun once per year.",
            published_date="2024-03-01",
            score=0.80,
        ),
        RawSearchResult(
            title="Global Science Digest Report on Planetary Orbits",
            url="https://apnews.com/article/earth-sun-orbit",
            snippet="Planetary dynamics show Earth revolves around the Sun along an elliptical orbit.",
            published_date="2024-03-02",
            score=0.90,
        ),
        RawSearchResult(
            title="Global Science Digest Report on Planetary Orbits",
            url="https://regional-mirror.example.net/reprint/earth-sun-orbit",
            snippet="(AP) - Planetary dynamics show Earth revolves around the Sun along an elliptical orbit.",
            published_date="2024-03-02",
            score=0.82,
        ),
        RawSearchResult(
            title="Unrelated Discredited Claim Editorial",
            url="https://tabloid.example.org/sun-orbit-earth",
            snippet="Modern bloggers confirm that the Sun revolves around Earth daily.",
            published_date="2024-03-03",
            score=0.70,
        ),
    ]
    norm_multi, norm_stats = normalizer.normalize_results(
        claim_id=claim.claim_id,
        raw_results=raw_mixed_pub,
        provider_name="tavily",
        is_mock=False,
        claim_text=claim.cleaned_claim,
    )
    multi_assessed = analyzer.assess_claim(
        claim, norm_multi, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert norm_stats.duplicate_urls_removed == 1
    assert norm_stats.syndicated_duplicates_flagged == 1
    assert multi_assessed.total_source_count == 4
    assert multi_assessed.unique_publisher_count == 4
    assert multi_assessed.supporting_unique_publisher_count == 2  # excludes syndicated regional-mirror
    assert multi_assessed.contradicting_unique_publisher_count == 1

    # K. SSRF protection rejects unsafe URLs cleanly with sanitized diagnostic warnings
    caplog.clear()
    search_logger = logging.getLogger("veriscope.evidence.search")
    monkeypatch.setattr(search_logger, "disabled", False)
    search_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level("WARNING", logger="veriscope.evidence.search"):
            bad_urls = [
                "http://127.0.0.1/secret",
                "http://localhost:8000/api",
                "https://169.254.169.254/latest/meta-data/",
                "http://internal-service.local/data",
                "https://user:supersecretpassword@example.com/path?token=abc",
                "file:///etc/passwd",
            ]
            for bad_url in bad_urls:
                ok, clean_u, dom, reason = validate_external_url_with_reason(bad_url, resolve_dns=False)
                assert ok is False
                assert clean_u is None
                assert dom is None
                assert reason is not None
    finally:
        search_logger.removeHandler(caplog.handler)
    assert "supersecretpassword" not in caplog.text
    assert "token=abc" not in caplog.text
    assert "disallowed_ip_address" in caplog.text
    assert "embedded_credentials" in caplog.text


def test_phase84_historical_reports_remain_readable_and_preserved(tmp_path: Path) -> None:
    db_file = tmp_path / "phase84_history.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        database_url=db_url,
        jwt_secret_key="phase84-history-preservation-secret-key-32",
        jwt_secret_configured=True,
        evidence_search_provider="mock",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "History Inspector",
                "email": "history84@example.com",
                "password": "HistoryPass84",
            },
        )
        assert reg.status_code == 201
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        # Submit same claim twice cleanly -> two distinct report IDs preserved in history
        first = client.post(
            "/api/v1/fact-check/analyze",
            headers=headers,
            json={"text": "The state education budget increased by 4 percent this fiscal year."},
        )
        second = client.post(
            "/api/v1/fact-check/analyze",
            headers=headers,
            json={"text": "The state education budget increased by 4 percent this fiscal year."},
        )
        assert first.status_code == 200 and second.status_code == 200
        assert first.json()["report_id"] != second.json()["report_id"]

        hist_list = client.get("/api/v1/fact-check/history", headers=headers)
        assert hist_list.status_code == 200
        assert hist_list.json()["total"] == 2

        detail = client.get(f"/api/v1/fact-check/history/{first.json()['report_id']}", headers=headers)
        assert detail.status_code == 200
        c0 = detail.json()["claims"][0]
        assert c0["unique_publisher_count"] >= 1
        assert c0["supporting_unique_publisher_count"] >= 1
        assert c0["contradicting_unique_publisher_count"] >= 1


def test_phase841_contrastive_exclusion_replica_scope_and_weak_date_guards() -> None:
    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()

    # 1. Geographic location + replica trap + contrastive "Paris, France, not Berlin, Germany" -> CONTRADICTED
    eiffel_claim = extractor.extract("The Eiffel Tower is located in Berlin, Germany.")[0]
    eiffel_raw = [
        RawSearchResult(
            title="Copies, replicas and reproductions of the Eiffel Tower in Germany",
            url="https://landmarks.example.org/eiffel-replicas",
            snippet="Replica of Berlin Germany has several copies of the Eiffel Tower on its territory.",
            published_date="2024-01-01",
            score=0.90,
        ),
        RawSearchResult(
            title='FALSE: "The Eiffel Tower is located in Berlin, Germany."',
            url="https://geo-factcheck.example.org/eiffel-berlin",
            snippet='> “The Eiffel Tower is located in Berlin, Germany.” TL;DR The iconic Eiffel Tower is located in Paris, France, not Berlin, Germany.',
            published_date="2025-02-01",
            score=0.88,
        ),
    ]
    eiffel_norm, _ = normalizer.normalize_results(
        claim_id=eiffel_claim.claim_id,
        raw_results=eiffel_raw,
        provider_name="tavily",
        is_mock=False,
        claim_text=eiffel_claim.cleaned_claim,
    )
    eiffel_assessed = analyzer.assess_claim(
        eiffel_claim, eiffel_norm, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert eiffel_assessed.verdict == "CONTRADICTED"
    assert eiffel_assessed.supporting_evidence == []

    # 2. Different-object + contrastive negation ("bacterial infections – not viral infections") -> CONTRADICTED
    abx_res = _classify_single(
        "Antibiotics cure all viral infections.",
        "Antibiotics can cure bacterial infections – not viral infections.",
    )
    assert abx_res.classification == "CONTRADICTING"

    abx_only_bact = _classify_single(
        "Antibiotics cure all viral infections.",
        "Antibiotics can cure bacterial infections effectively.",
    )
    assert abx_only_bact.classification != "SUPPORTING"

    # 3. Historical year 1892 + bracketed citation [1] + month-day must not invent conflict or weak 2-token support
    obscure_claim = extractor.extract("An unindexed obscure committee met in 1892.")[0]
    obscure_raw = [
        RawSearchResult(
            title="National Archives Unindexed Passenger Lists",
            url="https://archives.gov/passenger-lists",
            snippet="To search unindexed passenger lists through 1892, you must supply port of entry and vessel name.",
            published_date="2023-01-01",
            score=0.80,
        ),
        RawSearchResult(
            title="1892 New York State Election",
            url="https://encyclopedia.example.org/1892-ny",
            snippet="The Republican State Committee met on October 11 at the Fifth Avenue Hotel [1].",
            published_date="2023-01-01",
            score=0.75,
        ),
    ]
    obscure_norm, _ = normalizer.normalize_results(
        claim_id=obscure_claim.claim_id,
        raw_results=obscure_raw,
        provider_name="tavily",
        is_mock=False,
        claim_text=obscure_claim.cleaned_claim,
    )
    obscure_assessed = analyzer.assess_claim(
        obscure_claim, obscure_norm, provider_status="ok", provider_name="tavily", is_mock=False
    )
    assert obscure_assessed.verdict == "INSUFFICIENT_EVIDENCE"
    assert obscure_assessed.contradicting_evidence == []


def test_phase85_claim_coverage_ten_claims_and_skip_tracking() -> None:
    extractor = HeuristicClaimExtractor()

    eight_claims = " ".join(
        [
            "The Earth revolves around the Sun.",
            "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
            "The Pacific Ocean is the largest ocean on Earth.",
            "India gained independence from British rule in 1947.",
            "The United States consists of 50 states.",
            "The U.S. Constitution was signed in 1787.",
            "Barack Obama was the 44th President of the United States.",
            "Federal minimum wage is $7.25 per hour.",
        ]
    )
    cov8 = extractor.extract_with_coverage(eight_claims, max_claims=10)
    assert cov8.submitted_claim_count == 8
    assert cov8.extracted_claim_count == 8
    assert cov8.skipped_claims == []
    assert cov8.truncated is False

    twelve_plus_dup = " ".join(
        [f"Statement number {i} reports distinct regional census metric {10 + i}%." for i in range(1, 13)]
        + ["Statement number 1 reports distinct regional census metric 11%."]
    )
    cov12 = extractor.extract_with_coverage(twelve_plus_dup, max_claims=10)
    assert cov12.submitted_claim_count == 13
    assert cov12.extracted_claim_count == 10
    assert cov12.truncated is True
    statuses = [s.status for s in cov12.skipped_claims]
    assert statuses.count("skipped_duplicate") == 1
    assert statuses.count("skipped_limit_exceeded") == 2


def test_phase85_numerical_semantic_composition_and_edge_cases() -> None:
    from backend.app.services.evidence.claim_extractor import (
        classify_claim_topic,
        split_compound_claim_components,
    )
    from backend.app.services.evidence.reliability_assessment import detect_missing_context_restriction
    from backend.app.services.evidence.source_credibility import assess_source_credibility

    extractor = HeuristicClaimExtractor()
    normalizer = EvidenceNormalizer()
    analyzer = EvidenceAnalyzer()

    # 1. Compound grammatical structure ("consists of Senate and House") must not split dangling NP
    congress_claim = "The United States Congress consists of the Senate and the House of Representatives."
    assert len(split_compound_claim_components(congress_claim)) == 1
    res_cong = _classify_single(
        congress_claim,
        "The United States Congress is a bicameral legislature consisting of the Senate and the House of Representatives.",
    )
    assert res_cong.classification == "SUPPORTING"

    # 2. Numerical conflict ("75 states" vs "50 states") + map caption rejection
    states_75 = _classify_single("The United States consists of 75 states.", "The United States consists of 50 states.")
    assert states_75.classification == "CONTRADICTING"
    map_caption = _classify_single("The United States consists of 75 states.", "A map showing the United States.")
    assert map_caption.classification != "SUPPORTING"

    # 3. Context-aware federal minimum wage ($7.25) vs tipped subminimum wage ($2.13)
    wage_ok = _classify_single(
        "The federal minimum wage in the United States is $7.25 per hour.",
        "The federal minimum wage is $7.25 per hour under the Fair Labor Standards Act, while tipped employees receive a cash wage of $2.13 per hour.",
    )
    assert wage_ok.classification == "SUPPORTING"
    wage_bad = _classify_single(
        "The federal minimum wage in the United States is $15.00 per hour.",
        "The federal minimum wage is $7.25 per hour effective since July 2009.",
    )
    assert wage_bad.classification == "CONTRADICTING"

    # 4. Archival document copy guard ("original copy of the Constitution" != landmark replica)
    assert (
        detect_missing_context_restriction(
            "The U.S. Constitution was signed in 1787.",
            "The National Archives preserves the original copy of the United States Constitution signed in 1787.",
        )
        is None
    )

    # 5. Abolition vs ongoing collection ("abolished all federal income taxes" vs IRS collects taxes)
    tax_res = _classify_single(
        "The United States abolished all federal income taxes in 1995.",
        "The Internal Revenue Service collects trillions of dollars in federal income taxes annually.",
    )
    assert tax_res.classification == "CONTRADICTING"

    # 6. Ordinal presidency matching
    obama_ok = _classify_single(
        "Barack Obama was the 44th President of the United States.",
        "Barack Obama served as the 44th President of the United States from 2009 to 2017.",
    )
    assert obama_ok.classification == "SUPPORTING"
    obama_bad = _classify_single(
        "Barack Obama was the 45th President of the United States.",
        "Barack Obama served as the 44th President of the United States from 2009 to 2017.",
    )
    assert obama_bad.classification == "CONTRADICTING"

    # 7. Gov/history topic routing & social downranking
    gov_topic = classify_claim_topic("The U.S. Constitution was signed in 1787.")
    assert gov_topic.topic == "government_law_history"
    assert "archives.gov" in gov_topic.recommended_domains

    social_cred = assess_source_credibility(
        raw_domain="reddit.com",
        url="https://reddit.com/r/history/comments/123",
        title="Random thread",
        excerpt="Some post text",
        publication_date=None,
        author=None,
        is_mock=False,
    )
    gov_cred = assess_source_credibility(
        raw_domain="archives.gov",
        url="https://www.archives.gov/founding-docs/constitution",
        title="The Constitution of the United States: Full Text",
        excerpt="Original signed Constitution text at National Archives.",
        publication_date="2024-01-01",
        author=None,
        is_mock=False,
    )
    assert social_cred.priority_boost < 0
    assert gov_cred.priority_boost > social_cred.priority_boost


def test_phase85_evidence_batch_endpoint_partial_failure_and_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.services.evidence.fact_check_service import FactCheckService

    db_url = _migrate_sqlite_db(tmp_path / "phase85_batch.sqlite")

    class BatchMockProvider:
        name = "tavily"
        is_mock = False

        def search_domains(
            self,
            query: str,
            *,
            include_domains: list[str] | tuple[str, ...],
            max_results: int = 5,
        ) -> SearchProviderResponse:
            return self.search(query, max_results=max_results, include_domains=include_domains)

        def search(
            self,
            query: str,
            max_results: int = 5,
            include_domains: list[str] | tuple[str, ...] | None = None,
        ) -> SearchProviderResponse:
            q_low = query.lower()
            if "trigger" in q_low:
                raise RuntimeError("Simulated upstream timeout for item")
            if "boiling" in q_low or "100" in q_low:
                return SearchProviderResponse(
                    provider_name="tavily",
                    is_mock=False,
                    status="ok",
                    results=[
                        RawSearchResult(
                            title="Water Boiling Point",
                            url="https://www.nist.gov/water-boiling",
                            snippet="Pure water boils at 100 degrees Celsius at standard atmospheric pressure.",
                            published_date="2024-01-01",
                            score=0.95,
                        )
                    ],
                )
            return SearchProviderResponse(
                provider_name="tavily",
                is_mock=False,
                status="ok",
                results=[
                    RawSearchResult(
                        title="U.S. Congress Structure",
                        url="https://www.congress.gov/bicameral",
                        snippet="The United States Congress is bicameral, consisting of the Senate and the House of Representatives.",
                        published_date="2024-02-01",
                        score=0.92,
                    )
                ],
            )

    app = create_app(
        BackendSettings(
            environment="development",
            database_url=db_url,
            jwt_secret_key="phase85-batch-test-secret-key-at-least-32-chars",
            evidence_batch_max_concurrency=2,
        )
    )
    with TestClient(app) as client:
        app.state.fact_check_service = FactCheckService(
            app.state.settings,
            provider=BatchMockProvider(),
            resolve_dns=False,
        )
        headers = _register_headers(client, "batch_user@example.com")

        res = client.post(
            "/api/v1/fact-check/batch",
            headers=headers,
            json={
                "items": [
                    "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
                    "   ",
                    "This item should trigger_error upstream cleanly.",
                    "The United States Congress consists of the Senate and the House of Representatives.",
                ],
                "include_ml_comparison": False,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["total_requested"] == 4
        assert body["completed_count"] == 2
        assert body["invalid_count"] == 1
        assert body["failed_count"] == 1
        assert body["persisted_count"] == 2
        assert body["total_provider_requests_used"] >= 2
        assert body["items"][0]["index"] == 0
        assert body["items"][0]["status"] == "completed"
        assert body["items"][0]["report"]["analysis_type"] == "evidence_batch"
        assert body["items"][0]["report"]["batch_id"] == body["batch_id"]
        assert body["items"][0]["report"]["completeness_status"] in ("complete", "unverified", "partial_support_incomplete")
        assert body["items"][1]["index"] == 1
        assert body["items"][1]["status"] == "invalid_input"
        assert body["items"][2]["index"] == 2
        assert body["items"][2]["status"] == "failed"
        assert "timeout" in (body["items"][2]["error"] or "").lower()
        assert body["items"][3]["index"] == 3
        assert body["items"][3]["report"]["overall_verdict"] == "SUPPORTED"

        # History endpoint exposes analysis_type, batch_id, and search filters
        hist = client.get("/api/v1/fact-check/history?analysis_type=evidence_batch&search=Congress", headers=headers)
        assert hist.status_code == 200
        h_body = hist.json()
        assert h_body["total"] == 1
        assert h_body["items"][0]["batch_id"] == body["batch_id"]
        assert h_body["items"][0]["batch_index"] == 3


def test_phase851_p0_entity_ordinal_duration_rebuttal_and_geographic_fixes() -> None:
    # D01: Strict entity & event alignment (Zorvex Scientific Council vs NASA Pluto "too slowly to be an asteroid")
    zorvex = _assess_snippets(
        "An organization named Zorvex Scientific Council discovered a new planet in 1892.",
        [
            (
                "https://science.nasa.gov/dwarf-planets/pluto/",
                "In 1930, Clyde Tombaugh discovered a new planet called Pluto, which moved too slowly to be an asteroid.",
            ),
            (
                "https://britannica.com/science/planet",
                "Ancient observers tracked planets visible in the night sky centuries ago.",
            ),
        ],
    )
    assert zorvex.verdict == "INSUFFICIENT_EVIDENCE"
    assert zorvex.contradicting_evidence == []
    assert any("Zorvex Scientific Council" in ev.classification_reason for ev in zorvex.neutral_evidence)

    # Unseen D01 entity isolation ("Helios Lunar Foundation" vs unrelated Mars discovery)
    helios = _assess_snippets(
        "A consortium named Helios Lunar Foundation built a telescope in 1911.",
        [
            (
                "https://observatory.example.org/history",
                "In 1924, Edwin Hubble used a telescope to prove galaxies exist beyond the Milky Way.",
            ),
        ],
    )
    assert helios.verdict == "INSUFFICIENT_EVIDENCE"

    # D02: Context-aware ordinal binding (demographic first vs 44th overall succession)
    obama = _assess_snippets(
        "Barack Obama served as the 44th president of the United States.",
        [
            (
                "https://whitehouse.gov/about-the-white-house/presidents/barack-obama/",
                "Barack Obama was the first African-American elected president. Obama was inaugurated as the 44th president of the United States.",
            ),
        ],
    )
    assert obama.verdict == "SUPPORTED"
    assert obama.contradicting_evidence == []

    # Conflicting overall succession still triggers CONTRADICTED, while unseen subgroup first stays NEUTRAL
    obama_wrong = _classify_single(
        "Barack Obama served as the 45th president of the United States.",
        "Barack Obama was inaugurated as the 44th president of the United States.",
    )
    assert obama_wrong.classification == "CONTRADICTING"
    unseen_subgroup = _classify_single(
        "Sandra Day O'Connor served as the 102nd Justice of the Supreme Court.",
        "Sandra Day O'Connor was the first woman appointed to the Supreme Court.",
    )
    assert unseen_subgroup.classification != "CONTRADICTING"

    # D03: Duration & Constitutional legal-language normalization (with cross-sentence pronoun resolution)
    term_res = _assess_snippets(
        "The president of the United States is elected for a four-year term.",
        [
            (
                "https://archives.gov/founding-docs/constitution-transcript",
                "Article II, Section 1: The executive Power shall be vested in a President of the United States of America. "
                "He shall hold his Office during the Term of four Years.",
            ),
        ],
    )
    assert term_res.verdict == "SUPPORTED"
    # Forty-eight months equivalence and age-requirement separation ("thirty five years")
    term_months = _classify_single(
        "A governor is elected for a 4-year term.",
        "The governor serves a term of forty-eight months and must be at least thirty-five years of age.",
    )
    assert term_months.classification == "SUPPORTING"

    # D04: Legal/IRS rebuttal selected over disputed taxpayer contention ("Contention:" prefix ignored)
    tax_rebuttal = _assess_snippets(
        "The United States has abolished all federal income taxes.",
        [
            (
                "https://www.irs.gov/privacy-disclosure/the-truth-about-frivolous-tax-arguments",
                "Contention: Federal income taxes were abolished and taxpayers are not subject to tax. "
                "The Law: The IRS and federal courts have uniformly rejected this frivolous argument, confirming federal income tax remains constitutional and enforceable.",
            ),
        ],
    )
    assert tax_rebuttal.verdict == "CONTRADICTED"
    reason_lower = tax_rebuttal.contradicting_evidence[0].classification_reason.lower()
    assert "uniformly rejected" in reason_lower or "remains constitutional" in reason_lower
    assert "contention:" not in reason_lower

    # D05: Geographic contradiction with comparison ("Brandenburg Gate in Berlin... and Eiffel Tower in Paris, France") + replica separation
    eiffel = _assess_snippets(
        "The Eiffel Tower is located in Berlin, Germany.",
        [
            (
                "https://comparison.example.org/landmarks",
                "The Brandenburg Gate in Berlin, Germany, and the Eiffel Tower in Paris, France, are famous landmarks.",
            ),
            (
                "https://landmarks.example.org/replicas",
                "Several small replicas of the Eiffel Tower appear in exhibitions across Germany.",
            ),
        ],
    )
    assert eiffel.verdict == "CONTRADICTED"
    assert eiffel.supporting_evidence == []


def test_phase851_p1_debt_semantic_credibility_partial_ssrf_and_benchmarks(
    tmp_path: Path,
) -> None:
    from backend.app.services.evidence.evidence_normalizer import EvidenceNormalizer
    from backend.app.services.evidence.search_provider import validate_http_redirect_url
    from backend.app.services.evidence.source_credibility import assess_source_credibility

    # D06: Financial national debt (1835 historical vs current debt vs budget deficit)
    debt_hist = _assess_snippets(
        "The United States government has completely eliminated its national debt.",
        [
            (
                "https://history.example.org/1835-debt",
                "In 1835, President Andrew Jackson briefly paid off the national debt of the United States.",
            ),
        ],
    )
    assert debt_hist.verdict == "INSUFFICIENT_EVIDENCE"

    debt_current = _assess_snippets(
        "The United States government has completely eliminated its national debt.",
        [
            (
                "https://fiscaldata.treasury.gov/americas-finance-guide/national-debt/",
                "The U.S. national debt exceeds $36 trillion as total public debt outstanding remains active.",
            ),
        ],
    )
    assert debt_current.verdict == "CONTRADICTED"

    # D07: Constitutional Congress composition ("shall consist of") & NASA Earth orbiting Sun
    cong = _classify_single(
        "The United States Congress consists of the Senate and the House of Representatives.",
        "All legislative Powers herein granted shall be vested in a Congress of the United States, which shall consist of a Senate and House of Representatives.",
    )
    assert cong.classification == "SUPPORTING"

    nasa_earth = _classify_single(
        "The Earth revolves around the Sun.",
        "Earth is one of the planets orbiting the Sun. Unrelated funding for distant deep-space probes was $400 million.",
    )
    assert nasa_earth.classification == "SUPPORTING"

    # D08: Document-level credibility (LoC book description & NASA educational materials -> secondary)
    loc_book = assess_source_credibility(
        raw_domain="www.loc.gov",
        url="https://www.loc.gov/catdir/enhancements/fy1204/2011041234-d.html",
        title="Publisher description for National Geographic Eyewitness to Space",
        excerpt="Book description and bibliographic summary for a National Geographic reference volume.",
        publication_date="2020-05-01",
        author=None,
        is_mock=False,
    )
    assert loc_book.source_tier == "secondary"

    nasa_edu = assess_source_credibility(
        raw_domain="www.nasa.gov",
        url="https://www.nasa.gov/learning-resources/for-kids-and-students/what-is-earth/",
        title="What Is Earth? Educational Resources for Classroom Teachers",
        excerpt="Lesson plan and educational material introducing planets for students.",
        publication_date="2023-03-01",
        author=None,
        is_mock=False,
    )
    assert nasa_edu.source_tier == "secondary"

    # D09: Partial verification aggregation (Earth revolves SUPPORTED + Zorvex INSUFFICIENT_EVIDENCE)
    from backend.app.services.evidence.fact_check_service import FactCheckService

    class PartialMockProvider(SearchProvider):
        name = "tavily"
        is_mock = False

        def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
            q_low = query.lower()
            if "zorvex" in q_low:
                return SearchProviderResponse(
                    provider_name="tavily",
                    is_mock=False,
                    status="ok",
                    results=[
                        RawSearchResult(
                            title="Pluto Discovery",
                            url="https://science.nasa.gov/pluto",
                            snippet="In 1930, Clyde Tombaugh discovered Pluto, which moved too slowly to be an asteroid.",
                            published_date="2024-01-01",
                            score=0.9,
                        )
                    ],
                )
            return SearchProviderResponse(
                provider_name="tavily",
                is_mock=False,
                status="ok",
                results=[
                    RawSearchResult(
                        title="Earth Orbit Overview",
                        url="https://science.nasa.gov/earth/facts/",
                        snippet="Official mission data confirms Earth orbits the Sun once every 365.25 days.",
                        published_date="2024-02-01",
                        score=0.95,
                    )
                ],
            )

    app = create_app(
        BackendSettings(environment="development", database_url=None)
    )
    svc = FactCheckService(app.state.settings, provider=PartialMockProvider(), resolve_dns=False)
    rep = svc.analyze(
        text="The Earth revolves around the Sun. An organization named Zorvex Scientific Council discovered a new planet in 1892.",
        client_key="test:d09",
        include_ml_comparison=False,
    )
    assert rep.coverage is not None
    assert rep.coverage.submitted_count == 2
    assert rep.coverage.extracted_count == 2
    assert rep.coverage.evaluated_count == 2
    assert rep.coverage.skipped_count == 0
    assert rep.coverage.coverage_percentage == 100.0
    assert rep.claims[0].verdict == "SUPPORTED"
    assert rep.claims[1].verdict == "INSUFFICIENT_EVIDENCE"
    assert rep.completeness_status == "partial_support_incomplete"

    # D13: SSRF diagnostic categorization (DNS failure vs blocked host vs private IP vs redirect)
    normalizer = EvidenceNormalizer()
    _, stats = normalizer.normalize_results(
        claim_id="test-ssrf",
        raw_results=[
            RawSearchResult(title="Bad Scheme", url="ftp://example.com/file", snippet="bad"),
            RawSearchResult(title="Loopback", url="http://127.0.0.1/admin", snippet="bad"),
            RawSearchResult(title="Metadata", url="http://169.254.169.254/latest/meta-data", snippet="bad"),
            RawSearchResult(title="Internal Host", url="https://db.internal/secrets", snippet="bad"),
            RawSearchResult(title="Valid", url="https://www.nasa.gov/earth", snippet="Valid article content here."),
        ],
        provider_name="tavily",
        is_mock=False,
        resolve_dns=False,
    )
    assert stats.invalid_urls_filtered == 4
    assert stats.url_rejection_breakdown.get("unsupported_scheme") == 1
    assert stats.url_rejection_breakdown.get("private_or_reserved_ip") == 2
    assert stats.url_rejection_breakdown.get("blocked_hostname") == 1

    redir_ok, _, redir_reason = validate_http_redirect_url("http://169.254.169.254/latest/meta-data")
    assert redir_ok is False
    assert redir_reason == "disallowed_ip_address"


def test_phase851_complete_benchmark_matrix_and_location_reformulation() -> None:
    from backend.app.services.evidence.fact_check_service import FactCheckService

    # Benchmark #5: Mars has two natural satellites (written number + entity count)
    mars = _assess_snippets(
        "Mars has two natural satellites.",
        [
            (
                "https://science.nasa.gov/mars/moons/",
                "Official NASA overview confirms Mars has two small natural satellites named Phobos and Deimos.",
            )
        ],
    )
    assert mars.verdict == "SUPPORTED"

    # Benchmark #6: Pacific Ocean largest ocean on Earth
    pacific = _assess_snippets(
        "The Pacific Ocean is the largest ocean on Earth.",
        [
            (
                "https://oceanservice.noaa.gov/facts/biggestocean.html",
                "NOAA records confirm the Pacific Ocean is the largest and deepest ocean on Earth.",
            )
        ],
    )
    assert pacific.verdict == "SUPPORTED"

    # Benchmark #11: "has 75 states" vs "50 states and 5 territories" (territory count separated from state count)
    states_75 = _assess_snippets(
        "The United States has 75 states.",
        [
            (
                "https://www.usa.gov/states-and-territories",
                "The United States consists of 50 states, a federal district, and 5 major territories.",
            )
        ],
    )
    assert states_75.verdict == "CONTRADICTED"
    assert "50 states" in states_75.contradicting_evidence[0].classification_reason

    # Benchmark #13: Constitution signed in 1787 (with archival copy guard)
    const_1787 = _assess_snippets(
        "The United States Constitution was signed in 1787.",
        [
            (
                "https://www.archives.gov/founding-docs/constitution",
                "Delegates signed the original copy of the United States Constitution on September 17, 1787.",
            )
        ],
    )
    assert const_1787.verdict == "SUPPORTED"

    # D06: Annual budget deficit does NOT falsely establish or contradict national debt elimination on its own
    deficit_only = _assess_snippets(
        "The United States government has completely eliminated its national debt.",
        [
            (
                "https://www.cbo.gov/topics/budget",
                "The federal budget deficit is projected at $1.7 trillion for the fiscal year.",
            )
        ],
    )
    assert deficit_only.verdict == "INSUFFICIENT_EVIDENCE"

    # D05: Bounded neutral query reformulation (max 1 extra call when initial retrieval is insufficient)
    class LocReformProvider(SearchProvider):
        name = "tavily"
        is_mock = False

        def __init__(self) -> None:
            self.queries: list[str] = []

        def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
            self.queries.append(query)
            if "berlin" in query.lower():
                return SearchProviderResponse(
                    provider_name="tavily",
                    is_mock=False,
                    status="ok",
                    results=[
                        RawSearchResult(
                            title="Replicas in Germany",
                            url="https://landmarks.example.org/berlin-replicas",
                            snippet="Miniatures and replicas of famous European monuments are displayed across Germany.",
                            published_date="2024-01-01",
                            score=0.7,
                        )
                    ],
                )
            return SearchProviderResponse(
                provider_name="tavily",
                is_mock=False,
                status="ok",
                results=[
                    RawSearchResult(
                        title="Eiffel Tower - Official Site",
                        url="https://www.toureiffel.paris/en",
                        snippet="The Eiffel Tower stands on the Champ de Mars in Paris, France.",
                        published_date="2024-03-01",
                        score=0.95,
                    )
                ],
            )

    provider = LocReformProvider()
    app = create_app(BackendSettings(environment="development", database_url=None))
    svc = FactCheckService(app.state.settings, provider=provider, resolve_dns=False)
    rep = svc.analyze(
        text="The Eiffel Tower is located in Berlin, Germany.",
        client_key="test:d05-reform",
        include_ml_comparison=False,
    )
    assert rep.overall_verdict == "CONTRADICTED"
    assert len(provider.queries) == 2
    assert "location country city" in provider.queries[1].lower()
    assert rep.coverage is not None
    assert rep.coverage.provider_requests_used == 2


def test_phase852_historical_milestones_financial_metrics_and_numeric_operators() -> None:
    # 1. Historical milestone separation & coordinated subject inheritance (Constitution 1787/1788/1789)
    congress_excerpt = (
        "# U.S. Founding Documents A Century of Lawmaking - ## The Constitution Constitution "
        "Written in 1787, ratified in 1788, and in operation since 1789, the U.S. Constitution is "
        "the world's longest surviving written charter of government."
    )
    const_written = _assess_snippets(
        "The United States Constitution was written in 1787.",
        [("https://www.congress.gov/founding-documents", congress_excerpt)],
    )
    assert const_written.verdict == "SUPPORTED"
    assert len(const_written.contradicting_evidence) == 0

    const_ratified = _assess_snippets(
        "The United States Constitution was ratified in 1788.",
        [("https://www.congress.gov/founding-documents", congress_excerpt)],
    )
    assert const_ratified.verdict == "SUPPORTED"

    const_wrong_written_year = _assess_snippets(
        "The United States Constitution was written in 1789.",
        [("https://www.congress.gov/founding-documents", congress_excerpt)],
    )
    assert const_wrong_written_year.verdict == "CONTRADICTED"

    # Writing vs signing are distinct milestone categories
    const_signed_mismatch = _assess_snippets(
        "The United States Constitution was signed in 1787.",
        [("https://archives.example.gov/charter", "The Constitution was written in 1787 and ratified in 1788.")],
    )
    assert const_signed_mismatch.verdict == "INSUFFICIENT_EVIDENCE"

    # Company founding vs incorporation & product announcement vs release & unrelated neighbor date
    co_excerpt = "Acme Robotics was founded in 2010 and incorporated in 2012. Neighboring Factory B opened in 2015."
    assert _assess_snippets("Acme Robotics was founded in 2010.", [("https://sec.example.gov/acme", co_excerpt)]).verdict == "SUPPORTED"
    assert _assess_snippets("Acme Robotics was incorporated in 2012.", [("https://sec.example.gov/acme", co_excerpt)]).verdict == "SUPPORTED"

    prod_excerpt = "Gadget X was announced in 2022 and released in 2023."
    assert _assess_snippets("Gadget X was released in 2023.", [("https://press.example.com/gx", prod_excerpt)]).verdict == "SUPPORTED"
    assert _assess_snippets("Gadget X was announced in 2023.", [("https://press.example.com/gx", prod_excerpt)]).verdict == "CONTRADICTED"

    # 2. Financial metric scope separation (must remain neutral rather than contradicting)
    nonfin_ev = (
        "https://www.federalreserve.gov/releases/z1",
        "Domestic nonfinancial debt outstanding was $79.7 trillion at the end of the third quarter of 2025.",
    )
    assert _assess_snippets("The United States national debt exceeds $36 trillion.", [nonfin_ev]).verdict == "INSUFFICIENT_EVIDENCE"

    # Gross federal debt != debt held by the public
    assert _assess_snippets(
        "Gross federal debt exceeds $36 trillion.",
        [("https://www.cbo.gov/debt", "Federal debt held by the public reached $28 trillion in 2024.")],
    ).verdict == "INSUFFICIENT_EVIDENCE"

    # Deficit, expenditure, revenue, debt-to-GDP, household, corporate, and projections remain neutral against national debt
    unrelated_fiscal = _assess_snippets(
        "The United States national debt exceeds $36 trillion.",
        [
            ("https://www.cbo.gov/budget", "The federal budget deficit was $1.8 trillion and government revenue reached $4.9 trillion while government spending totaled $6.8 trillion."),
            ("https://www.federalreserve.gov/hh", "Household debt climbed to $18 trillion and corporate debt reached $13 trillion while debt-to-GDP ratio stood at 122 percent."),
            ("https://www.cbo.gov/outlook", "CBO forecast projected U.S. national debt will reach $50 trillion by 2034."),
        ],
    )
    assert unrelated_fiscal.verdict == "INSUFFICIENT_EVIDENCE"
    assert len(unrelated_fiscal.contradicting_evidence) == 0

    # Domain routing prioritizes official Treasury/CBO/GAO sources for U.S. national debt claims
    profile = HeuristicClaimExtractor().extract("The United States national debt exceeds $36 trillion.")[0]
    from backend.app.services.evidence.claim_extractor import classify_claim_topic
    topic = classify_claim_topic(profile.cleaned_claim)
    assert topic.recommended_domains[:4] == ("fiscaldata.treasury.gov", "treasury.gov", "cbo.gov", "gao.gov")

    # 3. Numeric comparison operators & boundary behavior
    assert _assess_snippets(
        "The United States national debt exceeds $36 trillion.",
        [("https://fiscaldata.treasury.gov/debt", "U.S. national debt currently stands at $37 trillion in 2025.")],
    ).verdict == "SUPPORTED"
    assert _assess_snippets(
        "The United States national debt exceeds $36 trillion.",
        [("https://fiscaldata.treasury.gov/debt", "U.S. national debt currently stands at $35 trillion in 2025.")],
    ).verdict == "CONTRADICTED"
    assert _assess_snippets(
        "The United States national debt exceeds $36 trillion.",
        [("https://fiscaldata.treasury.gov/debt", "U.S. national debt currently stands at $36 trillion in 2025.")],
    ).verdict == "CONTRADICTED"
    assert _assess_snippets(
        "The United States national debt is at least $36 trillion.",
        [("https://fiscaldata.treasury.gov/debt", "U.S. national debt currently stands at $36 trillion in 2025.")],
    ).verdict == "SUPPORTED"
    assert _assess_snippets(
        "The United States national debt is approximately $36 trillion.",
        [("https://fiscaldata.treasury.gov/debt", "U.S. national debt currently stands at $36.8 trillion in 2025.")],
    ).verdict == "SUPPORTED"
    assert _assess_snippets(
        "The federal minimum wage in the United States is between $7 and $8 per hour.",
        [("https://www.dol.gov/wage", "The federal minimum wage is $7.25 per hour.")],
    ).verdict == "SUPPORTED"
    # Incompatible historical measurement date remains neutral
    assert _assess_snippets(
        "In 2025, the United States national debt exceeds $36 trillion.",
        [("https://history.treasury.gov/2010", "In 2010, U.S. national debt stood at $13 trillion.")],
    ).verdict == "INSUFFICIENT_EVIDENCE"
