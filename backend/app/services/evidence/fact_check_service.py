"""Orchestration service for Phase 6 claim extraction, external evidence assessment, and persistence."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Sequence

from sqlalchemy.exc import SQLAlchemyError

from backend.app.core.config import BackendSettings
from backend.app.db.database import DatabaseManager
from backend.app.db.models import FactCheckReport
from backend.app.db.repositories import FactCheckRepository
from backend.app.schemas.fact_check import (
    AnalysisCoverageSchema,
    CitationSchema,
    ClaimAssessmentSchema,
    CompletenessStatus,
    ComponentAssessmentSchema,
    DisagreementSummarySchema,
    EvidenceBatchItemResponse,
    EvidenceBatchResponse,
    EvidenceItemSchema,
    FactCheckReportResponse,
    MLLinguisticSnapshot,
    SkippedClaimSchema,
    TemporalAssessmentSchema,
    VerdictType,
)
from backend.app.services.evidence.claim_extractor import (
    ClaimExtractor,
    ExtractionCoverageResult,
    HeuristicClaimExtractor,
    split_compound_claim_components,
)
from backend.app.services.evidence.evidence_analyzer import (
    _LOCATED_IN_RE,
    ClaimAssessmentResult,
    ClassifiedEvidence,
    EvidenceAnalyzer,
)
from backend.app.services.evidence.evidence_normalizer import EvidenceNormalizer
from backend.app.services.evidence.evidence_retriever import EvidenceRetriever
from backend.app.services.evidence.retrieval_cache import BoundedRetrievalCache
from backend.app.services.evidence.reliability_assessment import (
    _EvalSnapshot,
    build_independence_summary,
    compute_disagreement_summary,
    compute_evidence_strength,
)
from backend.app.services.evidence.search_provider import (
    SearchProvider,
    create_search_provider,
)
from backend.app.services.evidence.source_credibility import assess_source_credibility
from backend.app.services.evidence.temporal_relevance import (
    analyze_claim_temporality,
    parse_publication_year,
)
from backend.app.services.inference_service import InferenceService

logger = logging.getLogger("veriscope.fact_check")

FACT_CHECK_DISCLAIMER = (
    "Evidence assessments summarize retrieved search snippets using transparent comparison "
    "heuristics. When live search API keys are not configured, simulated mock fixtures are "
    "labelled explicitly and do NOT represent verified external research. Any separate ML "
    "linguistic classification reflects LIAR dataset text patterns only and does not prove factual truth."
)


class RateLimitExceededError(Exception):
    """Raised when a client exceeds the configured fact-check request rate limit."""


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                raise RateLimitExceededError(
                    f"Rate limit exceeded ({self.max_requests} fact-check requests per {self.window_seconds}s)."
                )
            dq.append(now)


def _to_evidence_schema(item: ClassifiedEvidence) -> EvidenceItemSchema:
    ev = item.evidence
    return EvidenceItemSchema(
        id=ev.evidence_id,
        claim_id=ev.claim_id,
        title=ev.title,
        publisher=ev.publisher,
        publisher_domain=ev.publisher_domain,
        normalized_domain=ev.normalized_domain,
        url=ev.url,
        excerpt=ev.excerpt,
        publication_date=ev.publication_date,
        author=ev.author,
        retrieved_at=ev.retrieved_at,
        classification=item.classification,
        directness=item.directness,
        classification_reason=item.classification_reason,
        relevance_score=ev.relevance_score,
        source_tier=ev.source_tier,
        official_status=ev.official_status,
        source_quality_level=ev.source_quality_level,
        source_quality_rationale=ev.source_quality_rationale,
        metadata_completeness=ev.metadata_completeness,
        is_syndicated_duplicate=ev.is_syndicated_duplicate,
        independence_note=ev.independence_note,
        shared_origin_source=ev.shared_origin_source,
        shared_origin_reason=ev.shared_origin_reason,
        temporal_relevance=item.temporal_relevance,
        is_mock=ev.is_mock,
        source_metadata=ev.source_metadata,
    )


def _to_claim_schema(res: ClaimAssessmentResult) -> ClaimAssessmentSchema:
    disagreement = (
        DisagreementSummarySchema(
            has_conflict=res.disagreement_summary.has_conflict,
            conflict_type=res.disagreement_summary.conflict_type,
            supporting_independent_publishers=res.disagreement_summary.supporting_independent_publishers,
            contradicting_independent_publishers=res.disagreement_summary.contradicting_independent_publishers,
            primary_supporting_count=res.disagreement_summary.primary_supporting_count,
            primary_contradicting_count=res.disagreement_summary.primary_contradicting_count,
            summary=res.disagreement_summary.summary,
            disagreement_points=list(res.disagreement_summary.disagreement_points),
        )
        if res.disagreement_summary is not None
        else None
    )
    temporal = (
        TemporalAssessmentSchema(
            is_time_sensitive=res.temporal_assessment.is_time_sensitive,
            is_historical_fixed_event=res.temporal_assessment.is_historical_fixed_event,
            temporal_status=res.temporal_assessment.temporal_status,
            reference_year=res.temporal_assessment.reference_year,
            newest_evidence_year=res.temporal_assessment.newest_evidence_year,
            oldest_evidence_year=res.temporal_assessment.oldest_evidence_year,
            outdated_evidence_count=res.temporal_assessment.outdated_evidence_count,
            undated_evidence_count=res.temporal_assessment.undated_evidence_count,
            summary=res.temporal_assessment.summary,
        )
        if res.temporal_assessment is not None
        else None
    )
    components = [
        ComponentAssessmentSchema(
            component_index=comp.component_index,
            component_text=comp.component_text,
            verdict=comp.verdict,
            explanation=comp.explanation,
            supporting_sources=list(comp.supporting_sources),
            contradicting_sources=list(comp.contradicting_sources),
        )
        for comp in res.component_assessments
    ]
    comp_status = (
        "evaluated" if len(components) > 1 else "not_applicable_single_claim"
    )
    comp_note = (
        f"Evaluated {len(components)} independent factual components."
        if len(components) > 1
        else None
    )
    return ClaimAssessmentSchema(
        claim_id=res.claim.claim_id,
        claim_index=res.claim.claim_index,
        original_text=res.claim.original_text,
        cleaned_claim=res.claim.cleaned_claim,
        search_query=res.claim.search_query,
        verdict=res.verdict,
        explanation=res.explanation,
        evidence_coverage=res.evidence_coverage,
        supporting_evidence=[_to_evidence_schema(c) for c in res.supporting_evidence],
        contradicting_evidence=[_to_evidence_schema(c) for c in res.contradicting_evidence],
        neutral_evidence=[_to_evidence_schema(c) for c in res.neutral_evidence],
        insufficient_evidence=[_to_evidence_schema(c) for c in res.insufficient_evidence],
        primary_sources=[_to_evidence_schema(c) for c in res.primary_sources],
        secondary_sources=[_to_evidence_schema(c) for c in res.secondary_sources],
        total_source_count=res.total_source_count,
        unique_publisher_count=res.unique_publisher_count,
        supporting_unique_publisher_count=res.supporting_unique_publisher_count,
        contradicting_unique_publisher_count=res.contradicting_unique_publisher_count,
        primary_source_count=res.primary_source_count,
        relevant_primary_source_count=res.relevant_primary_source_count,
        secondary_source_count=res.secondary_source_count,
        syndicated_duplicate_count=res.syndicated_duplicate_count,
        primary_source_status=res.primary_source_status,
        primary_source_coverage_note=res.primary_source_coverage_note,
        evidence_strength=res.evidence_strength,
        evidence_strength_rationale=res.evidence_strength_rationale,
        disagreement_summary=disagreement,
        temporal_assessment=temporal,
        component_assessments=components,
        component_analysis_status=comp_status,  # type: ignore[arg-type]
        component_analysis_note=comp_note,
        independence_summary=res.independence_summary,
        citations=[CitationSchema(**cit) for cit in res.citations],
        limitations=res.limitations,
    )


def _rollup_overall_verdict(
    assessments: list[ClaimAssessmentResult],
    *,
    skipped_count: int = 0,
    failed_count: int = 0,
    pending_count: int = 0,
) -> tuple[VerdictType, str, CompletenessStatus]:
    verdicts = [a.verdict for a in assessments]
    insufficient_claims = sum(1 for v in verdicts if v == "INSUFFICIENT_EVIDENCE")
    unverified_gaps = skipped_count + failed_count + pending_count
    is_partial = unverified_gaps > 0 or (len(assessments) > 1 and insufficient_claims > 0)

    if "MIXED_EVIDENCE" in verdicts or ("SUPPORTED" in verdicts and "CONTRADICTED" in verdicts):
        completeness: CompletenessStatus = "incomplete_coverage" if unverified_gaps > 0 else "complete"
        msg = "Retrieved sources provide conflicting evidence across one or more extracted claims."
        if unverified_gaps > 0:
            msg += f" Additionally, {unverified_gaps} submitted claim(s) were skipped or not verified."
        return "MIXED_EVIDENCE", msg, completeness

    if "CONTRADICTED" in verdicts:
        if is_partial:
            return (
                "CONTRADICTED",
                (
                    f"Partial verification: direct evidence contradicts evaluated claim(s), while "
                    f"{insufficient_claims + unverified_gaps} claim(s) remained unverified or skipped."
                ),
                "partial_contradiction_incomplete",
            )
        return (
            "CONTRADICTED",
            "Retrieved direct evidence contradicts or conflicts with extracted claim assertion(s).",
            "complete",
        )

    if "SUPPORTED" in verdicts:
        if is_partial:
            return (
                "SUPPORTED",
                (
                    f"Partial verification: evaluated claim(s) aligned with retrieved evidence, while "
                    f"{insufficient_claims + unverified_gaps} claim(s) remained unverified or skipped."
                ),
                "partial_support_incomplete",
            )
        return (
            "SUPPORTED",
            "Retrieved direct evidence aligns with extracted claim assertion(s).",
            "complete",
        )

    return (
        "INSUFFICIENT_EVIDENCE",
        "Insufficient verifiable external evidence was retrieved to confirm or refute the submitted claim(s).",
        "unverified",
    )


def report_orm_to_response(report: FactCheckReport) -> FactCheckReportResponse:
    """Serialize a persisted FactCheckReport ORM graph into FactCheckReportResponse."""
    claim_schemas: list[ClaimAssessmentSchema] = []
    for claim_row in sorted(report.claims, key=lambda c: c.claim_index):
        ev_items: list[EvidenceItemSchema] = []
        for ev in claim_row.evidence_items:
            meta = dict(ev.source_metadata or {})
            if "source_tier" not in meta or "publisher" not in meta:
                cred = assess_source_credibility(
                    raw_domain=ev.publisher_domain,
                    url=ev.url,
                    title=ev.title,
                    excerpt=ev.excerpt,
                    publication_date=ev.publication_date,
                    author=meta.get("author"),
                    is_mock=ev.is_mock,
                    raw_metadata=meta.get("raw"),
                )
                publisher = cred.publisher
                norm_domain = cred.normalized_domain
                author = cred.author
                source_tier = cred.source_tier
                official_status = cred.official_status
                quality_level = cred.source_quality_level
                quality_rationale = cred.source_quality_rationale
                completeness = cred.metadata_completeness
            else:
                publisher = str(meta.get("publisher", ev.publisher_domain))
                norm_domain = str(meta.get("normalized_domain", ev.publisher_domain))
                author = meta.get("author")
                source_tier = meta.get("source_tier", "secondary")
                official_status = str(meta.get("official_status", "general_web"))
                quality_level = str(meta.get("source_quality_level", "standard_provenance"))
                quality_rationale = str(meta.get("source_quality_rationale", ""))
                completeness = meta.get("metadata_completeness", "partial")

            ev_items.append(
                EvidenceItemSchema(
                    id=str(ev.id),
                    claim_id=str(ev.claim_id),
                    title=ev.title,
                    publisher=publisher,
                    publisher_domain=ev.publisher_domain,
                    normalized_domain=norm_domain,
                    url=ev.url,
                    excerpt=ev.excerpt,
                    publication_date=ev.publication_date,
                    author=author,
                    retrieved_at=ev.retrieved_at,
                    classification=ev.classification,  # type: ignore[arg-type]
                    directness=ev.directness,  # type: ignore[arg-type]
                    classification_reason=ev.classification_reason,
                    relevance_score=ev.relevance_score,
                    source_tier=source_tier,  # type: ignore[arg-type]
                    official_status=official_status,
                    source_quality_level=quality_level,
                    source_quality_rationale=quality_rationale,
                    metadata_completeness=completeness,  # type: ignore[arg-type]
                    is_syndicated_duplicate=bool(meta.get("is_syndicated_duplicate", False)),
                    independence_note=meta.get("independence_note"),
                    shared_origin_source=meta.get("shared_origin_source"),
                    shared_origin_reason=meta.get("shared_origin_reason"),
                    temporal_relevance=meta.get("temporal_relevance"),
                    is_mock=ev.is_mock,
                    source_metadata=meta,
                )
            )

        ev_items.sort(
            key=lambda item: (
                not item.is_syndicated_duplicate,
                item.source_tier == "primary",
                float(item.source_metadata.get("rank_score", item.relevance_score)),
            ),
            reverse=True,
        )
        supporting = [e for e in ev_items if e.classification == "SUPPORTING"]
        contradicting = [e for e in ev_items if e.classification == "CONTRADICTING"]
        neutral = [e for e in ev_items if e.classification == "NEUTRAL"]
        insufficient = [e for e in ev_items if e.classification == "INSUFFICIENT_INFORMATION"]
        primary_sources = [e for e in ev_items if e.source_tier == "primary"]
        secondary_sources = [e for e in ev_items if e.source_tier == "secondary"]
        relevant_primary_sources = [
            e
            for e in primary_sources
            if e.classification != "INSUFFICIENT_INFORMATION" and not e.is_syndicated_duplicate
        ]
        relevant_primary_pubs = {
            e.normalized_domain for e in relevant_primary_sources if e.normalized_domain
        }
        relevant_primary_count = len(relevant_primary_sources)
        if relevant_primary_count > 0:
            p_status = "relevant_primary_found"
            p_note = (
                f"Found {relevant_primary_count} relevant primary source(s) (official records or original research) "
                f"across {len(relevant_primary_pubs) or relevant_primary_count} unique publisher(s)."
            )
        elif len(primary_sources) > 0:
            p_status = "irrelevant_primary_only"
            p_note = (
                f"Retrieved {len(primary_sources)} page(s) on official/research domains, but none directly addressed "
                "this claim; verdict reflects secondary sources without fabricating primary confirmation."
            )
        else:
            p_status = "no_primary_found"
            p_note = (
                "No relevant primary source (official record or original research) was found for this claim; "
                "assessment relies on secondary reporting only without altering the verdict."
            )
        unique_pubs = {e.normalized_domain for e in ev_items if e.normalized_domain}
        sup_pubs = {
            e.normalized_domain
            for e in supporting
            if not e.is_syndicated_duplicate and e.normalized_domain
        }
        con_pubs = {
            e.normalized_domain
            for e in contradicting
            if not e.is_syndicated_duplicate and e.normalized_domain
        }
        syndicated_count = sum(1 for e in ev_items if e.is_syndicated_duplicate)
        citations = [
            CitationSchema(
                evidence_id=e.id,
                title=e.title,
                publisher_domain=e.publisher_domain,
                url=e.url,
                publication_date=e.publication_date,
                classification=e.classification,
            )
            for e in ev_items
        ]
        assess = claim_row.assessment
        claim_verdict: VerdictType = (assess.verdict if assess else "INSUFFICIENT_EVIDENCE")  # type: ignore[assignment]

        # Hydrate Phase 8.3 temporal, strength, disagreement, and independence fields safely
        claim_temp = analyze_claim_temporality(claim_row.cleaned_claim)
        pub_years = [y for y in (parse_publication_year(e.publication_date) for e in ev_items) if y is not None]
        ref_year = max([report.created_at.year, *pub_years]) if pub_years else report.created_at.year
        outdated_cnt = sum(1 for e in ev_items if e.temporal_relevance == "potentially_outdated")
        undated_cnt = sum(1 for e in ev_items if e.publication_date is None)
        if claim_temp.is_historical_fixed_event:
            t_status = "historical_event_claim"
        elif outdated_cnt > 0 and outdated_cnt < len(ev_items):
            t_status = "mixed_temporal_evidence"
        elif outdated_cnt > 0 and outdated_cnt == len(ev_items):
            t_status = "potentially_outdated_evidence"
        elif claim_temp.is_time_sensitive and not pub_years:
            t_status = "undated_current_claim"
        elif claim_temp.is_time_sensitive:
            t_status = "current_evidence_available"
        else:
            t_status = "general_timeless_or_unspecified"

        temporal_schema = TemporalAssessmentSchema(
            is_time_sensitive=claim_temp.is_time_sensitive,
            is_historical_fixed_event=claim_temp.is_historical_fixed_event,
            temporal_status=t_status,
            reference_year=ref_year,
            newest_evidence_year=max(pub_years) if pub_years else None,
            oldest_evidence_year=min(pub_years) if pub_years else None,
            outdated_evidence_count=outdated_cnt,
            undated_evidence_count=undated_cnt,
            summary=claim_temp.explanation,
        )

        snapshots = [
            _EvalSnapshot(
                classification=e.classification,
                directness=e.directness,
                source_tier=e.source_tier,
                official_status=e.official_status,
                normalized_domain=e.normalized_domain or e.publisher_domain,
                publisher=e.publisher or e.publisher_domain,
                is_syndicated_duplicate=e.is_syndicated_duplicate,
                temporal_relevance=e.temporal_relevance,
                classification_reason=e.classification_reason,
            )
            for e in ev_items
        ]
        dis_data = compute_disagreement_summary(
            verdict=claim_verdict,
            items=snapshots,
            temporal_status=t_status,
        )
        disagreement_schema = (
            DisagreementSummarySchema(
                has_conflict=dis_data.has_conflict,
                conflict_type=dis_data.conflict_type,
                supporting_independent_publishers=dis_data.supporting_independent_publishers,
                contradicting_independent_publishers=dis_data.contradicting_independent_publishers,
                primary_supporting_count=dis_data.primary_supporting_count,
                primary_contradicting_count=dis_data.primary_contradicting_count,
                summary=dis_data.summary,
                disagreement_points=list(dis_data.disagreement_points),
            )
            if dis_data is not None
            else None
        )
        strength_data = compute_evidence_strength(
            verdict=claim_verdict,
            items=snapshots,
            temporal_status=t_status,
        )
        shared_origins = [
            e.shared_origin_source
            for e in ev_items
            if e.is_syndicated_duplicate and e.shared_origin_source
        ]
        indep_summary = build_independence_summary(
            total_count=len(ev_items),
            unique_publisher_count=len(unique_pubs),
            syndicated_count=syndicated_count,
            shared_origins=shared_origins,
        )

        split_parts = split_compound_claim_components(claim_row.cleaned_claim)
        if len(split_parts) > 1:
            hist_comp_status = "unavailable_persisted_snapshot"
            hist_comp_note: str | None = (
                "Component-level results are not available in the saved snapshot. "
                "Rerunning the fact-check can generate a fresh breakdown."
            )
        else:
            hist_comp_status = "not_applicable_single_claim"
            hist_comp_note = None

        claim_schemas.append(
            ClaimAssessmentSchema(
                claim_id=str(claim_row.id),
                claim_index=claim_row.claim_index,
                original_text=claim_row.original_text,
                cleaned_claim=claim_row.cleaned_claim,
                search_query=claim_row.search_query,
                verdict=claim_verdict,
                explanation=(assess.explanation if assess else "Assessment unavailable."),
                evidence_coverage=(assess.evidence_coverage if assess else "Unavailable"),
                supporting_evidence=supporting,
                contradicting_evidence=contradicting,
                neutral_evidence=neutral,
                insufficient_evidence=insufficient,
                primary_sources=primary_sources,
                secondary_sources=secondary_sources,
                total_source_count=len(ev_items),
                unique_publisher_count=len(unique_pubs),
                supporting_unique_publisher_count=len(sup_pubs) if sup_pubs else (1 if supporting else 0),
                contradicting_unique_publisher_count=len(con_pubs) if con_pubs else (1 if contradicting else 0),
                primary_source_count=len(primary_sources),
                relevant_primary_source_count=relevant_primary_count,
                secondary_source_count=len(secondary_sources),
                syndicated_duplicate_count=syndicated_count,
                primary_source_status=p_status,
                primary_source_coverage_note=p_note,
                evidence_strength=strength_data.level,
                evidence_strength_rationale=strength_data.rationale,
                disagreement_summary=disagreement_schema,
                temporal_assessment=temporal_schema,
                component_assessments=[],
                component_analysis_status=hist_comp_status,  # type: ignore[arg-type]
                component_analysis_note=hist_comp_note,
                independence_summary=indep_summary,
                citations=citations,
                limitations=list(assess.limitations) if assess else [],
            )
        )

    ml_snap = (
        MLLinguisticSnapshot(**report.ml_prediction_snapshot)
        if report.ml_prediction_snapshot
        else None
    )
    raw_cov = getattr(report, "coverage_metadata", None)
    coverage_schema = AnalysisCoverageSchema(**raw_cov) if isinstance(raw_cov, dict) else None
    completeness_status = coverage_schema.completeness_status if coverage_schema is not None else None
    raw_batch_id = getattr(report, "batch_id", None)

    return FactCheckReportResponse(
        report_id=str(report.id),
        user_id=str(report.user_id) if report.user_id is not None else None,
        analysis_type=getattr(report, "analysis_type", None),
        batch_id=str(raw_batch_id) if raw_batch_id is not None else None,
        batch_index=getattr(report, "batch_index", None),
        persisted=True,
        persistence_notice=None,
        input_text=report.input_text,
        overall_verdict=report.overall_verdict,  # type: ignore[arg-type]
        completeness_status=completeness_status,
        coverage=coverage_schema,
        summary=report.summary,
        provider_name=report.provider_name,
        provider_is_mock=report.provider_is_mock,
        provider_status="persisted_snapshot",
        ml_linguistic_assessment=ml_snap,
        claims=claim_schemas,
        limitations=list(report.limitations),
        created_at=report.created_at,
        disclaimer=FACT_CHECK_DISCLAIMER,
    )


class FactCheckService:
    """Coordinates claim extraction, evidence retrieval/analysis, ML separation, and DB persistence."""

    def __init__(
        self,
        settings: BackendSettings,
        *,
        provider: SearchProvider | None = None,
        extractor: ClaimExtractor | None = None,
        analyzer: EvidenceAnalyzer | None = None,
        resolve_dns: bool | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider or create_search_provider(
            provider_mode=settings.evidence_search_provider,
            tavily_api_key=settings.tavily_api_key,
            serper_api_key=settings.serper_api_key,
            timeout_seconds=settings.evidence_request_timeout_seconds,
        )
        self.extractor: ClaimExtractor = extractor or HeuristicClaimExtractor(
            max_input_length=settings.evidence_max_input_length
        )
        self.analyzer = analyzer or EvidenceAnalyzer()
        dns_flag = (not self.provider.is_mock) if resolve_dns is None else resolve_dns
        self.retrieval_cache = BoundedRetrievalCache(
            enabled=settings.evidence_cache_enabled,
            ttl_seconds=settings.evidence_cache_ttl_seconds,
            time_sensitive_ttl_seconds=settings.evidence_cache_time_sensitive_ttl_seconds,
            max_entries=settings.evidence_cache_max_entries,
        )
        self.retriever = EvidenceRetriever(
            provider=self.provider,
            normalizer=EvidenceNormalizer(),
            max_results_per_claim=settings.evidence_max_results_per_claim,
            resolve_dns=dns_flag,
            cache=self.retrieval_cache,
            max_claim_concurrency=settings.evidence_claim_max_concurrency,
            provider_max_concurrent=settings.evidence_provider_max_concurrent,
            provider_minute_budget=settings.evidence_provider_minute_budget,
        )
        self.rate_limiter = SlidingWindowRateLimiter(
            max_requests=settings.evidence_rate_limit_per_minute,
            window_seconds=60,
        )

    def close(self) -> None:
        """Close provider connection pools and clear process-local retrieval cache."""
        try:
            self.provider.close()
        finally:
            self.retrieval_cache.clear()

    def analyze(
        self,
        *,
        text: str,
        client_key: str,
        include_ml_comparison: bool = True,
        max_claims: int | None = None,
        inference_service: InferenceService | None = None,
        db_manager: DatabaseManager | None = None,
        user_id: uuid.UUID | None = None,
        analysis_type: str = "evidence_single",
        batch_id: uuid.UUID | None = None,
        batch_index: int | None = None,
        skip_rate_limit: bool = False,
    ) -> FactCheckReportResponse:
        if not skip_rate_limit:
            self.rate_limiter.check(client_key)

        limit = max_claims if max_claims is not None else self.settings.evidence_max_claims
        if hasattr(self.extractor, "extract_with_coverage"):
            cov_res: ExtractionCoverageResult = self.extractor.extract_with_coverage(
                text, max_claims=limit
            )
            claims = cov_res.claims
            submitted_count = cov_res.submitted_claim_count
            skipped_drafts = cov_res.skipped_claims
        else:
            claims = self.extractor.extract(text, max_claims=limit)
            submitted_count = len(claims)
            skipped_drafts = []

        req_cache_scope = (
            f"user:{user_id}"
            if user_id is not None
            else (f"batch:{batch_id}" if batch_id is not None else None)
        )
        t_start = time.perf_counter()
        bundles = self.retriever.retrieve_for_claims(claims, cache_scope=req_cache_scope)
        retrieval_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        t_analysis_start = time.perf_counter()
        assessments: list[ClaimAssessmentResult] = []
        provider_statuses: list[str] = []
        invalid_urls_total = 0
        duplicates_removed_total = 0
        provider_requests_used = 0
        cache_hits_total = 0
        cache_misses_total = 0
        url_rejection_totals: dict[str, int] = {}

        for bundle in bundles:
            assessed = self.analyzer.assess_claim(
                bundle.claim,
                bundle.evidence,
                provider_status=bundle.provider_status,
                provider_name=bundle.provider_name,
                is_mock=bundle.is_mock,
                provider_error=bundle.error_message,
            )
            # D05 Bounded neutral location reformulation (max 1 query) only when a non-mock
            # geographic location claim yielded insufficient direct evidence on initial retrieval.
            if (
                not self.provider.is_mock
                and assessed.verdict == "INSUFFICIENT_EVIDENCE"
                and not assessed.supporting_evidence
                and not assessed.contradicting_evidence
                and hasattr(self.retriever, "reformulate_location_search")
            ):
                m_loc = _LOCATED_IN_RE.search(bundle.claim.cleaned_claim)
                if m_loc:
                    subj_clean = " ".join(m_loc.group("subj").split()).strip()
                    if len(subj_clean) >= 3:
                        bundle = self.retriever.reformulate_location_search(
                            bundle,
                            neutral_query=f"{subj_clean} location country city",
                            cache_scope=req_cache_scope,
                        )
                        assessed = self.analyzer.assess_claim(
                            bundle.claim,
                            bundle.evidence,
                            provider_status=bundle.provider_status,
                            provider_name=bundle.provider_name,
                            is_mock=bundle.is_mock,
                            provider_error=bundle.error_message,
                        )

            provider_statuses.append(bundle.provider_status)
            invalid_urls_total += bundle.invalid_urls_filtered
            duplicates_removed_total += bundle.duplicate_urls_removed
            provider_requests_used += getattr(bundle, "provider_requests_used", 0)
            cache_hits_total += getattr(bundle, "cache_hits", 0)
            cache_misses_total += getattr(bundle, "cache_misses", 0)
            for k, v in getattr(bundle, "url_rejection_breakdown", {}).items():
                url_rejection_totals[k] = url_rejection_totals.get(k, 0) + v
            assessments.append(assessed)

        analysis_ms = round((time.perf_counter() - t_analysis_start) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        logger.info(
            "Fact-check pipeline finished (claims=%d reqs=%d cache_hits=%d cache_misses=%d retrieval_ms=%.2f analysis_ms=%.2f total_ms=%.2f)",
            len(assessments),
            provider_requests_used,
            cache_hits_total,
            cache_misses_total,
            retrieval_ms,
            analysis_ms,
            total_ms,
        )

        skipped_schemas = [
            SkippedClaimSchema(
                claim_index=sc.original_index,
                original_text=sc.original_text,
                reason=sc.reason,
                status=sc.status,  # type: ignore[arg-type]
            )
            for sc in skipped_drafts
        ]
        # Count overflow/limit skips vs deduplicated duplicates explicitly
        evaluated_count = len(assessments)
        non_dup_skipped = sum(1 for s in skipped_schemas if s.status != "skipped_duplicate")
        effective_submitted = max(submitted_count, evaluated_count + non_dup_skipped)
        skipped_count = len(skipped_schemas)
        coverage_pct = round(
            (evaluated_count / max(1, evaluated_count + non_dup_skipped)) * 100.0, 1
        ) if (evaluated_count + non_dup_skipped) > 0 else 0.0

        overall_verdict, summary, completeness_status = _rollup_overall_verdict(
            assessments,
            skipped_count=non_dup_skipped,
        )
        coverage_schema = AnalysisCoverageSchema(
            submitted_count=effective_submitted,
            extracted_count=len(claims),
            evaluated_count=evaluated_count,
            skipped_count=skipped_count,
            failed_count=0,
            pending_count=0,
            coverage_percentage=coverage_pct,
            completeness_status=completeness_status,
            provider_requests_used=provider_requests_used,
            skipped_claims=skipped_schemas,
        )
        provider_status = (
            "ok"
            if all(st == "ok" for st in provider_statuses)
            else next((st for st in provider_statuses if st != "ok"), "error")
        )

        report_limitations: list[str] = [
            "External evidence assessments depend on search-snippet coverage and heuristic alignment; verify primary sources directly."
        ]
        if self.provider.is_mock:
            report_limitations.insert(
                0,
                "Simulated mock search provider active (no live external search key configured). Do NOT treat mock fixtures as verified external research.",
            )
        if invalid_urls_total > 0:
            dns_failed = url_rejection_totals.get("dns_resolution_failed", 0)
            unsafe_blocked = (
                url_rejection_totals.get("blocked_hostname", 0)
                + url_rejection_totals.get("private_or_reserved_ip", 0)
                + url_rejection_totals.get("unsupported_scheme", 0)
                + url_rejection_totals.get("redirect_blocked", 0)
            )
            syntax_invalid = url_rejection_totals.get("invalid_url_syntax", 0)
            parts: list[str] = []
            if unsafe_blocked > 0:
                unsafe_details = ", ".join(
                    f"{k}: {url_rejection_totals[k]}"
                    for k in ("blocked_hostname", "private_or_reserved_ip", "unsupported_scheme", "redirect_blocked")
                    if url_rejection_totals.get(k, 0) > 0
                )
                parts.append(f"blocked unsafe destinations ({unsafe_details})")
            if dns_failed > 0:
                parts.append(f"temporary DNS lookup failures: {dns_failed} (not confirmed unsafe)")
            if syntax_invalid > 0:
                parts.append(f"invalid URL syntax: {syntax_invalid}")
            detail_str = "; ".join(parts)
            report_limitations.append(
                f"Filtered {invalid_urls_total} source URL(s) via SSRF/validation guard"
                + (f" ({detail_str})." if detail_str else ".")
            )
        if duplicates_removed_total > 0:
            report_limitations.append(
                f"Deduplicated {duplicates_removed_total} redundant source URL(s)."
            )
        if non_dup_skipped > 0:
            report_limitations.append(
                f"{non_dup_skipped} submitted claim(s) exceeded the extraction cap ({limit}) or were skipped before retrieval; review skipped claim details."
            )

        ml_snapshot: MLLinguisticSnapshot | None = None
        if include_ml_comparison and inference_service is not None and inference_service.is_loaded:
            core_pred = inference_service.predictor.predict(
                statement=text,
                include_explanation=False,
            )
            ml_snapshot = MLLinguisticSnapshot(
                status=core_pred.status,
                prediction=core_pred.prediction,
                probabilities=(
                    core_pred.probabilities.model_dump() if core_pred.probabilities else None
                ),
                confidence=core_pred.confidence,
                abstained=core_pred.abstained,
                model_version=core_pred.model_version,
                separation_notice=(
                    "Separate ML linguistic baseline (TF-IDF + Logistic Regression trained on 2007-2016 LIAR claims). "
                    "Measures wording patterns only — independent of external evidence assessment."
                ),
            )

        created_at = datetime.now(timezone.utc)
        report_id: str | None = None
        persisted = False
        persistence_notice: str | None = None

        if user_id is None:
            persistence_notice = (
                "Anonymous fact-check reports are not saved. Sign in to store investigation "
                "reports in your personal history."
            )
        elif db_manager is None or not db_manager.is_configured:
            persistence_notice = (
                "Database is not configured; investigation report was returned without saving."
            )
        else:
            session = db_manager.get_session()
            try:
                orm_report = FactCheckRepository.save_report(
                    session,
                    user_id=user_id,
                    input_text=text.strip(),
                    overall_verdict=overall_verdict,
                    summary=summary,
                    provider_name=self.provider.name,
                    provider_is_mock=self.provider.is_mock,
                    ml_prediction_snapshot=ml_snapshot.model_dump() if ml_snapshot else None,
                    limitations=report_limitations,
                    claim_assessments=assessments,
                    analysis_type=analysis_type,
                    batch_id=batch_id,
                    batch_index=batch_index,
                    coverage_metadata=coverage_schema.model_dump(),
                )
                session.commit()
                report_id = str(orm_report.id)
                created_at = orm_report.created_at
                persisted = True
            except SQLAlchemyError as exc:
                session.rollback()
                logger.warning("Failed to persist fact-check report: %s", exc.__class__.__name__)
                persistence_notice = "Database transaction failed; fact-check report was not saved."
            finally:
                session.close()

        return FactCheckReportResponse(
            report_id=report_id,
            user_id=str(user_id) if user_id is not None else None,
            analysis_type=analysis_type,
            batch_id=str(batch_id) if batch_id is not None else None,
            batch_index=batch_index,
            persisted=persisted,
            persistence_notice=persistence_notice,
            input_text=text.strip(),
            overall_verdict=overall_verdict,
            completeness_status=completeness_status,
            coverage=coverage_schema,
            summary=summary,
            provider_name=self.provider.name,
            provider_is_mock=self.provider.is_mock,
            provider_status=provider_status,
            ml_linguistic_assessment=ml_snapshot,
            claims=[_to_claim_schema(a) for a in assessments],
            limitations=report_limitations,
            created_at=created_at,
            disclaimer=FACT_CHECK_DISCLAIMER,
        )

    def analyze_batch(
        self,
        *,
        items: Sequence[Any],
        client_key: str,
        include_ml_comparison: bool = False,
        max_claims_per_item: int | None = None,
        inference_service: InferenceService | None = None,
        db_manager: DatabaseManager | None = None,
        user_id: uuid.UUID | None = None,
    ) -> EvidenceBatchResponse:
        """Verify 1-20 items independently with bounded concurrency while preserving input order."""
        if not items:
            raise ValueError("Evidence batch cannot be empty.")
        if len(items) > self.settings.max_batch_size:
            raise ValueError(
                f"Batch size ({len(items)}) exceeds limit ({self.settings.max_batch_size})."
            )

        self.rate_limiter.check(client_key)
        batch_uuid = uuid.uuid4()
        results: list[EvidenceBatchItemResponse | None] = [None] * len(items)
        valid_indices: list[tuple[int, str]] = []

        for idx, raw in enumerate(items):
            if not isinstance(raw, str) or not raw.strip():
                results[idx] = EvidenceBatchItemResponse(
                    index=idx,
                    input_text=raw if isinstance(raw, str) else "",
                    status="invalid_input",
                    error="Item must be a non-empty string statement.",
                    report=None,
                )
            elif len(raw) > self.settings.evidence_max_input_length:
                results[idx] = EvidenceBatchItemResponse(
                    index=idx,
                    input_text=raw[:200],
                    status="invalid_input",
                    error=f"Item exceeds maximum length ({self.settings.evidence_max_input_length} chars).",
                    report=None,
                )
            else:
                valid_indices.append((idx, raw.strip()))

        def _run_one(idx: int, stmt: str) -> EvidenceBatchItemResponse:
            try:
                rep = self.analyze(
                    text=stmt,
                    client_key=client_key,
                    include_ml_comparison=include_ml_comparison,
                    max_claims=max_claims_per_item,
                    inference_service=inference_service,
                    db_manager=db_manager,
                    user_id=user_id,
                    analysis_type="evidence_batch",
                    batch_id=batch_uuid,
                    batch_index=idx,
                    skip_rate_limit=True,
                )
                return EvidenceBatchItemResponse(
                    index=idx,
                    input_text=stmt,
                    status="completed",
                    error=None,
                    report=rep,
                )
            except Exception as exc:
                logger.warning("Evidence batch item %d failed (%s)", idx, exc.__class__.__name__)
                return EvidenceBatchItemResponse(
                    index=idx,
                    input_text=stmt,
                    status="failed",
                    error=str(exc) or "Evidence verification failed for this item.",
                    report=None,
                )

        workers = max(1, min(self.settings.evidence_batch_max_concurrency, len(valid_indices) or 1))
        if workers == 1 or len(valid_indices) <= 1:
            for idx, stmt in valid_indices:
                results[idx] = _run_one(idx, stmt)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(_run_one, idx, stmt): idx for idx, stmt in valid_indices
                }
                for fut, idx in future_map.items():
                    results[idx] = fut.result()

        final_items = [item for item in results if item is not None]
        verdict_counts: dict[str, int] = {
            "SUPPORTED": 0,
            "CONTRADICTED": 0,
            "MIXED_EVIDENCE": 0,
            "INSUFFICIENT_EVIDENCE": 0,
        }
        completed_count = 0
        failed_count = 0
        invalid_count = 0
        persisted_count = 0
        total_requests = 0

        for entry in final_items:
            if entry.status == "completed" and entry.report is not None:
                completed_count += 1
                verdict_counts[entry.report.overall_verdict] = (
                    verdict_counts.get(entry.report.overall_verdict, 0) + 1
                )
                if entry.report.persisted:
                    persisted_count += 1
                if entry.report.coverage is not None:
                    total_requests += entry.report.coverage.provider_requests_used
            elif entry.status == "failed":
                failed_count += 1
            else:
                invalid_count += 1

        return EvidenceBatchResponse(
            batch_id=str(batch_uuid),
            total_requested=len(items),
            completed_count=completed_count,
            failed_count=failed_count,
            invalid_count=invalid_count,
            persisted_count=persisted_count,
            provider_name=self.provider.name,
            provider_is_mock=self.provider.is_mock,
            total_provider_requests_used=total_requests,
            verdict_counts=verdict_counts,
            items=final_items,
            created_at=datetime.now(timezone.utc),
            disclaimer=FACT_CHECK_DISCLAIMER,
        )
