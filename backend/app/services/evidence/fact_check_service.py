"""Orchestration service for Phase 6 claim extraction, external evidence assessment, and persistence."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone

from sqlalchemy.exc import SQLAlchemyError

from backend.app.core.config import BackendSettings
from backend.app.db.database import DatabaseManager
from backend.app.db.models import FactCheckReport
from backend.app.db.repositories import FactCheckRepository
from backend.app.schemas.fact_check import (
    CitationSchema,
    ClaimAssessmentSchema,
    EvidenceItemSchema,
    FactCheckReportResponse,
    MLLinguisticSnapshot,
    VerdictType,
)
from backend.app.services.evidence.claim_extractor import (
    ClaimExtractor,
    HeuristicClaimExtractor,
)
from backend.app.services.evidence.evidence_analyzer import (
    ClaimAssessmentResult,
    ClassifiedEvidence,
    EvidenceAnalyzer,
)
from backend.app.services.evidence.evidence_normalizer import EvidenceNormalizer
from backend.app.services.evidence.evidence_retriever import EvidenceRetriever
from backend.app.services.evidence.search_provider import (
    SearchProvider,
    create_search_provider,
)
from backend.app.services.evidence.source_credibility import assess_source_credibility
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
        is_mock=ev.is_mock,
        source_metadata=ev.source_metadata,
    )


def _to_claim_schema(res: ClaimAssessmentResult) -> ClaimAssessmentSchema:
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
        primary_source_count=res.primary_source_count,
        relevant_primary_source_count=res.relevant_primary_source_count,
        secondary_source_count=res.secondary_source_count,
        syndicated_duplicate_count=res.syndicated_duplicate_count,
        primary_source_status=res.primary_source_status,
        primary_source_coverage_note=res.primary_source_coverage_note,
        citations=[CitationSchema(**cit) for cit in res.citations],
        limitations=res.limitations,
    )


def _rollup_overall_verdict(assessments: list[ClaimAssessmentResult]) -> tuple[VerdictType, str]:
    verdicts = [a.verdict for a in assessments]
    if "MIXED_EVIDENCE" in verdicts or ("SUPPORTED" in verdicts and "CONTRADICTED" in verdicts):
        return (
            "MIXED_EVIDENCE",
            "Retrieved sources provide conflicting evidence across one or more extracted claims.",
        )
    if "CONTRADICTED" in verdicts:
        return (
            "CONTRADICTED",
            "Retrieved direct evidence contradicts or conflicts with extracted claim assertion(s).",
        )
    if "SUPPORTED" in verdicts:
        return (
            "SUPPORTED",
            "Retrieved direct evidence aligns with extracted claim assertion(s).",
        )
    return (
        "INSUFFICIENT_EVIDENCE",
        "Insufficient verifiable external evidence was retrieved to confirm or refute the submitted claim(s).",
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
        claim_schemas.append(
            ClaimAssessmentSchema(
                claim_id=str(claim_row.id),
                claim_index=claim_row.claim_index,
                original_text=claim_row.original_text,
                cleaned_claim=claim_row.cleaned_claim,
                search_query=claim_row.search_query,
                verdict=(assess.verdict if assess else "INSUFFICIENT_EVIDENCE"),  # type: ignore[arg-type]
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
                primary_source_count=len(primary_sources),
                relevant_primary_source_count=relevant_primary_count,
                secondary_source_count=len(secondary_sources),
                syndicated_duplicate_count=syndicated_count,
                primary_source_status=p_status,
                primary_source_coverage_note=p_note,
                citations=citations,
                limitations=list(assess.limitations) if assess else [],
            )
        )

    ml_snap = (
        MLLinguisticSnapshot(**report.ml_prediction_snapshot)
        if report.ml_prediction_snapshot
        else None
    )

    return FactCheckReportResponse(
        report_id=str(report.id),
        user_id=str(report.user_id) if report.user_id is not None else None,
        persisted=True,
        persistence_notice=None,
        input_text=report.input_text,
        overall_verdict=report.overall_verdict,  # type: ignore[arg-type]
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
        self.retriever = EvidenceRetriever(
            provider=self.provider,
            normalizer=EvidenceNormalizer(),
            max_results_per_claim=settings.evidence_max_results_per_claim,
            resolve_dns=dns_flag,
        )
        self.rate_limiter = SlidingWindowRateLimiter(
            max_requests=settings.evidence_rate_limit_per_minute,
            window_seconds=60,
        )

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
    ) -> FactCheckReportResponse:
        self.rate_limiter.check(client_key)

        limit = max_claims if max_claims is not None else self.settings.evidence_max_claims
        claims = self.extractor.extract(text, max_claims=limit)
        bundles = self.retriever.retrieve_for_claims(claims)

        assessments: list[ClaimAssessmentResult] = []
        provider_statuses: list[str] = []
        invalid_urls_total = 0
        duplicates_removed_total = 0

        for bundle in bundles:
            provider_statuses.append(bundle.provider_status)
            invalid_urls_total += bundle.invalid_urls_filtered
            duplicates_removed_total += bundle.duplicate_urls_removed
            assessments.append(
                self.analyzer.assess_claim(
                    bundle.claim,
                    bundle.evidence,
                    provider_status=bundle.provider_status,
                    provider_name=bundle.provider_name,
                    is_mock=bundle.is_mock,
                    provider_error=bundle.error_message,
                )
            )

        overall_verdict, summary = _rollup_overall_verdict(assessments)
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
            report_limitations.append(
                f"Filtered {invalid_urls_total} unsafe or invalid source URL(s) via SSRF protection."
            )
        if duplicates_removed_total > 0:
            report_limitations.append(
                f"Deduplicated {duplicates_removed_total} redundant source URL(s)."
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
            persisted=persisted,
            persistence_notice=persistence_notice,
            input_text=text.strip(),
            overall_verdict=overall_verdict,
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
