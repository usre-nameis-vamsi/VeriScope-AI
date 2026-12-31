"""Orchestrates external evidence retrieval, credibility ranking, caching, and normalization."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import threading
import uuid

from backend.app.core.rate_limit import BoundedRateLimiter, RateLimitExceededError as QuotaExceededError
from .claim_extractor import (
    ExtractedClaimDraft,
    build_core_search_query,
    classify_claim_topic,
)
from .evidence_normalizer import (
    EvidenceNormalizer,
    NormalizedEvidence,
    finalize_domain_independence,
)
from .retrieval_cache import BoundedRetrievalCache
from .search_provider import (
    ProviderStatus,
    RawSearchResult,
    SearchProvider,
    SearchProviderResponse,
    outbound_budget_scope,
)
from .temporal_relevance import analyze_claim_temporality


def _select_diverse_top_results(
    ranked_items: list[NormalizedEvidence],
    max_results: int,
) -> list[NormalizedEvidence]:
    """
    Preserve top primary sources while preventing one official domain from filling
    all result slots when independent domains are also retrieved.
    """
    if len(ranked_items) <= max_results:
        return list(ranked_items)

    unique_domains = {item.normalized_domain for item in ranked_items if item.normalized_domain}
    if len(unique_domains) <= 1:
        return ranked_items[:max_results]

    per_domain_cap = 2 if len(unique_domains) >= 3 else 3
    selected: list[NormalizedEvidence] = []
    selected_ids: set[str] = set()
    domain_counts: dict[str, int] = {}

    for item in ranked_items:
        dom = item.normalized_domain or item.publisher_domain
        if domain_counts.get(dom, 0) >= per_domain_cap:
            continue
        selected.append(item)
        selected_ids.add(item.evidence_id)
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
        if len(selected) >= max_results:
            return selected

    for item in ranked_items:
        if item.evidence_id in selected_ids:
            continue
        selected.append(item)
        if len(selected) >= max_results:
            break
    return selected


@dataclass(frozen=True)
class ClaimRetrievalBundle:
    """Retrieved & normalized evidence items for one claim plus provider metadata."""

    claim: ExtractedClaimDraft
    evidence: list[NormalizedEvidence]
    provider_name: str
    is_mock: bool
    provider_status: ProviderStatus
    error_message: str | None
    invalid_urls_filtered: int
    duplicate_urls_removed: int
    syndicated_duplicates_flagged: int = 0
    topic_domain: str = "general_public"
    provider_requests_used: int = 0
    url_rejection_breakdown: dict[str, int] = field(default_factory=dict)
    cache_hits: int = 0
    cache_misses: int = 0


class EvidenceRetriever:
    """Retrieves, caches, deduplicates, ranks primary sources, and normalizes evidence."""

    def __init__(
        self,
        provider: SearchProvider,
        normalizer: EvidenceNormalizer | None = None,
        max_results_per_claim: int = 5,
        resolve_dns: bool = False,
        cache: BoundedRetrievalCache | None = None,
        max_claim_concurrency: int = 3,
        provider_max_concurrent: int = 4,
        provider_minute_budget: int = 60,
    ) -> None:
        self.provider = provider
        self.normalizer = normalizer or EvidenceNormalizer()
        self.max_results_per_claim = max_results_per_claim
        self.resolve_dns = resolve_dns
        self.cache = cache if cache is not None else BoundedRetrievalCache(enabled=False)
        self.max_claim_concurrency = max(1, int(max_claim_concurrency))
        self._provider_semaphore = threading.Semaphore(max(1, int(provider_max_concurrent)))
        self._provider_quota = BoundedRateLimiter(
            max_requests=max(1, int(provider_minute_budget)),
            window_seconds=60,
            max_keys=16,
            bucket="evidence_provider_quota",
        )

    @staticmethod
    def _effective_cache_scope(
        *,
        topic_name: str,
        query_text: str,
        caller_scope: str | None,
    ) -> str:
        """
        Keep authenticated user caches isolated (`user:<uuid>`), isolate arbitrary private
        or general-public queries (`req:<uuid>`), and share anonymous cache entries ONLY for
        sanitized non-personal public-topic queries.
        """
        if caller_scope:
            norm_caller = caller_scope.strip()
            if norm_caller.startswith("user:") or norm_caller.startswith("batch:") or norm_caller.startswith("req:"):
                return norm_caller
        has_private_markers = "@" in query_text or len(query_text) > 220
        if topic_name != "general_public" and not has_private_markers:
            return "anon:public"
        return f"req:{uuid.uuid4()}"

    def _run_guarded_provider(
        self,
        fn,
    ) -> SearchProviderResponse:
        if not self.provider.is_mock and self._provider_quota.is_exhausted("global"):
            return SearchProviderResponse(
                provider_name=self.provider.name,
                is_mock=False,
                status="rate_limited",
                results=[],
                error_message="Application external provider request budget reached; try again shortly.",
                outbound_requests_count=0,
            )
        consume_fn = (lambda: self._provider_quota.check("global")) if not self.provider.is_mock else None
        with self._provider_semaphore, outbound_budget_scope(consume_fn) as tracker:
            resp = fn()
        used = int(tracker.get("count", 0))
        if not self.provider.is_mock and used == 0:
            # Custom non-HTTP SearchProvider subclasses bypass `_request_with_bounded_retry`:
            # charge one quota slot so provider budget accounting always applies.
            try:
                self._provider_quota.check("global")
            except QuotaExceededError:
                return SearchProviderResponse(
                    provider_name=self.provider.name,
                    is_mock=False,
                    status="rate_limited",
                    results=[],
                    error_message="Application external provider request budget reached; try again shortly.",
                    outbound_requests_count=0,
                )
            used = 1
        elif self.provider.is_mock and used == 0:
            used = 1
        return replace(resp, outbound_requests_count=used)

    def _cached_search(
        self,
        *,
        query: str,
        max_results: int,
        time_sensitive: bool,
        cache_scope: str,
    ) -> tuple[SearchProviderResponse, bool, bool]:
        key = BoundedRetrievalCache.build_key(
            provider_name=self.provider.name,
            query=query,
            max_results=max_results,
            include_domains=None,
            is_mock=self.provider.is_mock,
            time_sensitive=time_sensitive,
            cache_scope=cache_scope,
        )
        lookup = self.cache.get_or_execute(
            key,
            lambda: self._run_guarded_provider(lambda: self.provider.search(query, max_results=max_results)),
            time_sensitive=time_sensitive,
        )
        return lookup.response, lookup.cache_hit, lookup.external_request_executed

    def _cached_search_domains(
        self,
        *,
        query: str,
        include_domains: list[str],
        max_results: int,
        time_sensitive: bool,
        cache_scope: str,
    ) -> tuple[SearchProviderResponse | None, bool, bool]:
        search_domains_fn = getattr(self.provider, "search_domains", None)
        if not callable(search_domains_fn):
            return None, False, False

        key = BoundedRetrievalCache.build_key(
            provider_name=self.provider.name,
            query=query,
            max_results=max_results,
            include_domains=include_domains,
            is_mock=self.provider.is_mock,
            time_sensitive=time_sensitive,
            cache_scope=cache_scope,
        )
        cached = self.cache.get(key)
        if cached is not None:
            resp, _ = cached
            return resp, True, False

        lookup = self.cache.get_or_execute(
            key,
            lambda: self._run_guarded_provider(
                lambda: (
                    search_domains_fn(query, include_domains=include_domains, max_results=max_results)
                    or SearchProviderResponse(
                        provider_name=self.provider.name,
                        is_mock=self.provider.is_mock,
                        status="unavailable",
                        results=[],
                    )
                )
            ),
            time_sensitive=time_sensitive,
        )
        if lookup.response.status == "unavailable" and not lookup.response.results and not lookup.response.error_message:
            self.cache.invalidate(key)
            return None, False, False
        return lookup.response, lookup.cache_hit, lookup.external_request_executed

    def _retrieve_single_claim(
        self,
        claim: ExtractedClaimDraft,
        *,
        cache_scope: str | None = None,
    ) -> ClaimRetrievalBundle:
        topic_profile = classify_claim_topic(claim.cleaned_claim)
        is_ts = analyze_claim_temporality(claim.cleaned_claim).is_time_sensitive
        eff_scope = self._effective_cache_scope(
            topic_name=topic_profile.topic,
            query_text=claim.cleaned_claim,
            caller_scope=cache_scope,
        )
        combined_raw: list[RawSearchResult] = []
        req_count = 0
        cache_hits = 0
        cache_misses = 0

        # Stage 1: Claim-aware primary-domain search when relevant topic domains apply
        search_domains_fn = getattr(self.provider, "search_domains", None)
        if topic_profile.recommended_domains and callable(search_domains_fn):
            targeted_query = build_core_search_query(claim.cleaned_claim)
            targeted_res, hit, ext_exec = self._cached_search_domains(
                query=targeted_query,
                include_domains=list(topic_profile.recommended_domains),
                max_results=min(4, self.max_results_per_claim),
                time_sensitive=is_ts,
                cache_scope=eff_scope,
            )
            if targeted_res is not None:
                if ext_exec:
                    req_count += (
                        targeted_res.outbound_requests_count
                        if targeted_res.outbound_requests_count is not None
                        else 1
                    )
                    cache_misses += 1
                elif hit:
                    cache_hits += 1
                if targeted_res.status == "ok":
                    combined_raw.extend(targeted_res.results)

        # Stage 2: General search always runs as fallback & broad coverage
        general_res, g_hit, g_ext = self._cached_search(
            query=claim.search_query,
            max_results=self.max_results_per_claim,
            time_sensitive=is_ts,
            cache_scope=eff_scope,
        )
        if g_ext:
            req_count += (
                general_res.outbound_requests_count
                if general_res.outbound_requests_count is not None
                else 1
            )
            cache_misses += 1
        elif g_hit:
            cache_hits += 1
        if general_res.results:
            combined_raw.extend(general_res.results)

        # Bounded secondary authoritative retry (max 1 extra call) if Stage 1 had 0 hits on authoritative topic
        if (
            topic_profile.recommended_domains
            and callable(search_domains_fn)
            and not combined_raw
            and general_res.status == "ok"
        ):
            broad_auth, b_hit, b_ext = self._cached_search_domains(
                query=claim.cleaned_claim[:120],
                include_domains=list(topic_profile.recommended_domains[:4]),
                max_results=min(3, self.max_results_per_claim),
                time_sensitive=is_ts,
                cache_scope=eff_scope,
            )
            if broad_auth is not None:
                if b_ext:
                    req_count += (
                        broad_auth.outbound_requests_count
                        if broad_auth.outbound_requests_count is not None
                        else 1
                    )
                    cache_misses += 1
                elif b_hit:
                    cache_hits += 1
                if broad_auth.status == "ok":
                    combined_raw.extend(broad_auth.results)

        normalized, stats = self.normalizer.normalize_results(
            claim_id=claim.claim_id,
            raw_results=combined_raw,
            provider_name=general_res.provider_name,
            is_mock=general_res.is_mock,
            resolve_dns=self.resolve_dns,
            is_space_claim=topic_profile.is_space,
            claim_text=claim.cleaned_claim,
        )
        trimmed = finalize_domain_independence(
            _select_diverse_top_results(normalized, self.max_results_per_claim)
        )

        effective_status = (
            "ok"
            if (general_res.status == "ok" or len(trimmed) > 0)
            else general_res.status
        )
        return ClaimRetrievalBundle(
            claim=claim,
            evidence=trimmed,
            provider_name=general_res.provider_name,
            is_mock=general_res.is_mock,
            provider_status=effective_status,
            error_message=(
                None if effective_status == "ok" else general_res.error_message
            ),
            invalid_urls_filtered=stats.invalid_urls_filtered,
            duplicate_urls_removed=stats.duplicate_urls_removed,
            syndicated_duplicates_flagged=stats.syndicated_duplicates_flagged,
            topic_domain=topic_profile.topic,
            provider_requests_used=req_count,
            url_rejection_breakdown=stats.url_rejection_breakdown,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
        )

    def retrieve_for_claims(
        self,
        claims: list[ExtractedClaimDraft],
        *,
        cache_scope: str | None = None,
    ) -> list[ClaimRetrievalBundle]:
        if not claims:
            return []
        if len(claims) == 1 or self.max_claim_concurrency <= 1:
            return [self._retrieve_single_claim(c, cache_scope=cache_scope) for c in claims]

        workers = max(1, min(self.max_claim_concurrency, len(claims)))
        ordered: list[ClaimRetrievalBundle | None] = [None] * len(claims)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self._retrieve_single_claim, claim, cache_scope=cache_scope): idx
                for idx, claim in enumerate(claims)
            }
            for fut, idx in futures.items():
                ordered[idx] = fut.result()
        return [b for b in ordered if b is not None]

    def reformulate_location_search(
        self,
        bundle: ClaimRetrievalBundle,
        *,
        neutral_query: str,
        cache_scope: str | None = None,
    ) -> ClaimRetrievalBundle:
        """
        Execute at most one bounded neutral search query for geographic location claims
        when initial retrieval yielded insufficient direct evidence (D05).
        """
        topic_profile = classify_claim_topic(bundle.claim.cleaned_claim)
        is_ts = analyze_claim_temporality(bundle.claim.cleaned_claim).is_time_sensitive
        eff_scope = self._effective_cache_scope(
            topic_name=topic_profile.topic,
            query_text=bundle.claim.cleaned_claim,
            caller_scope=cache_scope,
        )
        extra_res, extra_hit, extra_ext = self._cached_search(
            query=neutral_query,
            max_results=min(4, self.max_results_per_claim),
            time_sensitive=is_ts,
            cache_scope=eff_scope,
        )
        req_count = bundle.provider_requests_used + (1 if extra_ext else 0)
        cache_hits = bundle.cache_hits + (1 if extra_hit else 0)
        cache_misses = bundle.cache_misses + (1 if extra_ext else 0)
        if not extra_res.results:
            return ClaimRetrievalBundle(
                claim=bundle.claim,
                evidence=bundle.evidence,
                provider_name=bundle.provider_name,
                is_mock=bundle.is_mock,
                provider_status=bundle.provider_status,
                error_message=bundle.error_message,
                invalid_urls_filtered=bundle.invalid_urls_filtered,
                duplicate_urls_removed=bundle.duplicate_urls_removed,
                syndicated_duplicates_flagged=bundle.syndicated_duplicates_flagged,
                topic_domain=bundle.topic_domain,
                provider_requests_used=req_count,
                url_rejection_breakdown=bundle.url_rejection_breakdown,
                cache_hits=cache_hits,
                cache_misses=cache_misses,
            )

        normalized_extra, stats_extra = self.normalizer.normalize_results(
            claim_id=bundle.claim.claim_id,
            raw_results=extra_res.results,
            provider_name=extra_res.provider_name,
            is_mock=extra_res.is_mock,
            resolve_dns=self.resolve_dns,
            is_space_claim=topic_profile.is_space,
            claim_text=bundle.claim.cleaned_claim,
        )
        seen_urls = {ev.url for ev in bundle.evidence}
        merged = list(bundle.evidence) + [ev for ev in normalized_extra if ev.url not in seen_urls]
        merged.sort(key=lambda ev: (ev.source_tier == "primary", ev.rank_score, ev.relevance_score), reverse=True)
        trimmed = finalize_domain_independence(
            _select_diverse_top_results(merged, self.max_results_per_claim)
        )
        combined_breakdown = dict(bundle.url_rejection_breakdown)
        for k, v in stats_extra.url_rejection_breakdown.items():
            combined_breakdown[k] = combined_breakdown.get(k, 0) + v

        return ClaimRetrievalBundle(
            claim=bundle.claim,
            evidence=trimmed,
            provider_name=bundle.provider_name,
            is_mock=bundle.is_mock,
            provider_status="ok" if trimmed else bundle.provider_status,
            error_message=None if trimmed else bundle.error_message,
            invalid_urls_filtered=bundle.invalid_urls_filtered + stats_extra.invalid_urls_filtered,
            duplicate_urls_removed=bundle.duplicate_urls_removed + stats_extra.duplicate_urls_removed,
            syndicated_duplicates_flagged=bundle.syndicated_duplicates_flagged + stats_extra.syndicated_duplicates_flagged,
            topic_domain=bundle.topic_domain,
            provider_requests_used=req_count,
            url_rejection_breakdown=combined_breakdown,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
        )
