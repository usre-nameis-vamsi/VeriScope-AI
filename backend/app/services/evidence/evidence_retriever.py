"""Orchestrates external evidence retrieval, credibility ranking, and normalization."""

from __future__ import annotations

from dataclasses import dataclass

from .claim_extractor import (
    ExtractedClaimDraft,
    build_core_search_query,
    classify_claim_topic,
)
from .evidence_normalizer import EvidenceNormalizer, NormalizedEvidence
from .search_provider import ProviderStatus, RawSearchResult, SearchProvider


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


class EvidenceRetriever:
    """Retrieves, validates, ranks primary sources, and deduplicates evidence."""

    def __init__(
        self,
        provider: SearchProvider,
        normalizer: EvidenceNormalizer | None = None,
        max_results_per_claim: int = 5,
        resolve_dns: bool = False,
    ) -> None:
        self.provider = provider
        self.normalizer = normalizer or EvidenceNormalizer()
        self.max_results_per_claim = max_results_per_claim
        self.resolve_dns = resolve_dns

    def retrieve_for_claims(
        self,
        claims: list[ExtractedClaimDraft],
    ) -> list[ClaimRetrievalBundle]:
        bundles: list[ClaimRetrievalBundle] = []
        for claim in claims:
            topic_profile = classify_claim_topic(claim.cleaned_claim)
            combined_raw: list[RawSearchResult] = []

            # Stage 1: Claim-aware primary-domain search when relevant topic domains apply
            if topic_profile.recommended_domains:
                targeted_query = build_core_search_query(claim.cleaned_claim)
                targeted_res = self.provider.search_domains(
                    targeted_query,
                    include_domains=list(topic_profile.recommended_domains),
                    max_results=min(4, self.max_results_per_claim),
                )
                if targeted_res is not None and targeted_res.status == "ok":
                    combined_raw.extend(targeted_res.results)

            # Stage 2: General search always runs as fallback & broad coverage
            general_res = self.provider.search(
                claim.search_query, max_results=self.max_results_per_claim
            )
            if general_res.results:
                combined_raw.extend(general_res.results)

            normalized, stats = self.normalizer.normalize_results(
                claim_id=claim.claim_id,
                raw_results=combined_raw,
                provider_name=general_res.provider_name,
                is_mock=general_res.is_mock,
                resolve_dns=self.resolve_dns,
                is_space_claim=topic_profile.is_space,
                claim_text=claim.cleaned_claim,
            )
            trimmed = normalized[: self.max_results_per_claim]

            effective_status = (
                "ok"
                if (general_res.status == "ok" or len(trimmed) > 0)
                else general_res.status
            )
            bundles.append(
                ClaimRetrievalBundle(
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
                )
            )
        return bundles
