"""Modular evidence retrieval and fact-checking components."""

from .claim_extractor import (
    ClaimExtractor,
    ExtractedClaimDraft,
    HeuristicClaimExtractor,
    is_space_related_claim,
)
from .evidence_analyzer import (
    AssessmentVerdict,
    ClaimAssessmentResult,
    ClassifiedEvidence,
    EvidenceAnalyzer,
    EvidenceClass,
)
from .evidence_normalizer import EvidenceNormalizer, NormalizationStats, NormalizedEvidence
from .evidence_retriever import ClaimRetrievalBundle, EvidenceRetriever
from .search_provider import (
    MockSearchProvider,
    RawSearchResult,
    SearchProvider,
    SearchProviderResponse,
    SerperSearchProvider,
    TavilySearchProvider,
    UnavailableSearchProvider,
    WikipediaSearchProvider,
    create_search_provider,
    validate_external_url,
)
from .source_credibility import (
    SourceCredibilityAssessment,
    assess_source_credibility,
    normalize_publisher_domain,
    resolve_publisher_name,
)

__all__ = [
    "AssessmentVerdict",
    "ClaimAssessmentResult",
    "ClaimExtractor",
    "ClaimRetrievalBundle",
    "ClassifiedEvidence",
    "EvidenceAnalyzer",
    "EvidenceClass",
    "EvidenceNormalizer",
    "EvidenceRetriever",
    "ExtractedClaimDraft",
    "HeuristicClaimExtractor",
    "MockSearchProvider",
    "NormalizationStats",
    "NormalizedEvidence",
    "RawSearchResult",
    "SearchProvider",
    "SearchProviderResponse",
    "SerperSearchProvider",
    "TavilySearchProvider",
    "UnavailableSearchProvider",
    "WikipediaSearchProvider",
    "create_search_provider",
    "validate_external_url",
]
