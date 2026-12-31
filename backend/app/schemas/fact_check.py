"""Pydantic request and response schemas for Phase 6 fact-checking endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

VerdictType = Literal[
    "SUPPORTED",
    "CONTRADICTED",
    "MIXED_EVIDENCE",
    "INSUFFICIENT_EVIDENCE",
]
CompletenessStatus = Literal[
    "complete",
    "partial_support_incomplete",
    "partial_contradiction_incomplete",
    "incomplete_coverage",
    "unverified",
]
ComponentAnalysisStatus = Literal[
    "evaluated",
    "not_applicable_single_claim",
    "unavailable_persisted_snapshot",
]
EvidenceClassificationType = Literal[
    "SUPPORTING",
    "CONTRADICTING",
    "NEUTRAL",
    "INSUFFICIENT_INFORMATION",
]


class FactCheckAnalyzeRequest(BaseModel):
    """Input payload for claim extraction and external evidence investigation."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "text": "Official quarterly data showed unemployment fell below 5 percent in the fourth quarter.",
                "include_ml_comparison": True,
                "max_claims": 5,
            }
        },
    )

    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Statement, claim, or short article excerpt to investigate (1 to 10,000 characters).",
    )
    include_ml_comparison: bool = Field(
        default=True,
        description="When true, includes the frozen ML linguistic baseline separately from evidence results.",
    )
    max_claims: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for maximum extracted factual claims (1 to 20).",
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text for fact-checking cannot be empty or whitespace-only.")
        return value


class EvidenceItemSchema(BaseModel):
    """Normalized retrieved external (or clearly labelled mock) evidence item."""

    model_config = ConfigDict(extra="forbid")

    id: str
    claim_id: str
    title: str
    publisher: str = ""
    publisher_domain: str
    normalized_domain: str = ""
    url: str
    excerpt: str
    publication_date: str | None
    author: str | None = None
    retrieved_at: datetime
    classification: EvidenceClassificationType
    directness: Literal["direct", "indirect"]
    classification_reason: str
    relevance_score: float
    source_tier: Literal["primary", "secondary"] = "secondary"
    official_status: str = "general_web"
    source_quality_level: str = "standard_provenance"
    source_quality_rationale: str = ""
    metadata_completeness: Literal["complete", "partial", "minimal"] = "partial"
    is_syndicated_duplicate: bool = False
    independence_note: str | None = None
    shared_origin_source: str | None = None
    shared_origin_reason: str | None = None
    temporal_relevance: Literal[
        "current",
        "historical_appropriate",
        "potentially_outdated",
        "undated",
    ] | None = None
    is_mock: bool
    source_metadata: dict[str, Any] = Field(default_factory=dict)


class ComponentAssessmentSchema(BaseModel):
    """Per-component evaluation when a compound claim contains multiple assertions."""

    model_config = ConfigDict(extra="forbid")

    component_index: int
    component_text: str
    verdict: VerdictType
    explanation: str
    supporting_sources: list[str] = Field(default_factory=list)
    contradicting_sources: list[str] = Field(default_factory=list)


class DisagreementSummarySchema(BaseModel):
    """Structured explanation of source disagreements without naive majority counting."""

    model_config = ConfigDict(extra="forbid")

    has_conflict: bool
    conflict_type: Literal["stance_conflict", "component_conflict", "temporal_conflict"]
    supporting_independent_publishers: int
    contradicting_independent_publishers: int
    primary_supporting_count: int
    primary_contradicting_count: int
    summary: str
    disagreement_points: list[str] = Field(default_factory=list)


class TemporalAssessmentSchema(BaseModel):
    """Claim-specific temporal relevance and evidence freshness status."""

    model_config = ConfigDict(extra="forbid")

    is_time_sensitive: bool
    is_historical_fixed_event: bool
    temporal_status: str
    reference_year: int
    newest_evidence_year: int | None = None
    oldest_evidence_year: int | None = None
    outdated_evidence_count: int = 0
    undated_evidence_count: int = 0
    summary: str


class CitationSchema(BaseModel):
    """Traceable source citation reference."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    title: str
    publisher_domain: str
    url: str
    publication_date: str | None
    classification: EvidenceClassificationType


class ClaimAssessmentSchema(BaseModel):
    """Per-claim extracted wording, search query, verdict, and separated evidence buckets."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    claim_index: int
    original_text: str
    cleaned_claim: str
    search_query: str
    verdict: VerdictType
    explanation: str
    evidence_coverage: str
    supporting_evidence: list[EvidenceItemSchema]
    contradicting_evidence: list[EvidenceItemSchema]
    neutral_evidence: list[EvidenceItemSchema]
    insufficient_evidence: list[EvidenceItemSchema]
    primary_sources: list[EvidenceItemSchema] = Field(default_factory=list)
    secondary_sources: list[EvidenceItemSchema] = Field(default_factory=list)
    total_source_count: int = 0
    unique_publisher_count: int = 0
    supporting_unique_publisher_count: int = 0
    contradicting_unique_publisher_count: int = 0
    primary_source_count: int = 0
    relevant_primary_source_count: int = 0
    secondary_source_count: int = 0
    syndicated_duplicate_count: int = 0
    primary_source_status: str = "no_primary_found"
    primary_source_coverage_note: str = ""
    evidence_strength: Literal["strong", "moderate", "weak", "insufficient"] = "insufficient"
    evidence_strength_rationale: str = ""
    disagreement_summary: DisagreementSummarySchema | None = None
    temporal_assessment: TemporalAssessmentSchema | None = None
    component_assessments: list[ComponentAssessmentSchema] = Field(default_factory=list)
    component_analysis_status: ComponentAnalysisStatus = "not_applicable_single_claim"
    component_analysis_note: str | None = None
    independence_summary: str = ""
    citations: list[CitationSchema]
    limitations: list[str]


class MLLinguisticSnapshot(BaseModel):
    """
    Separately displayed ML linguistic prediction from the frozen Phase 1.4 baseline.
    Never merged with or represented as external factual verification.
    """

    model_config = ConfigDict(extra="forbid")

    status: str
    prediction: str | None
    probabilities: dict[str, float] | None
    confidence: float | None
    abstained: bool
    model_version: str
    separation_notice: str


class SkippedClaimSchema(BaseModel):
    """Explicit record for any submitted claim not evaluated in full."""

    model_config = ConfigDict(extra="forbid")

    claim_index: int
    original_text: str
    reason: str
    status: Literal[
        "skipped_duplicate",
        "skipped_non_factual",
        "skipped_limit_exceeded",
        "failed",
        "pending",
    ]


class AnalysisCoverageSchema(BaseModel):
    """Claim extraction and verification completeness accounting."""

    model_config = ConfigDict(extra="forbid")

    submitted_count: int = 0
    extracted_count: int = 0
    evaluated_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    pending_count: int = 0
    coverage_percentage: float = 0.0
    completeness_status: CompletenessStatus = "complete"
    provider_requests_used: int = 0
    skipped_claims: list[SkippedClaimSchema] = Field(default_factory=list)


class FactCheckReportResponse(BaseModel):
    """Complete Phase 6 investigation report with separated ML & evidence layers."""

    model_config = ConfigDict(extra="forbid")

    report_id: str | None = None
    user_id: str | None = None
    analysis_type: str | None = None
    batch_id: str | None = None
    batch_index: int | None = None
    persisted: bool = False
    persistence_notice: str | None = None
    input_text: str
    overall_verdict: VerdictType
    completeness_status: CompletenessStatus | None = None
    coverage: AnalysisCoverageSchema | None = None
    summary: str
    provider_name: str
    provider_is_mock: bool
    provider_status: str
    ml_linguistic_assessment: MLLinguisticSnapshot | None = None
    claims: list[ClaimAssessmentSchema]
    limitations: list[str]
    created_at: datetime
    disclaimer: str


class EvidenceBatchRequest(BaseModel):
    """Payload for Mode B: Evidence-Based Verification Batch Analysis."""

    model_config = ConfigDict(extra="forbid")

    items: list[Any] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="1 to 20 independent claims or statements to verify against external evidence.",
    )
    include_ml_comparison: bool = Field(
        default=False,
        description="When true, attaches the frozen ML linguistic baseline separately for each item.",
    )
    max_claims_per_item: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional per-item claim extraction cap (defaults to server config).",
    )


class EvidenceBatchItemResponse(BaseModel):
    """Per-item outcome within an evidence-based verification batch."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(..., ge=0)
    input_text: str
    status: Literal["completed", "failed", "invalid_input"]
    error: str | None = None
    report: FactCheckReportResponse | None = None


class EvidenceBatchResponse(BaseModel):
    """Aggregated response for POST /api/v1/fact-check/batch preserving input order."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str
    total_requested: int = Field(..., ge=1)
    completed_count: int = Field(..., ge=0)
    failed_count: int = Field(..., ge=0)
    invalid_count: int = Field(..., ge=0)
    persisted_count: int = Field(..., ge=0)
    provider_name: str
    provider_is_mock: bool
    total_provider_requests_used: int = Field(default=0, ge=0)
    verdict_counts: dict[str, int]
    items: list[EvidenceBatchItemResponse]
    created_at: datetime
    disclaimer: str


class FactCheckHistoryItem(BaseModel):
    """Summary row for authenticated user's saved fact-check reports."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID
    user_id: uuid.UUID | None
    analysis_type: str | None = None
    batch_id: uuid.UUID | None = None
    batch_index: int | None = None
    input_text: str
    overall_verdict: VerdictType
    completeness_status: CompletenessStatus | None = None
    coverage: AnalysisCoverageSchema | None = None
    summary: str
    provider_name: str
    provider_is_mock: bool
    claim_count: int
    created_at: datetime


class FactCheckHistoryListResponse(BaseModel):
    """Paginated fact-check report history envelope."""

    model_config = ConfigDict(extra="forbid")

    items: list[FactCheckHistoryItem]
    total: int = Field(..., ge=0)
    page: int = Field(..., ge=1)
    page_size: int = Field(..., ge=1)
    total_pages: int = Field(..., ge=0)


class DeleteFactCheckReportResponse(BaseModel):
    """Confirmation returned when deleting an owned fact-check report."""

    model_config = ConfigDict(extra="forbid")

    deleted: bool
    report_id: uuid.UUID
    deletion_policy: str
