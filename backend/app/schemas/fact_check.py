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
        le=10,
        description="Optional override for maximum extracted factual claims (1 to 10).",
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
    is_mock: bool
    source_metadata: dict[str, Any] = Field(default_factory=dict)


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
    primary_source_count: int = 0
    relevant_primary_source_count: int = 0
    secondary_source_count: int = 0
    syndicated_duplicate_count: int = 0
    primary_source_status: str = "no_primary_found"
    primary_source_coverage_note: str = ""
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


class FactCheckReportResponse(BaseModel):
    """Complete Phase 6 investigation report with separated ML & evidence layers."""

    model_config = ConfigDict(extra="forbid")

    report_id: str | None = None
    user_id: str | None = None
    persisted: bool = False
    persistence_notice: str | None = None
    input_text: str
    overall_verdict: VerdictType
    summary: str
    provider_name: str
    provider_is_mock: bool
    provider_status: str
    ml_linguistic_assessment: MLLinguisticSnapshot | None = None
    claims: list[ClaimAssessmentSchema]
    limitations: list[str]
    created_at: datetime
    disclaimer: str


class FactCheckHistoryItem(BaseModel):
    """Summary row for authenticated user's saved fact-check reports."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID
    user_id: uuid.UUID | None
    input_text: str
    overall_verdict: VerdictType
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
