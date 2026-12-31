"""Typed Pydantic response contracts for VeriScope AI inference."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ProbabilityBreakdown(BaseModel):
    """Class probability estimates summing to 1.0."""

    model_config = ConfigDict(extra="forbid")

    TRUE: float = Field(..., ge=0.0, le=1.0)
    FALSE: float = Field(..., ge=0.0, le=1.0)


class ExplanationFeatureItem(BaseModel):
    """Single active TF-IDF feature contribution in JSON-serializable form."""

    model_config = ConfigDict(extra="forbid")

    term: str
    tfidf_weight: float
    coefficient: float
    contribution: float
    direction: Literal["TRUE", "FALSE"]


class VocabularyCoveragePayload(BaseModel):
    """Frozen TF-IDF vocabulary coverage metrics for meaningful input tokens."""

    model_config = ConfigDict(extra="forbid")

    total_tokens: int = Field(..., ge=0)
    meaningful_tokens: int = Field(..., ge=0)
    in_vocabulary_tokens: int = Field(..., ge=0)
    oov_terms: list[str] = Field(default_factory=list)
    oov_count: int = Field(..., ge=0)
    coverage_ratio: float = Field(..., ge=0.0, le=1.0)
    is_low_coverage: bool
    coverage_level: Literal["high", "limited", "low"]
    notice: str


class ExplanationPayload(BaseModel):
    """Structured local linguistic explanation or unavailability notice."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    status: Literal["included", "omitted", "unavailable"]
    reason: str | None = None
    cleaned_statement: str | None = None
    intercept: float | None = None
    decision_score: float | None = None
    active_feature_count: int = 0
    low_influence_feature_count: int = 0
    positive_contributions: list[ExplanationFeatureItem] = Field(default_factory=list)
    negative_contributions: list[ExplanationFeatureItem] = Field(default_factory=list)
    summary: str | None = None
    limitation_notice: str | None = None
    vocabulary_coverage: VocabularyCoveragePayload | None = None


class ValidationErrorDetail(BaseModel):
    """Explicit error payload for rejected empty, missing, or malformed inputs."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str


class PredictionResponse(BaseModel):
    """Unified VeriScope AI prediction contract distinguishing classification,
    abstention, invalid input, and explanation availability.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["classified", "abstained", "invalid_input"]
    prediction: Literal["TRUE", "FALSE", "UNCERTAIN"] | None
    probabilities: ProbabilityBreakdown | None
    confidence: float | None = Field(default=None, ge=0.5, le=1.0)
    abstained: bool
    abstention_reason: str | None = None
    explanation: ExplanationPayload
    model_version: str
    disclaimer: str
    error: ValidationErrorDetail | None = None
