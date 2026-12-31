"""Prediction API request and batch response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.inference.schemas import PredictionResponse


class ApiPredictionResponse(PredictionResponse):
    """Extends core PredictionResponse with optional PostgreSQL persistence metadata."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: str | None = None
    user_id: str | None = None
    analysis_type: str | None = None
    batch_id: str | None = None
    batch_index: int | None = None
    persisted: bool = False
    persistence_error: str | None = None


class PredictRequest(BaseModel):
    """Input payload for single-statement classification and explanation."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "statement": (
                    "Barack Obama is only the second Democrat in the last 75 years "
                    "to win Ohio twice with more than 50 percent of the vote."
                ),
                "include_explanation": True,
                "abstention_threshold": 0.60,
                "top_n_features": 8,
            }
        },
    )

    statement: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="News headline or political claim text to analyze (1 to 10,000 characters).",
    )
    include_explanation: bool = Field(
        default=True,
        description="Whether to include local TF-IDF log-odds feature contributions.",
    )
    abstention_threshold: float | None = Field(
        default=None,
        ge=0.5,
        le=1.0,
        description=(
            "Optional confidence threshold in [0.5, 1.0]. Predictions below this "
            "confidence return status='abstained' and prediction='UNCERTAIN'."
        ),
    )
    top_n_features: int = Field(
        default=8,
        ge=1,
        le=25,
        description="Maximum number of supporting and opposing features in explanation.",
    )

    @field_validator("statement")
    @classmethod
    def statement_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Statement cannot be empty or whitespace-only.")
        return value


class BatchPredictRequest(BaseModel):
    """Input payload for controlled batch classification (max 20 items)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "statements": [
                    "Unemployment fell below 5 percent in the fourth quarter.",
                    "The new health care law will cut $500 billion from Medicare.",
                ],
                "include_explanation": False,
                "abstention_threshold": 0.60,
            }
        },
    )

    statements: list[Any] = Field(
        ...,
        min_length=1,
        max_length=20,
        description=(
            "List of 1 to 20 items to evaluate. Invalid individual items are preserved "
            "in-place with status='invalid_input' rather than silently dropped."
        ),
    )
    include_explanation: bool = Field(
        default=True,
        description="Whether to include local explanations for valid statements.",
    )
    abstention_threshold: float | None = Field(
        default=None,
        ge=0.5,
        le=1.0,
        description="Optional confidence threshold in [0.5, 1.0] applied to each valid statement.",
    )
    top_n_features: int = Field(
        default=8,
        ge=1,
        le=25,
        description="Maximum number of supporting and opposing features per explanation.",
    )


class BatchPredictItem(BaseModel):
    """Indexed prediction outcome within a batch response."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(..., ge=0)
    result: ApiPredictionResponse


class BatchPredictResponse(BaseModel):
    """Batch prediction response containing an explicit outcome for every input item."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str | None = None
    total_requested: int = Field(..., ge=1)
    classified_count: int = Field(..., ge=0)
    abstained_count: int = Field(..., ge=0)
    invalid_count: int = Field(..., ge=0)
    persisted_count: int = Field(default=0, ge=0)
    model_version: str
    results: list[BatchPredictItem]
    disclaimer: str
