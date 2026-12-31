"""Pydantic schemas for analysis history and feedback endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FeedbackCreateRequest(BaseModel):
    """Payload to submit helpful / not_helpful feedback on an analysis record."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "feedback_type": "helpful",
                "comment": "Explanation highlighted the key statistical terms clearly.",
            }
        },
    )

    feedback_type: Literal["helpful", "not_helpful"]
    comment: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional non-PII note about prediction/explanation quality.",
    )

    @field_validator("comment")
    @classmethod
    def normalize_comment(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed if trimmed else None


class FeedbackResponse(BaseModel):
    """Persisted feedback item returned by API."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID
    analysis_id: uuid.UUID
    feedback_type: Literal["helpful", "not_helpful"]
    comment: str | None
    created_at: datetime


class HistorySummaryItem(BaseModel):
    """Summary row for paginated analysis history listing."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID
    user_id: uuid.UUID | None = None
    analysis_type: str | None = None
    batch_id: uuid.UUID | None = None
    batch_index: int | None = None
    statement: str
    prediction: Literal["TRUE", "FALSE", "UNCERTAIN"]
    true_probability: float
    false_probability: float
    confidence: float
    abstained: bool
    abstention_reason: str | None
    model_version: str
    created_at: datetime
    feedback_count: int = 0


class HistoryDetailResponse(BaseModel):
    """Full analysis record including stored explanation JSON and feedback items."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID
    user_id: uuid.UUID | None = None
    analysis_type: str | None = None
    batch_id: uuid.UUID | None = None
    batch_index: int | None = None
    statement: str
    prediction: Literal["TRUE", "FALSE", "UNCERTAIN"]
    true_probability: float
    false_probability: float
    confidence: float
    abstained: bool
    abstention_reason: str | None
    model_version: str
    explanation: dict[str, Any] | None
    created_at: datetime
    feedback_items: list[FeedbackResponse] = Field(default_factory=list)
    disclaimer: str


class HistoryListResponse(BaseModel):
    """Paginated response envelope for GET /api/v1/history."""

    model_config = ConfigDict(extra="forbid")

    items: list[HistorySummaryItem]
    total: int = Field(..., ge=0)
    page: int = Field(..., ge=1)
    page_size: int = Field(..., ge=1)
    total_pages: int = Field(..., ge=0)


class DeleteAnalysisResponse(BaseModel):
    """Confirmation payload for DELETE /api/v1/history/{analysis_id}."""

    model_config = ConfigDict(extra="forbid")

    deleted: bool
    analysis_id: uuid.UUID
    deletion_policy: str
