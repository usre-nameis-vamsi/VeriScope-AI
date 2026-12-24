"""Pydantic schemas for authenticated Help & Support notes."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SupportNoteCreateRequest(BaseModel):
    """Payload to create a persisted user support note."""

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(..., min_length=2, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)

    @field_validator("topic")
    @classmethod
    def clean_topic(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < 2:
            raise ValueError("Topic must contain at least 2 non-whitespace characters.")
        return cleaned

    @field_validator("message")
    @classmethod
    def clean_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Support note message cannot be empty or whitespace-only.")
        return cleaned


class SupportNoteItem(BaseModel):
    """Serialized support note record."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID
    user_id: uuid.UUID
    topic: str
    message: str
    created_at: datetime


class SupportNoteListResponse(BaseModel):
    """List of support notes owned by the authenticated user."""

    model_config = ConfigDict(extra="forbid")

    items: list[SupportNoteItem]
    total: int


class DeleteSupportNoteResponse(BaseModel):
    """Confirmation returned after deleting a support note."""

    model_config = ConfigDict(extra="forbid")

    deleted: bool = True
    note_id: uuid.UUID
