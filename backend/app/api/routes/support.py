"""Authenticated Help & Support notes endpoints (`/api/v1/support/notes`)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_current_user
from backend.app.db.database import get_db
from backend.app.db.models import User
from backend.app.db.repositories import SupportNoteRepository
from backend.app.schemas.common import ErrorResponse
from backend.app.schemas.support import (
    DeleteSupportNoteResponse,
    SupportNoteCreateRequest,
    SupportNoteItem,
    SupportNoteListResponse,
)

router = APIRouter(prefix="/support")


@router.get(
    "/notes",
    response_model=SupportNoteListResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid Bearer token."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="List persisted support notes for the authenticated user",
)
def list_support_notes(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SupportNoteListResponse:
    notes = SupportNoteRepository.list_notes_for_user(db, user_id=current_user.id)
    items = [SupportNoteItem.model_validate(n) for n in notes]
    return SupportNoteListResponse(items=items, total=len(items))


@router.post(
    "/notes",
    response_model=SupportNoteItem,
    status_code=status.HTTP_201_CREATED,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid Bearer token."},
        422: {"model": ErrorResponse, "description": "Empty or oversized support note."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Save a persistent support note for the authenticated user",
)
def create_support_note(
    payload: SupportNoteCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SupportNoteItem:
    created = SupportNoteRepository.create_note(
        db,
        user_id=current_user.id,
        topic=payload.topic,
        message=payload.message,
    )
    db.commit()
    return SupportNoteItem.model_validate(created)


@router.delete(
    "/notes/{note_id}",
    response_model=DeleteSupportNoteResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid Bearer token."},
        404: {"model": ErrorResponse, "description": "Support note not found."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Delete a user-owned support note",
)
def delete_support_note(
    note_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteSupportNoteResponse:
    deleted = SupportNoteRepository.delete_note(
        db,
        note_id=note_id,
        user_id=current_user.id,
    )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Support note {note_id} was not found.",
        )
    db.commit()
    return DeleteSupportNoteResponse(deleted=True, note_id=note_id)
