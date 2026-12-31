"""Analysis history and feedback REST endpoints."""

from __future__ import annotations

import math
import uuid
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_current_user
from backend.app.db.database import get_db
from backend.app.db.models import User
from backend.app.db.repositories import AnalysisRepository
from backend.app.schemas.common import ErrorResponse
from backend.app.schemas.history import (
    DeleteAnalysisResponse,
    FeedbackCreateRequest,
    FeedbackResponse,
    HistoryDetailResponse,
    HistoryListResponse,
    HistorySummaryItem,
)
from src.config import DEFAULT_DISCLAIMER

router = APIRouter()


@router.get(
    "/history",
    response_model=HistoryListResponse,
    responses={503: {"model": ErrorResponse, "description": "Database unavailable."}},
    summary="List persisted claim analyses with pagination",
    description="Returns persisted analysis records ordered newest-first, with optional prediction filter.",
)
def list_analysis_history(
    page: int = Query(default=1, ge=1, description="1-based page number."),
    page_size: int = Query(default=20, ge=1, le=100, description="Number of records per page (1-100)."),
    prediction: str | None = Query(
        default=None, description="Optional filter by prediction outcome (TRUE, FALSE, UNCERTAIN)."
    ),
    analysis_type: str | None = Query(
        default=None, max_length=32, description="Optional filter by analysis type (ml_single, ml_batch, legacy)."
    ),
    search: str | None = Query(
        default=None, max_length=200, description="Optional case-insensitive statement search query."
    ),
    date_from: datetime | None = Query(
        default=None, description="Optional ISO timestamp lower bound."
    ),
    date_to: datetime | None = Query(
        default=None, description="Optional ISO timestamp upper bound."
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    normalized_prediction: Literal["TRUE", "FALSE", "UNCERTAIN"] | None = None
    if prediction is not None and prediction.strip():
        candidate = prediction.strip().upper()
        if candidate not in {"TRUE", "FALSE", "UNCERTAIN"}:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Prediction filter must be TRUE, FALSE, or UNCERTAIN.",
            )
        normalized_prediction = candidate  # type: ignore[assignment]

    offset = (page - 1) * page_size
    records, total = AnalysisRepository.list_analyses(
        session=db,
        limit=page_size,
        offset=offset,
        prediction=normalized_prediction,
        user_id=current_user.id,
        analysis_type=analysis_type,
        search=search,
        date_from=date_from,
        date_to=date_to,
    )
    items = [
        HistorySummaryItem(
            id=rec.id,
            user_id=rec.user_id,
            analysis_type=rec.analysis_type,
            batch_id=rec.batch_id,
            batch_index=rec.batch_index,
            statement=rec.statement,
            prediction=rec.prediction,  # type: ignore[arg-type]
            true_probability=rec.true_probability,
            false_probability=rec.false_probability,
            confidence=rec.confidence,
            abstained=rec.abstained,
            abstention_reason=rec.abstention_reason,
            model_version=rec.model_version,
            created_at=rec.created_at,
            feedback_count=len(rec.feedback_items),
        )
        for rec in records
    ]
    total_pages = math.ceil(total / page_size) if total > 0 else 0
    return HistoryListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get(
    "/history/{analysis_id}",
    response_model=HistoryDetailResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Analysis record not found."},
        422: {"model": ErrorResponse, "description": "Invalid UUID path parameter."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Retrieve full details for a single persisted analysis",
)
def get_analysis_detail(
    analysis_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> HistoryDetailResponse:
    record = AnalysisRepository.get_analysis_by_id(
        db, analysis_id, user_id=current_user.id
    )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record {analysis_id} was not found.",
        )
    return HistoryDetailResponse(
        id=record.id,
        user_id=record.user_id,
        analysis_type=record.analysis_type,
        batch_id=record.batch_id,
        batch_index=record.batch_index,
        statement=record.statement,
        prediction=record.prediction,  # type: ignore[arg-type]
        true_probability=record.true_probability,
        false_probability=record.false_probability,
        confidence=record.confidence,
        abstained=record.abstained,
        abstention_reason=record.abstention_reason,
        model_version=record.model_version,
        explanation=record.explanation,
        created_at=record.created_at,
        feedback_items=[FeedbackResponse.model_validate(f) for f in record.feedback_items],
        disclaimer=DEFAULT_DISCLAIMER,
    )


@router.delete(
    "/history/{analysis_id}",
    response_model=DeleteAnalysisResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Analysis record not found."},
        422: {"model": ErrorResponse, "description": "Invalid UUID path parameter."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Delete an analysis record and cascade-delete its feedback",
    description=(
        "Deletion policy: removes the `analysis_history` row and cascade-deletes any "
        "associated `analysis_feedback` rows (`ON DELETE CASCADE`)."
    ),
)
def delete_analysis_record(
    analysis_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteAnalysisResponse:
    deleted = AnalysisRepository.delete_analysis(
        db, analysis_id, user_id=current_user.id
    )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record {analysis_id} was not found.",
        )
    db.commit()
    return DeleteAnalysisResponse(
        deleted=True,
        analysis_id=analysis_id,
        deletion_policy="cascade_delete_feedback",
    )


@router.post(
    "/history/{analysis_id}/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        404: {"model": ErrorResponse, "description": "Analysis record not found."},
        422: {"model": ErrorResponse, "description": "Invalid UUID or feedback payload."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Submit helpful or not_helpful feedback for an analysis record",
)
def submit_analysis_feedback(
    analysis_id: uuid.UUID,
    payload: FeedbackCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FeedbackResponse:
    feedback = AnalysisRepository.save_feedback(
        session=db,
        analysis_id=analysis_id,
        feedback_type=payload.feedback_type,
        comment=payload.comment,
        user_id=current_user.id,
    )
    if feedback is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record {analysis_id} was not found.",
        )
    db.commit()
    return FeedbackResponse.model_validate(feedback)
