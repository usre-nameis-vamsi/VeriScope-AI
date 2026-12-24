"""Single and batch prediction endpoints with PostgreSQL persistence."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.app.api.dependencies import get_optional_current_user
from backend.app.db.models import User
from backend.app.schemas.common import ErrorResponse
from backend.app.schemas.predict import (
    ApiPredictionResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    PredictRequest,
)
from backend.app.services.inference_service import InferenceService

router = APIRouter()


def _get_service(request: Request) -> InferenceService:
    service: InferenceService | None = getattr(request.app.state, "inference_service", None)
    if service is None or not service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference model is not loaded.",
        )
    return service


@router.post(
    "/predict",
    response_model=ApiPredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Malformed JSON request body."},
        422: {"model": ErrorResponse, "description": "Empty, whitespace-only, or oversized statement."},
        503: {"model": ErrorResponse, "description": "Model not ready."},
    },
    summary="Classify, optionally explain, and persist a single statement",
    description=(
        "Evaluates a single news headline or claim using the frozen Phase 1.4 TF-IDF + "
        "Logistic Regression pipeline, persists classified/abstained predictions to "
        "PostgreSQL when connected, and returns `analysis_id` and `persisted` status.\n\n"
        "**Disclaimer:** Predictions reflect linguistic patterns in the LIAR dataset and "
        "do NOT verify factual truth."
    ),
)
def predict_statement(
    request: Request,
    payload: PredictRequest,
    current_user: User | None = Depends(get_optional_current_user),
) -> ApiPredictionResponse:
    service = _get_service(request)
    if len(payload.statement) > request.app.state.settings.max_statement_length:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Statement exceeds configured max length "
                f"({request.app.state.settings.max_statement_length})."
            ),
        )
    db_manager = getattr(request.app.state, "db_manager", None)
    result = service.predict_single(
        statement=payload.statement,
        include_explanation=payload.include_explanation,
        abstention_threshold=payload.abstention_threshold,
        top_n_features=payload.top_n_features,
        db_manager=db_manager,
        user_id=current_user.id if current_user is not None else None,
    )
    if result.status == "invalid_input":
        raise HTTPException(
            status_code=422,
            detail=result.error.message if result.error else "Invalid statement input.",
        )
    return result


@router.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Malformed JSON request body."},
        422: {"model": ErrorResponse, "description": "Empty batch or batch exceeding max size (20)."},
        503: {"model": ErrorResponse, "description": "Model not ready."},
    },
    summary="Classify and independently persist a batch of up to 20 statements",
    description=(
        "Processes a list of 1 to 20 items using VeriScopePredictor. Valid predictions are "
        "persisted independently; invalid items remain at their original index with "
        "`status='invalid_input'` and are never stored in the database."
    ),
)
def predict_batch(
    request: Request,
    payload: BatchPredictRequest,
    current_user: User | None = Depends(get_optional_current_user),
) -> BatchPredictResponse:
    service = _get_service(request)
    max_batch = request.app.state.settings.max_batch_size
    if len(payload.statements) > max_batch:
        raise HTTPException(
            status_code=422,
            detail=f"Batch size ({len(payload.statements)}) exceeds maximum allowed ({max_batch}).",
        )
    db_manager = getattr(request.app.state, "db_manager", None)
    return service.predict_batch(
        statements=payload.statements,
        include_explanation=payload.include_explanation,
        abstention_threshold=payload.abstention_threshold,
        top_n_features=payload.top_n_features,
        db_manager=db_manager,
        user_id=current_user.id if current_user is not None else None,
    )
