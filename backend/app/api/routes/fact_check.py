"""Fact-checking and evidence retrieval REST endpoints."""

from __future__ import annotations

import math
import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_current_user, get_optional_current_user
from backend.app.db.database import get_db
from backend.app.db.models import User
from backend.app.db.repositories import FactCheckRepository
from backend.app.schemas.common import ErrorResponse
from backend.app.schemas.fact_check import (
    AnalysisCoverageSchema,
    DeleteFactCheckReportResponse,
    EvidenceBatchRequest,
    EvidenceBatchResponse,
    FactCheckAnalyzeRequest,
    FactCheckHistoryItem,
    FactCheckHistoryListResponse,
    FactCheckReportResponse,
    VerdictType,
)
from backend.app.services.evidence.fact_check_service import (
    FactCheckService,
    RateLimitExceededError,
    report_orm_to_response,
)

router = APIRouter(prefix="/fact-check")


def _get_fact_check_service(request: Request) -> FactCheckService:
    service: FactCheckService | None = getattr(request.app.state, "fact_check_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Fact-checking service is not initialized.",
        )
    return service


@router.post(
    "/analyze",
    response_model=FactCheckReportResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Malformed JSON request body."},
        401: {"model": ErrorResponse, "description": "Invalid Bearer token when Authorization header is provided."},
        422: {"model": ErrorResponse, "description": "Empty or invalid claim text."},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded."},
        503: {"model": ErrorResponse, "description": "Service unavailable."},
    },
    summary="Extract factual claims, retrieve external evidence, and generate a fact-check report",
    description=(
        "Publicly usable evidence research endpoint. Extracts factual claims, queries the "
        "configured search provider, classifies evidence as SUPPORTING/CONTRADICTING/NEUTRAL/"
        "INSUFFICIENT_INFORMATION, separates optional ML linguistic prediction from external "
        "evidence verdict, and persists reports to PostgreSQL when authenticated."
    ),
)
def analyze_fact_check(
    request: Request,
    payload: FactCheckAnalyzeRequest,
    current_user: User | None = Depends(get_optional_current_user),
) -> FactCheckReportResponse:
    service = _get_fact_check_service(request)
    inference_service = getattr(request.app.state, "inference_service", None)
    db_manager = getattr(request.app.state, "db_manager", None)

    client_host = request.client.host if request.client else "unknown"
    client_key = f"user:{current_user.id}" if current_user is not None else f"ip:{client_host}"

    try:
        return service.analyze(
            text=payload.text,
            client_key=client_key,
            include_ml_comparison=payload.include_ml_comparison,
            max_claims=payload.max_claims,
            inference_service=inference_service,
            db_manager=db_manager,
            user_id=current_user.id if current_user is not None else None,
        )
    except RateLimitExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": "60"},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.post(
    "/batch",
    response_model=EvidenceBatchResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Malformed JSON request body."},
        401: {"model": ErrorResponse, "description": "Invalid Bearer token when Authorization header is provided."},
        422: {"model": ErrorResponse, "description": "Empty batch or batch exceeding max size (20)."},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded."},
        503: {"model": ErrorResponse, "description": "Service unavailable."},
    },
    summary="Verify a batch of up to 20 independent statements against external evidence",
    description=(
        "Mode B: Evidence-Based Verification batch endpoint. Processes up to 20 statements with "
        "bounded concurrency, preserving input order, partial failure isolation, and per-item "
        "evidence reports."
    ),
)
def analyze_fact_check_batch(
    request: Request,
    payload: EvidenceBatchRequest,
    current_user: User | None = Depends(get_optional_current_user),
) -> EvidenceBatchResponse:
    service = _get_fact_check_service(request)
    inference_service = getattr(request.app.state, "inference_service", None)
    db_manager = getattr(request.app.state, "db_manager", None)

    client_host = request.client.host if request.client else "unknown"
    client_key = f"user:{current_user.id}" if current_user is not None else f"ip:{client_host}"

    try:
        return service.analyze_batch(
            items=payload.items,
            client_key=client_key,
            include_ml_comparison=payload.include_ml_comparison,
            max_claims_per_item=payload.max_claims_per_item,
            inference_service=inference_service,
            db_manager=db_manager,
            user_id=current_user.id if current_user is not None else None,
        )
    except RateLimitExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": "60"},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.get(
    "/history",
    response_model=FactCheckHistoryListResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid Bearer token."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="List authenticated user's persisted fact-check investigation reports",
)
def list_fact_check_history(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    verdict: VerdictType | None = Query(default=None),
    analysis_type: str | None = Query(default=None, max_length=32),
    search: str | None = Query(default=None, max_length=200),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FactCheckHistoryListResponse:
    offset = (page - 1) * page_size
    reports_with_counts, total = FactCheckRepository.list_reports_with_counts(
        db,
        user_id=current_user.id,
        limit=page_size,
        offset=offset,
        verdict=verdict,
        analysis_type=analysis_type,
        search=search,
        date_from=date_from,
        date_to=date_to,
    )
    items: list[FactCheckHistoryItem] = []
    for rep, claim_cnt in reports_with_counts:
        raw_cov = getattr(rep, "coverage_metadata", None)
        cov_schema = AnalysisCoverageSchema(**raw_cov) if isinstance(raw_cov, dict) else None
        items.append(
            FactCheckHistoryItem(
                id=rep.id,
                user_id=rep.user_id,
                analysis_type=getattr(rep, "analysis_type", None),
                batch_id=getattr(rep, "batch_id", None),
                batch_index=getattr(rep, "batch_index", None),
                input_text=rep.input_text,
                overall_verdict=rep.overall_verdict,  # type: ignore[arg-type]
                completeness_status=cov_schema.completeness_status if cov_schema is not None else None,
                coverage=cov_schema,
                summary=rep.summary,
                provider_name=rep.provider_name,
                provider_is_mock=rep.provider_is_mock,
                claim_count=claim_cnt,
                created_at=rep.created_at,
            )
        )
    total_pages = math.ceil(total / page_size) if total > 0 else 0
    return FactCheckHistoryListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get(
    "/history/{report_id}",
    response_model=FactCheckReportResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid Bearer token."},
        404: {"model": ErrorResponse, "description": "Report not found or not owned by user."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Retrieve full persisted fact-check report owned by authenticated user",
)
def get_fact_check_report(
    report_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FactCheckReportResponse:
    report = FactCheckRepository.get_report_by_id(
        db, report_id=report_id, user_id=current_user.id
    )
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Fact-check report {report_id} was not found.",
        )
    return report_orm_to_response(report)


@router.delete(
    "/history/{report_id}",
    response_model=DeleteFactCheckReportResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid Bearer token."},
        404: {"model": ErrorResponse, "description": "Report not found or not owned by user."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Delete a user-owned fact-check report and cascade claims/evidence",
)
def delete_fact_check_report(
    report_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteFactCheckReportResponse:
    deleted = FactCheckRepository.delete_report(
        db, report_id=report_id, user_id=current_user.id
    )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Fact-check report {report_id} was not found.",
        )
    db.commit()
    return DeleteFactCheckReportResponse(
        deleted=True,
        report_id=report_id,
        deletion_policy="cascade_delete_claims_evidence_assessments",
    )
