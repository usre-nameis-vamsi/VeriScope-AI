"""Model information and metrics metadata endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from backend.app.schemas.common import ErrorResponse
from backend.app.schemas.model import ModelInfoResponse
from backend.app.services.inference_service import InferenceService

router = APIRouter()


@router.get(
    "/model/info",
    response_model=ModelInfoResponse,
    responses={503: {"model": ErrorResponse, "description": "Model not ready."}},
    summary="Inspect frozen model metadata and benchmark metrics",
    description=(
        "Returns algorithm configuration, LIAR dataset split counts, binary label mapping, "
        "validation selection metrics, frozen Phase 1.4 held-out test metrics, known "
        "limitations, and production readiness status."
    ),
)
def get_model_info(request: Request) -> ModelInfoResponse:
    service: InferenceService | None = getattr(request.app.state, "inference_service", None)
    if service is None or not service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference model is not loaded.",
        )
    return service.get_model_info()
