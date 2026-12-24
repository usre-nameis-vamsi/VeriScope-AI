"""Health (liveness) and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from backend.app.db.database import check_database_health
from backend.app.schemas.common import HealthResponse, ReadinessResponse
from src.config import DEFAULT_DISCLAIMER

router = APIRouter()


def build_health_payload(request: Request) -> HealthResponse:
    """Build liveness payload without exposing paths or credentials."""
    settings = request.app.state.settings
    service = getattr(request.app.state, "inference_service", None)
    db_manager = getattr(request.app.state, "db_manager", None)

    loaded = bool(service is not None and service.is_loaded)
    db_configured = bool(db_manager is not None and db_manager.is_configured)
    db_connected, _ = check_database_health(db_manager) if db_configured else (False, None)

    return HealthResponse(
        status="healthy" if loaded else "degraded",
        app_name=settings.app_name,
        app_version=settings.app_version,
        model_loaded=loaded,
        model_version=service.model_version if loaded else None,
        database_configured=db_configured,
        database_connected=db_connected,
        disclaimer=DEFAULT_DISCLAIMER,
    )


def build_readiness_response(request: Request) -> tuple[int, ReadinessResponse]:
    """Compute dependency readiness and corresponding HTTP status code (200 or 503)."""
    settings = request.app.state.settings
    service = getattr(request.app.state, "inference_service", None)
    fact_check_service = getattr(request.app.state, "fact_check_service", None)
    db_manager = getattr(request.app.state, "db_manager", None)

    loaded = bool(service is not None and service.is_loaded)
    db_configured = bool(db_manager is not None and db_manager.is_configured)
    db_connected, _ = check_database_health(db_manager) if db_configured else (False, None)
    is_production = settings.environment.lower() == "production"
    db_ready = db_connected if db_configured else (not is_production)

    provider = getattr(fact_check_service, "provider", None)
    provider_name = getattr(provider, "name", None) if provider is not None else None
    if provider is None:
        provider_mode = "unknown"
    elif provider_name == "disabled":
        provider_mode = "disabled"
    elif getattr(provider, "is_mock", False):
        provider_mode = "mock"
    else:
        provider_mode = "live"

    ready = loaded and db_ready
    payload = ReadinessResponse(
        status="ready" if ready else "not_ready",
        environment=settings.environment,
        app_name=settings.app_name,
        app_version=settings.app_version,
        model_loaded=loaded,
        model_version=service.model_version if loaded else None,
        database_configured=db_configured,
        database_connected=db_connected,
        evidence_provider_name=provider_name,
        evidence_provider_mode=provider_mode,  # type: ignore[arg-type]
        checks={
            "model": loaded,
            "database": db_ready,
            "evidence_provider_initialized": provider is not None,
        },
    )
    http_status = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return http_status, payload


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API liveness, ML model, and PostgreSQL status",
    description=(
        "Returns VeriScope AI API liveness status, application version, ML model status, "
        "and PostgreSQL connection state. Never exposes filesystem paths or credentials."
    ),
)
def get_health(request: Request) -> HealthResponse:
    return build_health_payload(request)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse, "description": "Required runtime dependency not ready."}},
    summary="Check production readiness of model, database, and evidence service",
    description=(
        "Returns HTTP 200 when the frozen ML pipeline and configured PostgreSQL database "
        "are ready to serve requests, or HTTP 503 when a required dependency is unavailable. "
        "Reports safe non-secret evidence provider status."
    ),
)
def get_ready(request: Request) -> JSONResponse:
    http_status, payload = build_readiness_response(request)
    return JSONResponse(status_code=http_status, content=payload.model_dump())
