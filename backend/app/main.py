"""FastAPI application entrypoint for VeriScope AI."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import api_v1_router
from backend.app.api.routes.health import build_health_payload, build_readiness_response
from backend.app.core.config import BackendSettings, get_settings
from backend.app.core.exceptions import register_exception_handlers
from backend.app.core.logging import configure_logging
from backend.app.core.security import TokenRevocationStore
from backend.app.db.database import DatabaseManager, redact_database_url
from backend.app.schemas.common import HealthResponse, ReadinessResponse
from backend.app.services.evidence.fact_check_service import FactCheckService
from backend.app.services.inference_service import InferenceService

API_DESCRIPTION = """
**VeriScope AI — Intelligent Fake News & Misinformation Detection Platform**

Provides REST endpoints for claim-level misinformation risk scoring, transparent local
lexical explanations powered by the frozen Phase 1.4 TF-IDF + Logistic Regression baseline,
and PostgreSQL-backed analysis history & feedback.

### Prediction & Abstention States
- **`classified`**: Model confidence meets or exceeds the configured threshold (`default: 0.55`); returns `TRUE` or `FALSE`.
- **`abstained`**: Confidence falls below the threshold; returns `prediction = "UNCERTAIN"` with an explicit `abstention_reason`.
- **`invalid_input`**: Empty, whitespace-only, non-string, or oversized inputs are rejected explicitly and never stored as predictions.

> **Important Disclaimer:** Predictions reflect statistical linguistic correlations learned from
> the 2007–2016 PolitiFact LIAR dataset and **do not establish factual truth or consult external evidence**.
""".strip()


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    """Create and configure the VeriScope AI FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    logger = logging.getLogger("veriscope.app")

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = cfg
        application.state.inference_service = InferenceService(cfg)
        application.state.fact_check_service = FactCheckService(cfg)
        db_manager = DatabaseManager(
            database_url=cfg.database_url,
            pool_size=cfg.db_pool_size,
            max_overflow=cfg.db_max_overflow,
            pool_recycle=cfg.db_pool_recycle,
            connect_timeout=cfg.db_connect_timeout,
        )
        application.state.db_manager = db_manager

        if db_manager.is_configured:
            db_ok, db_err = db_manager.check_connection()
            if db_ok:
                logger.info(
                    "Database connected (%s)",
                    redact_database_url(cfg.database_url or ""),
                )
            else:
                logger.warning("Database unreachable at startup: %s", db_err)
        else:
            logger.info("DATABASE_URL not set; running without PostgreSQL persistence.")

        logger.info(
            "VeriScope AI API started (env=%s, model=%s)",
            cfg.environment,
            application.state.inference_service.model_version,
        )
        try:
            yield
        finally:
            db_manager.dispose()
            logger.info("VeriScope AI API shutting down.")

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=API_DESCRIPTION,
        docs_url="/docs" if cfg.enable_docs else None,
        redoc_url="/redoc" if cfg.enable_docs else None,
        openapi_url="/openapi.json" if cfg.enable_docs else None,
        lifespan=lifespan,
    )

    application.state.settings = cfg
    application.state.revoked_tokens = TokenRevocationStore()
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @application.middleware("http")
    async def security_headers_middleware(
        request: Request, call_next: object
    ) -> Response:
        response: Response = await call_next(request)  # type: ignore[operator]
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @application.middleware("http")
    async def structured_request_logging(
        request: Request, call_next: object
    ) -> Response:
        req_id = str(uuid.uuid4())[:8]
        t0 = time.perf_counter()
        response: Response = await call_next(request)  # type: ignore[operator]
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "HTTP %s %s -> %s (%.2f ms)",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            extra={
                "request_id": req_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    register_exception_handlers(application)
    application.include_router(api_v1_router, prefix=cfg.api_prefix)

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["Health"],
        include_in_schema=False,
    )
    def root_health(request: Request) -> HealthResponse:
        return build_health_payload(request)

    @application.get(
        "/ready",
        response_model=ReadinessResponse,
        tags=["Health"],
        include_in_schema=False,
    )
    def root_ready(request: Request) -> JSONResponse:
        http_status, payload = build_readiness_response(request)
        return JSONResponse(status_code=http_status, content=payload.model_dump())

    return application


app = create_app()
