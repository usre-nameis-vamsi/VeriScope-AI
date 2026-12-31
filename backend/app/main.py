"""FastAPI application entrypoint for VeriScope AI."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import api_v1_router
from backend.app.api.routes.health import build_health_payload, build_readiness_response
from backend.app.core.config import BackendSettings, get_settings
from backend.app.core.exceptions import register_exception_handlers
from backend.app.core.logging import configure_logging
from backend.app.core.rate_limit import (
    BoundedRateLimiter,
    RateLimitExceededError,
    parse_trusted_proxy_networks,
    resolve_rate_limit_identity,
)
from backend.app.core.security import TokenRevocationStore
from backend.app.db.database import DatabaseManager, redact_database_url
from backend.app.schemas.common import ErrorDetail, ErrorResponse, HealthResponse, ReadinessResponse
from backend.app.services.evidence.fact_check_service import FactCheckService
from backend.app.services.inference_service import InferenceService

API_DESCRIPTION = """
**VeriScope AI — Intelligent Fake News & Misinformation Detection Platform**

Provides REST endpoints for claim-level misinformation risk scoring, transparent local
lexical explanations powered by the frozen Phase 1.4 TF-IDF + Logistic Regression baseline,
and PostgreSQL-backed analysis history & feedback.

### Prediction & Abstention States
- **`classified`**: Model confidence meets or exceeds the configured threshold (`default: 0.60`); returns `TRUE` or `FALSE`.
- **`abstained`**: Confidence falls below the threshold; returns `prediction = "UNCERTAIN"` with an explicit `abstention_reason`.
- **`invalid_input`**: Empty, whitespace-only, non-string, or oversized inputs are rejected explicitly and never stored as predictions.

> **Important Disclaimer:** Predictions reflect statistical linguistic correlations learned from
> the 2007–2016 PolitiFact LIAR dataset and **do not establish factual truth or consult external evidence**.
""".strip()


class _MaxRequestBodyMiddleware:
    """ASGI middleware enforcing request size limits for both Content-Length and chunked bodies."""

    def __init__(self, app: object, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max(1024, int(max_bytes))

    async def __call__(self, scope: dict, receive: object, send: object) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)  # type: ignore[operator]
            return

        for key_b, val_b in scope.get("headers", ()):
            if key_b.lower() == b"content-length":
                try:
                    if int(val_b.decode("ascii")) > self.max_bytes:
                        await self._send_413(scope, receive, send)
                        return
                except ValueError:
                    pass

        method = str(scope.get("method", "GET")).upper()
        if method not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)  # type: ignore[operator]
            return

        buffered_messages: list[dict] = []
        received_bytes = 0
        while True:
            message = await receive()  # type: ignore[operator]
            msg_type = message.get("type")
            if msg_type == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > self.max_bytes:
                    await self._send_413(scope, receive, send)
                    return
                buffered_messages.append(message)
                if not message.get("more_body", False):
                    break
            else:
                buffered_messages.append(message)
                break

        idx = 0

        async def replay_receive() -> dict:
            nonlocal idx
            if idx < len(buffered_messages):
                msg = buffered_messages[idx]
                idx += 1
                return msg
            return await receive()  # type: ignore[operator]

        await self.app(scope, replay_receive, send)  # type: ignore[operator]

    async def _send_413(self, scope: dict, receive: object, send: object) -> None:
        err_body = ErrorResponse(
            error=ErrorDetail(
                code="PAYLOAD_TOO_LARGE",
                message=f"Request body exceeds limit ({self.max_bytes} bytes).",
                details=None,
            )
        )
        resp = JSONResponse(status_code=413, content=err_body.model_dump())
        await resp(scope, receive, send)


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
            try:
                application.state.fact_check_service.close()
            except Exception:
                pass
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
    trusted_proxy_nets = parse_trusted_proxy_networks(cfg.trusted_proxy_ips)
    max_keys = cfg.rate_limit_max_tracked_keys
    rate_limiters: dict[str, BoundedRateLimiter] = {
        "login": BoundedRateLimiter(max_requests=cfg.rate_limit_login_max, window_seconds=300, max_keys=max_keys, bucket="login"),
        "register": BoundedRateLimiter(max_requests=cfg.rate_limit_register_max, window_seconds=900, max_keys=max_keys, bucket="register"),
        "ml_single": BoundedRateLimiter(max_requests=cfg.rate_limit_ml_single_max, window_seconds=60, max_keys=max_keys, bucket="predict"),
        "ml_batch": BoundedRateLimiter(max_requests=cfg.rate_limit_ml_batch_max, window_seconds=60, max_keys=max_keys, bucket="predict_batch"),
        "fc_single": BoundedRateLimiter(max_requests=min(cfg.rate_limit_fact_check_single_max, cfg.evidence_rate_limit_per_minute), window_seconds=60, max_keys=max_keys, bucket="fact_check"),
        "fc_batch": BoundedRateLimiter(max_requests=cfg.rate_limit_fact_check_batch_max, window_seconds=60, max_keys=max_keys, bucket="fact_check_batch"),
        "general": BoundedRateLimiter(max_requests=cfg.rate_limit_general_max, window_seconds=60, max_keys=max_keys, bucket="api"),
    }
    application.state.rate_limiters = rate_limiters
    application.state.trusted_proxy_nets = trusted_proxy_nets

    if cfg.trusted_hosts and cfg.trusted_hosts != ["*"]:
        application.add_middleware(TrustedHostMiddleware, allowed_hosts=cfg.trusted_hosts)

    application.add_middleware(
        _MaxRequestBodyMiddleware,
        max_bytes=cfg.max_request_body_bytes,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    _RATE_LIMIT_BYPASS_PATHS = frozenset({
        "/health",
        "/ready",
        f"{cfg.api_prefix}/health",
        f"{cfg.api_prefix}/ready",
        "/docs",
        "/redoc",
        "/openapi.json",
    })

    @application.middleware("http")
    async def request_guard_and_rate_limit_middleware(
        request: Request, call_next: object
    ) -> Response:
        content_len_raw = request.headers.get("content-length")
        if content_len_raw:
            try:
                if int(content_len_raw) > cfg.max_request_body_bytes:
                    err_body = ErrorResponse(
                        error=ErrorDetail(
                            code="PAYLOAD_TOO_LARGE",
                            message=f"Request body exceeds limit ({cfg.max_request_body_bytes} bytes).",
                            details=None,
                        )
                    )
                    return JSONResponse(status_code=413, content=err_body.model_dump())
            except ValueError:
                pass

        path = request.url.path
        if cfg.rate_limit_enabled and request.method != "OPTIONS" and path not in _RATE_LIMIT_BYPASS_PATHS:
            identity = resolve_rate_limit_identity(
                request,
                trusted_networks=trusted_proxy_nets,
                jwt_secret_key=cfg.jwt_secret_key,
                jwt_algorithm=cfg.jwt_algorithm,
            )
            bucket_name = "general"
            if path == f"{cfg.api_prefix}/auth/login" or path == f"{cfg.api_prefix}/auth/google":
                bucket_name = "login"
            elif path == f"{cfg.api_prefix}/auth/register":
                bucket_name = "register"
            elif path == f"{cfg.api_prefix}/predict":
                bucket_name = "ml_single"
            elif path == f"{cfg.api_prefix}/predict/batch":
                bucket_name = "ml_batch"
            elif path == f"{cfg.api_prefix}/fact-check/analyze":
                bucket_name = "fc_single"
            elif path == f"{cfg.api_prefix}/fact-check/batch":
                bucket_name = "fc_batch"

            try:
                rate_limiters[bucket_name].check(identity)
                if bucket_name != "general":
                    rate_limiters["general"].check(identity)
            except RateLimitExceededError as exc:
                logger.warning(
                    "Rate limit exceeded (bucket=%s retry_after=%ds path=%s)",
                    exc.bucket,
                    exc.retry_after_seconds,
                    path,
                )
                err_body = ErrorResponse(
                    error=ErrorDetail(
                        code="HTTP_429",
                        message=exc.message,
                        details={"bucket": exc.bucket, "retry_after_seconds": exc.retry_after_seconds},
                    )
                )
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(exc.retry_after_seconds)},
                    content=err_body.model_dump(),
                )

        return await call_next(request)  # type: ignore[operator]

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
