"""Common API error and health schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class ErrorDetail(BaseModel):
    """Structured error information returned on validation or HTTP failures."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    details: Any = None


class ErrorResponse(BaseModel):
    """Consistent error envelope across all API endpoints."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request payload failed input validation.",
                    "details": [
                        {
                            "loc": ["body", "statement"],
                            "message": "Value error, Statement cannot be empty or whitespace-only.",
                            "type": "value_error",
                        }
                    ],
                }
            }
        },
    )

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Service, ML model, and database readiness status (without internal paths/credentials)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "status": "healthy",
                "app_name": "VeriScope AI API",
                "app_version": "1.0.0",
                "model_loaded": True,
                "model_version": "1.0.0-logreg-c0.5-balanced",
                "database_configured": True,
                "database_connected": True,
                "disclaimer": (
                    "Statistical ML prediction based on linguistic patterns in the "
                    "2007-2016 LIAR political-claim dataset. This output does NOT verify "
                    "factual truth or consult external evidence."
                ),
            }
        },
    )

    status: Literal["healthy", "degraded"]
    app_name: str
    app_version: str
    model_loaded: bool
    model_version: str | None = None
    database_configured: bool = False
    database_connected: bool = False
    disclaimer: str


class ReadinessResponse(BaseModel):
    """Production readiness probe summarizing model, DB, and evidence provider state."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "not_ready"]
    environment: str
    app_name: str
    app_version: str
    model_loaded: bool
    model_version: str | None = None
    database_configured: bool
    database_connected: bool
    evidence_provider_name: str | None = None
    evidence_provider_mode: Literal["live", "mock", "disabled", "unknown"] = "unknown"
    checks: dict[str, bool]
