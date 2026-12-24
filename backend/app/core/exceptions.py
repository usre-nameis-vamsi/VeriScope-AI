"""Centralized FastAPI exception handlers returning consistent JSON envelopes."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.app.schemas.common import ErrorDetail, ErrorResponse

logger = logging.getLogger("veriscope.exceptions")


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON exception handlers to the FastAPI application."""

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details: list[dict[str, Any]] = []
        is_json_decode = False
        for err in exc.errors():
            err_type = str(err.get("type", "validation_error"))
            if err_type == "json_invalid":
                is_json_decode = True
            details.append(
                {
                    "loc": [str(part) for part in err.get("loc", [])],
                    "message": str(err.get("msg", "Invalid input.")),
                    "type": err_type,
                }
            )

        status_code = (
            status.HTTP_400_BAD_REQUEST
            if is_json_decode
            else status.HTTP_422_UNPROCESSABLE_CONTENT
        )
        code = "MALFORMED_JSON" if is_json_decode else "VALIDATION_ERROR"
        message = (
            "Malformed JSON request body."
            if is_json_decode
            else "Request payload failed input validation."
        )

        body = ErrorResponse(
            error=ErrorDetail(
                code=code,
                message=message,
                details=details,
            )
        )
        return JSONResponse(status_code=status_code, content=body.model_dump())

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        code = f"HTTP_{exc.status_code}"
        detail_msg = exc.detail if isinstance(exc.detail, str) else "HTTP request error."
        details = exc.detail if not isinstance(exc.detail, str) else None
        body = ErrorResponse(
            error=ErrorDetail(
                code=code,
                message=detail_msg,
                details=details,
            )
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        body = ErrorResponse(
            error=ErrorDetail(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal error occurred.",
                details=None,
            )
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(),
        )
