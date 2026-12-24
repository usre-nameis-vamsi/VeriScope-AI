"""Structured JSON-friendly logging configuration for VeriScope AI API."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\btvly-[A-Za-z0-9\-_]+"), "[REDACTED_TAVILY_KEY]"),
    (re.compile(r"(postgresql(?:\+\w+)?://[^:\s]+:)[^@\s]+(@)"), r"\1***\2"),
)


def redact_sensitive_text(message: str) -> str:
    """Mask bearer tokens, search API keys, and DB passwords before emitting logs."""
    masked = message
    for pattern, repl in _SENSITIVE_PATTERNS:
        masked = pattern.sub(repl, masked)
    return masked


class StructuredFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_sensitive_text(record.getMessage()),
        }
        for key in ("request_id", "method", "path", "status_code", "duration_ms"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exception"] = redact_sensitive_text(
                self.formatException(record.exc_info)
            )
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logger for structured backend logging without duplicating handlers."""
    logger = logging.getLogger("veriscope")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger
