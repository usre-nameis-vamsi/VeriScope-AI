"""Model metadata response schema."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class ModelInfoResponse(BaseModel):
    """Public metadata for the frozen Phase 1.4 baseline model."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    model_version: str
    algorithm: str
    dataset_name: str
    dataset_splits: dict[str, Any]
    binary_classification_mapping: dict[str, list[str]]
    tfidf_configuration: dict[str, Any]
    validation_metrics: dict[str, Any]
    frozen_test_metrics: dict[str, Any]
    known_limitations: list[str]
    production_validated: bool
    readiness_status: dict[str, Any]
    disclaimer: str
