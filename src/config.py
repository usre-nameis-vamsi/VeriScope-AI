"""Centralized path and inference configuration for VeriScope AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = DATA_DIR / "reports"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DEFAULT_MODEL_DIR: Path = Path(
    os.environ.get("VERISCOPE_MODEL_DIR", str(MODELS_DIR / "binary_baseline"))
)
IMAGES_DIR: Path = PROJECT_ROOT / "images"

DEFAULT_DISCLAIMER: str = (
    "Statistical ML prediction based on linguistic patterns in the 2007-2016 LIAR "
    "political-claim dataset. This output does NOT verify factual truth or consult "
    "external evidence."
)


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration governing VeriScopePredictor behavior."""

    model_dir: Path = DEFAULT_MODEL_DIR
    abstention_threshold: float = 0.55
    default_top_n_features: int = 8
    min_statement_length: int = 1
    max_statement_length: int = 10000
    low_influence_threshold: float = 0.05
    disclaimer: str = DEFAULT_DISCLAIMER

    def __post_init__(self) -> None:
        if not (0.5 <= self.abstention_threshold <= 1.0):
            raise ValueError("abstention_threshold must be between 0.5 and 1.0.")
        if self.default_top_n_features < 1:
            raise ValueError("default_top_n_features must be >= 1.")
        if self.min_statement_length < 1:
            raise ValueError("min_statement_length must be >= 1.")
        if self.max_statement_length < self.min_statement_length:
            raise ValueError("max_statement_length must be >= min_statement_length.")
