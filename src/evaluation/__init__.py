"""Evaluation metrics and visualization utilities for VeriScope AI."""

from .metrics import (
    CLASS_NAMES,
    compute_binary_metrics,
    get_decision_scores,
)


def generate_phase1_visualizations(*args, **kwargs):
    """Load visualization dependencies only when requested."""
    from .visualize import generate_phase1_visualizations as generate

    return generate(*args, **kwargs)


__all__ = [
    "CLASS_NAMES",
    "compute_binary_metrics",
    "generate_phase1_visualizations",
    "get_decision_scores",
]