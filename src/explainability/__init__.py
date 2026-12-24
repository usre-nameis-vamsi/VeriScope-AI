"""Explainability utilities for VeriScope AI."""


def generate_phase1_6_visualizations(*args, **kwargs):
    """Load visualization dependencies only when requested."""
    from .visualize_explanations import (
        generate_phase1_6_visualizations as generate,
    )

    return generate(*args, **kwargs)


__all__ = [
    "generate_phase1_6_visualizations",
]