"""CLI entry point for Phase 1.5 error, six-class, confidence, and robustness analysis."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.error_analysis import run_phase1_5_analysis


def main() -> None:
    report = run_phase1_5_analysis(PROJECT_ROOT)
    err = report["error_analysis"]
    print(
        "Validation Error Analysis:",
        f"n={err['total_validation_samples']},",
        f"accuracy={err['overall_accuracy']:.4f},",
        f"outcomes={ {k: v['count'] for k, v in err['outcome_summary'].items()} }",
    )
    print("Six-Class Breakdown:")
    for row in report["six_class_breakdown"]:
        print(
            f"  {row['original_label']:12s} -> {row['mapped_binary_label']:5s} "
            f"(n={row['count']:3d}): acc={row['accuracy']:.4f}, err={row['error_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
