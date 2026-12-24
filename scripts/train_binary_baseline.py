"""CLI entry point for Phase 1.4 binary baseline training and evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pipeline import run_phase1_training


def main() -> None:
    metadata = run_phase1_training(PROJECT_ROOT)
    sel = metadata["selected_model"]
    test_eval = metadata["test_evaluation"]
    print(f"Selected Model: {sel['algorithm']} ({sel['name']})")
    print(f"Vocab Size: {sel['vocab_size']}")
    print(
        "Test Metrics:",
        f"Accuracy={test_eval['accuracy']:.4f},",
        f"Precision={test_eval['precision']:.4f},",
        f"Recall={test_eval['recall']:.4f},",
        f"MacroF1={test_eval['macro_f1']:.4f},",
        f"WeightedF1={test_eval['weighted_f1']:.4f},",
        f"ROC_AUC={test_eval['roc_auc']:.4f}",
    )


if __name__ == "__main__":
    main()
