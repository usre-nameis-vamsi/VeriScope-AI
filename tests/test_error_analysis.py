"""Automated tests for Phase 1.5 error analysis, confidence, robustness, and explainability."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.error_analysis import (
    SIX_CLASS_ORDER,
    analyze_robustness,
    analyze_six_class_performance,
    compute_confidence_bins,
    evaluate_abstention_policy,
    extract_top_lexical_features,
    generate_validation_predictions,
)


def test_validation_predictions_and_confidence_invariants() -> None:
    pred_df, pipeline, metadata = generate_validation_predictions(PROJECT_ROOT)
    assert len(pred_df) == 1284
    assert set(pred_df["outcome"]).issubset({"TP", "TN", "FP", "FN"})
    np.testing.assert_allclose(
        pred_df["prob_false"] + pred_df["prob_true"],
        np.ones(len(pred_df)),
        atol=1e-9,
    )
    assert (pred_df["confidence"] >= 0.5).all()
    assert (pred_df["confidence"] <= 1.0).all()

    expected_acc = metadata["best_logistic_regression_validation"]["validation_metrics"]["accuracy"]
    assert float(pred_df["is_correct"].mean()) == pytest.approx(expected_acc, abs=1e-12)
    assert len(pipeline.named_steps["tfidf"].vocabulary_) == 25000


def test_six_class_breakdown_and_abstention_monotonicity() -> None:
    pred_df, _, _ = generate_validation_predictions(PROJECT_ROOT)
    six_rows = analyze_six_class_performance(pred_df)
    assert [r["original_label"] for r in six_rows] == list(SIX_CLASS_ORDER)
    assert sum(r["count"] for r in six_rows) == 1284

    conf_stats = compute_confidence_bins(pred_df)
    assert sum(b["count"] for b in conf_stats["bins"]) == 1284
    assert 0.0 <= conf_stats["confidence_summary"]["ece_confidence"] <= 1.0

    abstention = evaluate_abstention_policy(pred_df)
    coverages = [r["coverage"] for r in abstention]
    assert coverages == sorted(coverages, reverse=True)
    for row in abstention:
        assert row["covered_count"] + row["abstained_count"] == 1284


def test_robustness_invariance_and_edge_cases() -> None:
    pred_df, pipeline, _ = generate_validation_predictions(PROJECT_ROOT)
    rob = analyze_robustness(pipeline, pred_df)

    invariance = rob["invariance_checks_25_validation_samples"]
    assert invariance["unicode_max_prob_diff"] < 1e-12
    assert invariance["whitespace_max_prob_diff"] < 1e-12

    for probe in rob["empty_and_missing_probes"]:
        assert probe["cleaned"] == ""
        assert probe["predicted_label"] in {"TRUE", "FALSE"}
        assert 0.5 <= probe["confidence"] <= 1.0


def test_lexical_features_and_phase1_5_outputs_exist() -> None:
    _, pipeline, _ = generate_validation_predictions(PROJECT_ROOT)
    lex = extract_top_lexical_features(pipeline, PROJECT_ROOT, top_n=10)
    assert lex["total_features"] == 25000
    assert len(lex["top_positive_true_features"]) == 10
    assert len(lex["top_negative_false_features"]) == 10

    pos_coefs = [r["coefficient"] for r in lex["top_positive_true_features"]]
    neg_coefs = [r["coefficient"] for r in lex["top_negative_false_features"]]
    assert pos_coefs == sorted(pos_coefs, reverse=True)
    assert neg_coefs == sorted(neg_coefs)

    assert (PROJECT_ROOT / "data" / "reports" / "validation_predictions.csv").exists()
    assert (PROJECT_ROOT / "data" / "reports" / "phase1_5_error_analysis.json").exists()
    for fname in (
        "fp_fn_outcome_analysis.png",
        "confidence_distribution.png",
        "six_label_error_comparison.png",
        "feature_importance.png",
        "uncertainty_abstention_analysis.png",
    ):
        assert (PROJECT_ROOT / "images" / "phase1_5" / fname).exists()

    # Confirm Phase 1.4 test metrics were never altered
    meta = json.loads(
        (PROJECT_ROOT / "models" / "binary_baseline" / "metadata.json").read_text(encoding="utf-8")
    )
    assert round(meta["test_evaluation"]["accuracy"], 4) == 0.6376
    assert round(meta["test_evaluation"]["macro_f1"], 4) == 0.6332
