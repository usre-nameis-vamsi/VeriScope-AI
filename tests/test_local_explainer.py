"""Automated tests for Phase 1.6 local explanation engine, CLI, and visualizations."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.explain_statement import main as explain_cli_main
from scripts.reconstruct_datasets import sha256_file
from src.explainability.local_explainer import LIMITATION_NOTICE, LocalExplainer, explain_statement


def test_frozen_model_hash_unchanged_and_loaded() -> None:
    model_path = PROJECT_ROOT / "models" / "binary_baseline" / "model.joblib"
    meta_path = PROJECT_ROOT / "models" / "binary_baseline" / "metadata.json"
    expected_model_sha = "A733048A109679D3F615A8C4BF317C5FE41B4D64D2AEA2CA2DDEB41DDF6D60A0"
    assert sha256_file(model_path) == expected_model_sha

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["model_artifact_sha256"] == expected_model_sha
    assert round(meta["test_evaluation"]["accuracy"], 4) == 0.6376

    explainer = LocalExplainer.from_model_dir(PROJECT_ROOT / "models" / "binary_baseline")
    assert explainer.model_name == "logreg_c0.5_balanced_sub"
    assert len(explainer.feature_names) == 25000


def test_contribution_directions_and_numerical_score_identity() -> None:
    explainer = LocalExplainer.from_model_dir(PROJECT_ROOT / "models" / "binary_baseline")
    samples = [
        "Barack Obama is only the second Democrat in the last 75 years to win Ohio twice with more than 50 percent of the vote.",
        "The new health care law will cut $500 billion from Medicare. That will hurt the quality of our care.",
        "The government announced a new economic policy",
    ]

    for text in samples:
        exp = explainer.explain(text, top_n=10)
        # Direction invariants
        assert all(c.contribution > 0.0 and c.direction == "TRUE" for c in exp.positive_contributions)
        assert all(c.contribution < 0.0 and c.direction == "FALSE" for c in exp.negative_contributions)
        assert all(abs(c.tfidf_weight) > 0.0 and abs(c.contribution) > 0.0 for c in exp.positive_contributions)
        assert all(abs(c.tfidf_weight) > 0.0 and abs(c.contribution) > 0.0 for c in exp.negative_contributions)

        # Additive log-odds identity: intercept + sum(tfidf_i * coef_i) == decision_function
        assert exp.reconstruction_error < 1e-10
        assert exp.reconstructed_decision_score == pytest.approx(exp.model_decision_score, abs=1e-10)

        # Logistic sigmoid consistency: 1 / (1 + exp(-z)) == P(TRUE)
        sigmoid_prob = 1.0 / (1.0 + math.exp(-exp.model_decision_score))
        assert exp.prob_true == pytest.approx(sigmoid_prob, abs=1e-10)
        assert exp.prob_true + exp.prob_false == pytest.approx(1.0, abs=1e-10)
        assert exp.limitation_notice == LIMITATION_NOTICE


def test_empty_missing_and_unknown_vocabulary() -> None:
    explainer = LocalExplainer.from_model_dir(PROJECT_ROOT / "models" / "binary_baseline")

    for empty_input in ("", None, float("nan"), "   \t\n  "):
        exp = explainer.explain(empty_input, top_n=5)
        assert exp.cleaned_statement == ""
        assert exp.is_empty_or_oov is True
        assert exp.active_feature_count == 0
        assert exp.positive_contributions == []
        assert exp.negative_contributions == []
        assert exp.feature_contributions_sum == pytest.approx(0.0, abs=1e-12)
        assert exp.reconstructed_decision_score == pytest.approx(exp.intercept, abs=1e-12)

    oov_exp = explainer.explain("xyzzyx qwertyz plughflux", top_n=5)
    assert oov_exp.is_empty_or_oov is True
    assert oov_exp.active_feature_count == 0
    assert oov_exp.positive_contributions == []
    assert oov_exp.negative_contributions == []
    assert oov_exp.reconstructed_decision_score == pytest.approx(oov_exp.intercept, abs=1e-12)


def test_unicode_punctuation_determinism_and_top_n() -> None:
    explainer = LocalExplainer.from_model_dir(PROJECT_ROOT / "models" / "binary_baseline")
    ascii_stmt = 'More than 50 percent of jobs - "not" a small change.'
    unicode_stmt = "  More   than 50 percent of jobs \u2014 \u201cnot\u201d a small change!!!\n"

    e1 = explainer.explain(ascii_stmt, top_n=3)
    e2 = explainer.explain(ascii_stmt, top_n=3)
    e_uni = explainer.explain(unicode_stmt, top_n=3)

    assert e1.to_dict() == e2.to_dict()
    assert e1.prob_true == pytest.approx(e_uni.prob_true, abs=1e-12)
    assert len(e1.positive_contributions) <= 3
    assert len(e1.negative_contributions) <= 3

    with pytest.raises(ValueError):
        explainer.explain(ascii_stmt, top_n=0)


def test_visualizations_cli_and_convenience_helper(capsys: pytest.CaptureFixture[str]) -> None:
    for fname in (
        "true_prediction_explanation.png",
        "false_prediction_explanation.png",
        "decision_score_waterfall.png",
        "global_vs_local_comparison.png",
    ):
        assert (PROJECT_ROOT / "images" / "phase1_6" / fname).exists()

    rc = explain_cli_main(["--text", "The government announced a new economic policy", "--top-n", "5"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Prediction" in captured
    assert "P(TRUE)" in captured
    assert "Limitation" in captured

    as_dict = explain_statement(
        "The government announced a new economic policy",
        model_dir=PROJECT_ROOT / "models" / "binary_baseline",
        top_n=4,
    )
    assert as_dict["predicted_label"] in {"TRUE", "FALSE"}
    assert len(as_dict["positive_contributions"]) <= 4
    assert len(as_dict["negative_contributions"]) <= 4


def test_vocabulary_coverage_and_oov_transparency() -> None:
    explainer = LocalExplainer.from_model_dir(PROJECT_ROOT / "models" / "binary_baseline")

    political_exp = explainer.explain(
        "Barack Obama is only the second Democrat in the last 75 years to win Ohio twice with more than 50 percent of the vote.",
        top_n=5,
    )
    pol_cov = political_exp.vocabulary_coverage
    assert pol_cov is not None
    assert pol_cov.coverage_ratio == pytest.approx(1.0, abs=1e-4)
    assert pol_cov.is_low_coverage is False
    assert pol_cov.coverage_level == "high"
    assert pol_cov.oov_count == 0
    assert pol_cov.oov_terms == []

    seawater_exp = explainer.explain(
        "Scientists have confirmed that drinking ordinary seawater provides more hydration than drinking fresh water.",
        top_n=8,
    )
    sea_cov = seawater_exp.vocabulary_coverage
    assert sea_cov is not None
    assert sea_cov.meaningful_tokens == 9
    assert sea_cov.in_vocabulary_tokens == 7
    assert sea_cov.oov_count == 2
    assert sea_cov.oov_terms == ["seawater", "hydration"]
    assert sea_cov.coverage_ratio == pytest.approx(7 / 9, abs=1e-3)
    assert sea_cov.is_low_coverage is True
    assert sea_cov.coverage_level == "limited"
    assert "NOT evidence that a statement is false" in sea_cov.notice

    oov_exp = explainer.explain("xyzzyx qwertyz plughflux", top_n=5)
    assert oov_exp.vocabulary_coverage is not None
    assert oov_exp.vocabulary_coverage.coverage_ratio == 0.0
    assert oov_exp.vocabulary_coverage.is_low_coverage is True
    assert oov_exp.vocabulary_coverage.coverage_level == "low"
    assert oov_exp.vocabulary_coverage.oov_terms == ["xyzzyx", "qwertyz", "plughflux"]
