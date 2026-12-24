"""Automated tests for Phase 1.4 preprocessing, TF-IDF, pipeline, evaluation, and artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.reconstruct_datasets import sha256_file
from src.evaluation.metrics import compute_binary_metrics
from src.features.tfidf import TFIDFConfig, build_tfidf_vectorizer
from src.models.pipeline import (
    ExperimentSpec,
    build_classification_pipeline,
    load_binary_model,
    predict_statements,
)
from src.preprocessing.text_preprocessor import TextPreprocessor, clean_text


def test_text_preprocessing_handles_edge_cases_and_preserves_negation() -> None:
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text("   \t\n  ") == ""

    raw = "“Obama” didn’t cut\x07 taxes — see https://example.com/bill  today!"
    cleaned = clean_text(raw)
    assert cleaned == '"obama" didn\'t cut taxes - see <url> today!'
    assert "didn't" in cleaned
    assert clean_text(raw) == cleaned  # deterministic

    neg_text = "Not one senator did not vote no on this bill."
    assert "not" in clean_text(neg_text)
    assert "no" in clean_text(neg_text)


def test_tfidf_fits_vocabulary_on_training_only() -> None:
    train_texts = [
        "economy job growth tax cut",
        "health care reform bill",
        "education funding school budget",
        "tax cut budget growth",
    ]
    val_texts = ["unseenvaltoken quantumflux"]
    test_texts = ["unseentesttoken hyperdrive"]

    prep = TextPreprocessor()
    vec = build_tfidf_vectorizer(
        TFIDFConfig(
            ngram_range=(1, 2),
            min_df=1,
            max_df=1.0,
            max_features=500,
            sublinear_tf=True,
            stop_words_mode="negation_safe",
        )
    )
    X_tr = vec.fit_transform(prep.transform(train_texts))
    assert X_tr.shape[0] == len(train_texts)
    assert "economy" in vec.vocabulary_
    assert "job growth" in vec.vocabulary_
    assert "unseenvaltoken" not in vec.vocabulary_
    assert "unseentesttoken" not in vec.vocabulary_

    X_val = vec.transform(prep.transform(val_texts))
    X_te = vec.transform(prep.transform(test_texts))
    assert X_val.nnz == 0
    assert X_te.nnz == 0
    assert "unseenvaltoken" not in vec.vocabulary_
    assert "unseentesttoken" not in vec.vocabulary_


@pytest.mark.parametrize("algorithm", ["LogisticRegression", "LinearSVC"])
def test_pipeline_training_and_reproducibility(algorithm: str) -> None:
    X_train = [
        "job growth reached record levels last year",
        "median income rose across every state",
        "schools received historic funding increases",
        "tax revenue grew after the policy passed",
        "billions of dollars vanished overnight",
        "secret plot mandates fake microchip tracking",
        "aliens endorsed the tax hike last week",
        "fabricated claim about zero jobs created",
    ]
    y_train = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    X_eval = ["record job growth and school funding", "secret plot microchip tracking"]

    cfg = TFIDFConfig(ngram_range=(1, 2), min_df=1, max_df=1.0, max_features=200, sublinear_tf=True)
    spec = ExperimentSpec(
        name=f"test_{algorithm}",
        algorithm=algorithm,
        C=1.0,
        class_weight=None,
        tfidf_config=cfg,
        random_state=42,
    )

    p1 = build_classification_pipeline(spec)
    p2 = build_classification_pipeline(spec)
    p1.fit(X_train, y_train)
    p2.fit(X_train, y_train)

    assert p1.named_steps["tfidf"].vocabulary_ == p2.named_steps["tfidf"].vocabulary_
    np.testing.assert_allclose(
        p1.named_steps["classifier"].coef_,
        p2.named_steps["classifier"].coef_,
    )
    assert np.array_equal(p1.predict(X_eval), p2.predict(X_eval))


def test_evaluation_metrics_correctness() -> None:
    X_train = [
        "true fact verified data",
        "accurate economic report",
        "confirmed official record",
        "false hoax rumor fake",
        "fabricated conspiracy myth",
        "misleading bogus claim",
    ]
    y_train = np.array([1, 1, 1, 0, 0, 0])
    spec = ExperimentSpec(
        name="metrics_check",
        algorithm="LogisticRegression",
        C=1.0,
        class_weight=None,
        tfidf_config=TFIDFConfig(ngram_range=(1, 1), min_df=1, max_df=1.0, max_features=100),
    )
    pipe = build_classification_pipeline(spec)
    pipe.fit(X_train, y_train)

    X_eval = ["true official report", "false rumor claim", "verified accurate data", "bogus hoax"]
    y_eval = np.array([1, 0, 1, 0])

    computed = compute_binary_metrics(pipe, X_eval, y_eval, include_roc_curve=True)
    y_pred = pipe.predict(X_eval)
    y_prob = pipe.predict_proba(X_eval)[:, 1]

    assert computed["accuracy"] == pytest.approx(accuracy_score(y_eval, y_pred))
    assert computed["precision"] == pytest.approx(precision_score(y_eval, y_pred, pos_label=1, zero_division=0))
    assert computed["recall"] == pytest.approx(recall_score(y_eval, y_pred, pos_label=1, zero_division=0))
    assert computed["macro_f1"] == pytest.approx(f1_score(y_eval, y_pred, average="macro", zero_division=0))
    assert computed["weighted_f1"] == pytest.approx(f1_score(y_eval, y_pred, average="weighted", zero_division=0))
    assert computed["roc_auc"] == pytest.approx(roc_auc_score(y_eval, y_prob))
    assert computed["confusion_matrix"] == confusion_matrix(y_eval, y_pred, labels=[0, 1]).tolist()
    assert "roc_curve" in computed


def test_saved_model_artifact_load_and_predict() -> None:
    model_dir = PROJECT_ROOT / "models" / "binary_baseline"
    assert (model_dir / "model.joblib").exists()
    assert (model_dir / "metadata.json").exists()

    pipeline, metadata = load_binary_model(model_dir)
    assert "preprocessor" in pipeline.named_steps
    assert "tfidf" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps
    assert hasattr(pipeline.named_steps["tfidf"], "vocabulary_")
    assert metadata["selected_model"]["vocab_size"] == len(pipeline.named_steps["tfidf"].vocabulary_)

    samples = [
        "The unemployment rate fell to 4.4 percent last year.",
        "Secret microchips were placed inside water bottles across the country.",
        "",
    ]
    outputs = predict_statements(samples, model_dir)
    assert len(outputs) == 3
    for out in outputs:
        assert out["predicted_label"] in {"TRUE", "FALSE"}
        assert out["predicted_binary_int"] in {0, 1}
        assert out["decision_score"] is not None


def test_legacy_models_and_visualizations_preserved() -> None:
    assert (PROJECT_ROOT / "final_model.sav").exists()
    assert (PROJECT_ROOT / "model.pkl").exists()
    assert sha256_file(PROJECT_ROOT / "final_model.sav") == (
        "E4079FB6F6D30497F9664FE88C796E06F93C11EDF20604F22D3996EA0FA34547"
    )
    assert sha256_file(PROJECT_ROOT / "model.pkl") == (
        "030A80FD9394AD57C525E9814212774CCF96E36EDE2EEDB002E0607F6CBF476C"
    )

    phase1_imgs = PROJECT_ROOT / "images" / "phase1"
    for fname in (
        "class_distribution.png",
        "validation_model_comparison.png",
        "test_confusion_matrix.png",
        "test_prf_comparison.png",
        "test_roc_curve.png",
    ):
        assert (phase1_imgs / fname).exists()
