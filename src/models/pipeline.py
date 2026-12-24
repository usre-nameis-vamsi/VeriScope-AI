"""Leak-free TF-IDF + linear classification pipeline for VeriScope AI."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import DEFAULT_MODEL_DIR
from src.evaluation.metrics import compute_binary_metrics
from src.features.tfidf import TFIDFConfig, build_tfidf_vectorizer
from src.preprocessing.text_preprocessor import PreprocessingConfig, TextPreprocessor

LABEL_TO_INT: dict[str, int] = {"FALSE": 0, "TRUE": 1}
INT_TO_LABEL: dict[int, str] = {0: "FALSE", 1: "TRUE"}


@dataclass(frozen=True)
class ExperimentSpec:
    """Reproducible training experiment specification."""

    name: str
    algorithm: str  # "LogisticRegression" or "LinearSVC"
    C: float
    class_weight: str | None
    tfidf_config: TFIDFConfig
    random_state: int = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "algorithm": self.algorithm,
            "C": self.C,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
            "tfidf_config": self.tfidf_config.to_dict(),
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_processed_split(csv_path: Path) -> tuple[pd.Series, np.ndarray, dict[str, int]]:
    """Load statements and binary targets from a processed split without metadata leakage."""
    df = pd.read_csv(
        csv_path,
        dtype={"statement": str, "binary_label": str},
        keep_default_na=False,
    )
    statements = df["statement"].astype(str)
    y = df["binary_label"].map(LABEL_TO_INT)
    if y.isna().any():
        bad = df.loc[y.isna(), "binary_label"].unique().tolist()
        raise ValueError(f"{csv_path}: unexpected binary_label values {bad}")
    y_arr = y.to_numpy(dtype=int)
    counts = {
        "FALSE": int((y_arr == 0).sum()),
        "TRUE": int((y_arr == 1).sum()),
    }
    return statements, y_arr, counts


def build_classification_pipeline(
    spec: ExperimentSpec,
    preprocessing_config: PreprocessingConfig | None = None,
) -> Pipeline:
    """Build an unfitted sklearn Pipeline combining preprocessing, TF-IDF, and classifier."""
    prep_cfg = preprocessing_config or PreprocessingConfig()
    preprocessor = TextPreprocessor(**prep_cfg.to_dict())
    vectorizer = build_tfidf_vectorizer(spec.tfidf_config)

    if spec.algorithm == "LogisticRegression":
        clf: Any = LogisticRegression(
            C=spec.C,
            class_weight=spec.class_weight,
            solver="liblinear",
            max_iter=1000,
            random_state=spec.random_state,
        )
    elif spec.algorithm == "LinearSVC":
        clf = LinearSVC(
            C=spec.C,
            class_weight=spec.class_weight,
            dual="auto",
            max_iter=5000,
            random_state=spec.random_state,
        )
    else:
        raise ValueError(f"Unsupported algorithm: {spec.algorithm!r}")

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("tfidf", vectorizer),
            ("classifier", clf),
        ]
    )


def default_experiment_specs() -> list[ExperimentSpec]:
    """Focused, reproducible validation experiment grid (no excessive search)."""
    tfidf_std = TFIDFConfig(
        ngram_range=(1, 2), min_df=2, max_df=0.95, max_features=25000,
        sublinear_tf=True, stop_words_mode="none",
    )
    tfidf_no_sub = TFIDFConfig(
        ngram_range=(1, 2), min_df=2, max_df=0.95, max_features=25000,
        sublinear_tf=False, stop_words_mode="none",
    )
    tfidf_neg_safe = TFIDFConfig(
        ngram_range=(1, 2), min_df=2, max_df=0.95, max_features=25000,
        sublinear_tf=True, stop_words_mode="negation_safe",
    )
    tfidf_english_sw = TFIDFConfig(
        ngram_range=(1, 2), min_df=2, max_df=0.95, max_features=25000,
        sublinear_tf=True, stop_words_mode="english",
    )
    tfidf_compact = TFIDFConfig(
        ngram_range=(1, 2), min_df=3, max_df=0.90, max_features=15000,
        sublinear_tf=True, stop_words_mode="none",
    )

    specs: list[ExperimentSpec] = [
        # Logistic Regression experiments
        ExperimentSpec("logreg_c0.25_none_sub", "LogisticRegression", 0.25, None, tfidf_std),
        ExperimentSpec("logreg_c0.5_none_sub", "LogisticRegression", 0.5, None, tfidf_std),
        ExperimentSpec("logreg_c1.0_none_sub", "LogisticRegression", 1.0, None, tfidf_std),
        ExperimentSpec("logreg_c2.0_none_sub", "LogisticRegression", 2.0, None, tfidf_std),
        ExperimentSpec("logreg_c0.5_balanced_sub", "LogisticRegression", 0.5, "balanced", tfidf_std),
        ExperimentSpec("logreg_c1.0_balanced_sub", "LogisticRegression", 1.0, "balanced", tfidf_std),
        ExperimentSpec("logreg_c1.0_none_nosub", "LogisticRegression", 1.0, None, tfidf_no_sub),
        ExperimentSpec("logreg_c1.0_negsafe_sub", "LogisticRegression", 1.0, None, tfidf_neg_safe),
        ExperimentSpec("logreg_c1.0_englishsw_sub", "LogisticRegression", 1.0, None, tfidf_english_sw),
        ExperimentSpec("logreg_c0.5_compact_sub", "LogisticRegression", 0.5, None, tfidf_compact),
        # LinearSVC experiments
        ExperimentSpec("linsvc_c0.1_none_sub", "LinearSVC", 0.1, None, tfidf_std),
        ExperimentSpec("linsvc_c0.25_none_sub", "LinearSVC", 0.25, None, tfidf_std),
        ExperimentSpec("linsvc_c0.5_none_sub", "LinearSVC", 0.5, None, tfidf_std),
        ExperimentSpec("linsvc_c1.0_none_sub", "LinearSVC", 1.0, None, tfidf_std),
        ExperimentSpec("linsvc_c0.1_balanced_sub", "LinearSVC", 0.1, "balanced", tfidf_std),
        ExperimentSpec("linsvc_c0.25_balanced_sub", "LinearSVC", 0.25, "balanced", tfidf_std),
        ExperimentSpec("linsvc_c0.25_negsafe_sub", "LinearSVC", 0.25, None, tfidf_neg_safe),
        ExperimentSpec("linsvc_c0.25_compact_sub", "LinearSVC", 0.25, None, tfidf_compact),
    ]
    return specs


def _selection_key(record: dict[str, Any]) -> tuple[float, float, float]:
    vm = record["validation_metrics"]
    return (
        vm["macro_f1"],
        vm["accuracy"],
        vm["roc_auc"] if vm["roc_auc"] is not None else 0.0,
    )


def run_phase1_training(
    project_root: Path | None = None,
    specs: list[ExperimentSpec] | None = None,
    model_dir: Path | None = None,
    images_dir: Path | None = None,
) -> dict[str, Any]:
    """Train on train_clean.csv, select strictly on validation_clean.csv,
    then evaluate the single selected model once on test_clean.csv.
    """
    root = project_root or Path(__file__).resolve().parent.parent
    train_path = root / "data" / "processed" / "train_clean.csv"
    valid_path = root / "data" / "processed" / "validation_clean.csv"
    test_path = root / "data" / "processed" / "test_clean.csv"

    X_train, y_train, train_counts = load_processed_split(train_path)
    X_valid, y_valid, valid_counts = load_processed_split(valid_path)

    prep_cfg = PreprocessingConfig()
    exp_specs = specs or default_experiment_specs()

    experiments: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for spec in exp_specs:
        pipeline = build_classification_pipeline(spec, prep_cfg)
        pipeline.fit(X_train, y_train)
        val_metrics = compute_binary_metrics(pipeline, X_valid, y_valid, include_roc_curve=False)
        vocab_size = int(len(pipeline.named_steps["tfidf"].vocabulary_))

        record = spec.to_dict()
        record["vocab_size"] = vocab_size
        record["validation_metrics"] = val_metrics
        experiments.append(record)
        fitted_pipelines[spec.name] = pipeline

    lr_runs = [e for e in experiments if e["algorithm"] == "LogisticRegression"]
    svm_runs = [e for e in experiments if e["algorithm"] == "LinearSVC"]
    if not lr_runs or not svm_runs:
        raise RuntimeError("Both LogisticRegression and LinearSVC experiments are required.")

    best_lr = max(lr_runs, key=_selection_key)
    best_svm = max(svm_runs, key=_selection_key)
    selected = max([best_lr, best_svm], key=_selection_key)
    selected_pipeline = fitted_pipelines[selected["name"]]

    # Test set is loaded and evaluated exactly ONCE on the selected final model.
    X_test, y_test, test_counts = load_processed_split(test_path)
    test_metrics = compute_binary_metrics(
        selected_pipeline, X_test, y_test, include_roc_curve=True
    )

    out_model_dir = model_dir or (root / DEFAULT_MODEL_DIR)
    out_model_dir.mkdir(parents=True, exist_ok=True)
    model_artifact_path = out_model_dir / "model.joblib"
    joblib.dump(selected_pipeline, model_artifact_path, compress=3)

    out_images_dir = images_dir or (root / "images" / "phase1")
    split_counts = {
        "Train (clean)": train_counts,
        "Validation (clean)": valid_counts,
        "Test (clean)": test_counts,
    }
    import matplotlib
    import nltk
    import seaborn
    from src.evaluation.visualize import generate_phase1_visualizations

    saved_images = generate_phase1_visualizations(
        output_dir=out_images_dir,
        split_counts=split_counts,
        best_lr=best_lr,
        best_svm=best_svm,
        selected_experiment=selected,
        test_metrics=test_metrics,
    )

    metadata: dict[str, Any] = {
        "project": "VeriScope AI - Phase 1.4 Binary Baseline",
        "model_artifact": "models/binary_baseline/model.joblib",
        "selected_model": {
            "name": selected["name"],
            "algorithm": selected["algorithm"],
            "hyperparameters": {
                "C": selected["C"],
                "class_weight": selected["class_weight"],
                "random_state": selected["random_state"],
            },
            "vocab_size": selected["vocab_size"],
            "selection_criterion": "Maximum validation Macro F1-score (tie-break: accuracy, ROC-AUC)",
        },
        "preprocessing_config": prep_cfg.to_dict(),
        "tfidf_config": selected["tfidf_config"],
        "datasets": {
            "train": {
                "path": "data/processed/train_clean.csv",
                "n_samples": len(y_train),
                "class_counts": train_counts,
                "sha256": _sha256_file(train_path),
            },
            "validation": {
                "path": "data/processed/validation_clean.csv",
                "n_samples": len(y_valid),
                "class_counts": valid_counts,
                "sha256": _sha256_file(valid_path),
            },
            "test": {
                "path": "data/processed/test_clean.csv",
                "n_samples": len(y_test),
                "class_counts": test_counts,
                "sha256": _sha256_file(test_path),
            },
        },
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": seaborn.__version__,
            "nltk": nltk.__version__,
        },
        "best_logistic_regression_validation": best_lr,
        "best_linear_svm_validation": best_svm,
        "all_validation_experiments": experiments,
        "test_evaluation": {k: v for k, v in test_metrics.items() if k != "roc_curve"},
        "visualizations": [
            str(Path(p).relative_to(root)).replace("\\", "/")
            if Path(p).is_absolute() and root in Path(p).parents
            else p.replace("\\", "/")
            for p in saved_images
        ],
    }

    metadata_path = out_model_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return metadata


def load_binary_model(model_dir: Path | None = None) -> tuple[Pipeline, dict[str, Any]]:
    """Load the saved Phase 1.4 Pipeline and metadata bundle."""
    base_dir = model_dir or DEFAULT_MODEL_DIR
    pipeline: Pipeline = joblib.load(base_dir / "model.joblib")
    metadata_path = base_dir / "metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    return pipeline, metadata


def predict_statements(
    statements: Sequence[object],
    model_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic inference using the saved preprocessing + TF-IDF + classifier pipeline."""
    pipeline, metadata = load_binary_model(model_dir)
    preprocessor: TextPreprocessor = pipeline.named_steps["preprocessor"]
    cleaned = preprocessor.transform(statements)
    preds = pipeline.predict(statements)

    probs = pipeline.predict_proba(statements) if hasattr(pipeline, "predict_proba") else None
    scores = (
        pipeline.decision_function(statements)
        if hasattr(pipeline, "decision_function")
        else None
    )

    model_name = metadata.get("selected_model", {}).get("name", type(pipeline.named_steps["classifier"]).__name__)
    results: list[dict[str, Any]] = []
    for idx, raw_stmt in enumerate(statements):
        pred_int = int(preds[idx])
        prob_true = float(probs[idx, 1]) if probs is not None else None
        confidence = (
            float(probs[idx, pred_int]) if probs is not None else None
        )
        decision_score = float(scores[idx]) if scores is not None else None
        results.append(
            {
                "statement": "" if raw_stmt is None else str(raw_stmt),
                "cleaned_statement": cleaned[idx],
                "predicted_binary_int": pred_int,
                "predicted_label": INT_TO_LABEL[pred_int],
                "probability_true": prob_true,
                "confidence": confidence,
                "decision_score": decision_score,
                "model_name": model_name,
            }
        )
    return results
