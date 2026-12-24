"""Binary classification evaluation metrics for VeriScope AI."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

CLASS_NAMES: tuple[str, str] = ("FALSE", "TRUE")


def get_decision_scores(model: Any, X: Sequence[str]) -> tuple[np.ndarray | None, str | None]:
    """Return continuous positive-class scores for ROC-AUC / ROC curve calculation."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        return np.asarray(probs[:, 1], dtype=float), "predict_proba"
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return np.asarray(scores, dtype=float), "decision_function"
    return None, None


def compute_binary_metrics(
    model: Any,
    X: Sequence[str],
    y_true: Sequence[int] | np.ndarray,
    include_roc_curve: bool = False,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics on a single evaluation split."""
    y_arr = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(model.predict(X), dtype=int)

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])
    report_dict = classification_report(
        y_arr,
        y_pred,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_arr,
        y_pred,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        digits=4,
        zero_division=0,
    )

    scores, score_source = get_decision_scores(model, X)
    roc_auc: float | None = None
    roc_points: dict[str, list[float]] | None = None
    if scores is not None and len(np.unique(y_arr)) == 2:
        roc_auc = float(roc_auc_score(y_arr, scores))
        if include_roc_curve:
            fpr, tpr, thresholds = roc_curve(y_arr, scores)
            roc_points = {
                "fpr": [float(v) for v in fpr],
                "tpr": [float(v) for v in tpr],
                "thresholds": [float(v) for v in thresholds],
            }

    metrics_payload: dict[str, Any] = {
        "n_samples": int(len(y_arr)),
        "accuracy": float(accuracy_score(y_arr, y_pred)),
        "precision": float(precision_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "f1_positive": float(f1_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_arr, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_arr, y_pred, average="weighted", zero_division=0)),
        "roc_auc": roc_auc,
        "score_source": score_source,
        "per_class": {
            "FALSE": {
                "precision": float(report_dict["FALSE"]["precision"]),
                "recall": float(report_dict["FALSE"]["recall"]),
                "f1": float(report_dict["FALSE"]["f1-score"]),
                "support": int(report_dict["FALSE"]["support"]),
            },
            "TRUE": {
                "precision": float(report_dict["TRUE"]["precision"]),
                "recall": float(report_dict["TRUE"]["recall"]),
                "f1": float(report_dict["TRUE"]["f1-score"]),
                "support": int(report_dict["TRUE"]["support"]),
            },
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }
    if roc_points is not None:
        metrics_payload["roc_curve"] = roc_points
    return metrics_payload
