"""Publication-quality Phase 1 visualization generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")


def plot_class_distribution(
    split_counts: dict[str, dict[str, int]],
    output_path: Path,
) -> Path:
    """Plot binary class distribution across train, validation, and test splits."""
    _apply_style()
    splits = list(split_counts.keys())
    false_vals = [split_counts[s]["FALSE"] for s in splits]
    true_vals = [split_counts[s]["TRUE"] for s in splits]

    x = np.arange(len(splits))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    bars_f = ax.bar(x - width / 2, false_vals, width, label="FALSE (0)", color="#D9534F")
    bars_t = ax.bar(x + width / 2, true_vals, width, label="TRUE (1)", color="#2E86AB")

    ax.set_title("Reconstructed LIAR Dataset — Binary Class Distribution", fontsize=13, pad=12)
    ax.set_xlabel("Dataset Split", fontsize=11)
    ax.set_ylabel("Number of Statements", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=10)
    ax.set_ylim(0, max(false_vals + true_vals) * 1.15)
    ax.legend(title="Binary Label")

    for bars in (bars_f, bars_t):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:,}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_validation_model_comparison(
    best_lr: dict[str, Any],
    best_svm: dict[str, Any],
    output_path: Path,
) -> Path:
    """Compare best Logistic Regression vs. best LinearSVC on validation_clean.csv."""
    _apply_style()
    metric_keys = ["accuracy", "macro_f1", "weighted_f1", "roc_auc"]
    metric_labels = ["Accuracy", "Macro F1", "Weighted F1", "ROC-AUC"]

    lr_vals = [best_lr["validation_metrics"][k] for k in metric_keys]
    svm_vals = [best_svm["validation_metrics"][k] for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(
        x - width / 2,
        lr_vals,
        width,
        label=f"Logistic Regression ({best_lr['name']})",
        color="#1B998B",
    )
    b2 = ax.bar(
        x + width / 2,
        svm_vals,
        width,
        label=f"LinearSVC ({best_svm['name']})",
        color="#5C6BC0",
    )

    ax.set_title("Validation Performance: Best Logistic Regression vs. Best LinearSVC", fontsize=12.5, pad=12)
    ax.set_xlabel("Evaluation Metric", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0.0, 0.85)
    ax.legend(loc="upper right", fontsize=9)

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm_values: list[list[int]],
    model_title: str,
    output_path: Path,
) -> Path:
    """Plot confusion matrix heatmap with counts and row-normalized percentages."""
    _apply_style()
    cm = np.asarray(cm_values, dtype=int)
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    annot = np.array(
        [
            [f"{cm[i, j]}\n({pct[i, j] * 100:.1f}%)" for j in range(cm.shape[1])]
            for i in range(cm.shape[0])
        ]
    )

    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["FALSE (0)", "TRUE (1)"],
        yticklabels=["FALSE (0)", "TRUE (1)"],
        ax=ax,
    )
    ax.set_title(f"Test Set Confusion Matrix\n{model_title}", fontsize=12, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("Actual Label", fontsize=11)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_prf_comparison(
    test_metrics: dict[str, Any],
    model_title: str,
    output_path: Path,
) -> Path:
    """Plot Precision, Recall, and F1-score per class and overall averages on test set."""
    _apply_style()
    report = test_metrics["classification_report"]
    categories = ["FALSE (0)", "TRUE (1)", "Macro Avg", "Weighted Avg"]
    keys = ["FALSE", "TRUE", "macro avg", "weighted avg"]

    precision_vals = [report[k]["precision"] for k in keys]
    recall_vals = [report[k]["recall"] for k in keys]
    f1_vals = [report[k]["f1-score"] for k in keys]

    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(x - width, precision_vals, width, label="Precision", color="#2E86AB")
    b2 = ax.bar(x, recall_vals, width, label="Recall", color="#F18F01")
    b3 = ax.bar(x + width, f1_vals, width, label="F1-Score", color="#1B998B")

    ax.set_title(f"Test Precision, Recall & F1 Comparison — {model_title}", fontsize=12.5, pad=12)
    ax.set_xlabel("Class / Summary Average", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0.0, 0.85)
    ax.legend(loc="upper right")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_roc_curve(
    test_metrics: dict[str, Any],
    model_title: str,
    output_path: Path,
) -> Path | None:
    """Plot ROC curve on test_clean.csv if ROC points were computed."""
    roc_data = test_metrics.get("roc_curve")
    roc_auc = test_metrics.get("roc_auc")
    if roc_data is None or roc_auc is None:
        return None

    _apply_style()
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    ax.plot(
        roc_data["fpr"],
        roc_data["tpr"],
        color="#2E86AB",
        lw=2.0,
        label=f"{model_title} (AUC = {roc_auc:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="#7F8C8D", lw=1.3, linestyle="--", label="Random Baseline (AUC = 0.5000)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_title(f"Test ROC Curve — {model_title}", fontsize=12.5, pad=12)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.legend(loc="lower right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def generate_phase1_visualizations(
    output_dir: Path,
    split_counts: dict[str, dict[str, int]],
    best_lr: dict[str, Any],
    best_svm: dict[str, Any],
    selected_experiment: dict[str, Any],
    test_metrics: dict[str, Any],
) -> list[str]:
    """Generate all Phase 1 charts and return their relative paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_title = f"{selected_experiment['algorithm']} ({selected_experiment['name']})"

    paths = [
        plot_class_distribution(split_counts, output_dir / "class_distribution.png"),
        plot_validation_model_comparison(
            best_lr, best_svm, output_dir / "validation_model_comparison.png"
        ),
        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            model_title,
            output_dir / "test_confusion_matrix.png",
        ),
        plot_prf_comparison(
            test_metrics,
            model_title,
            output_dir / "test_prf_comparison.png",
        ),
    ]
    roc_path = plot_roc_curve(test_metrics, model_title, output_dir / "test_roc_curve.png")
    if roc_path is not None:
        paths.append(roc_path)
    return [str(p) for p in paths]
