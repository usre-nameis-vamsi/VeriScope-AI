"""Phase 1.5 visualizations saved under images/phase1_5/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")


def plot_fp_fn_outcome_analysis(pred_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot outcome counts (TN/FP/FN/TP) and statement word-count distributions."""
    _apply_style()
    order = ["TN", "FP", "FN", "TP"]
    palette = {
        "TN": "#2E86AB",
        "FP": "#D9534F",
        "FN": "#F18F01",
        "TP": "#1B998B",
    }
    counts = [int((pred_df["outcome"] == o).sum()) for o in order]
    total = len(pred_df)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    bars = ax1.bar(order, counts, color=[palette[o] for o in order])
    ax1.set_title("Validation Outcome Breakdown (n = 1,284)", fontsize=12, pad=10)
    ax1.set_xlabel("Prediction Outcome", fontsize=10.5)
    ax1.set_ylabel("Statement Count", fontsize=10.5)
    ax1.set_ylim(0, max(counts) * 1.18)
    for bar, cnt in zip(bars, counts):
        ax1.annotate(
            f"{cnt}\n({cnt / total * 100:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, cnt),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    sns.boxplot(
        data=pred_df,
        x="outcome",
        y="word_count",
        order=order,
        hue="outcome",
        palette=palette,
        legend=False,
        showfliers=False,
        ax=ax2,
    )
    ax2.set_title("Statement Word Count by Prediction Outcome", fontsize=12, pad=10)
    ax2.set_xlabel("Prediction Outcome", fontsize=10.5)
    ax2.set_ylabel("Cleaned Word Count", fontsize=10.5)

    fig.suptitle(
        "Phase 1.5 Error Analysis — False Positives, False Negatives & Correct Predictions",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confidence_distribution(
    pred_df: pd.DataFrame,
    confidence_bins: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot confidence histogram for correct vs. incorrect predictions and bin accuracy."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    correct_conf = pred_df.loc[pred_df["is_correct"], "confidence"]
    wrong_conf = pred_df.loc[~pred_df["is_correct"], "confidence"]

    bins = np.linspace(0.50, 0.90, 17)
    ax1.hist(
        correct_conf,
        bins=bins,
        alpha=0.65,
        label=f"Correct (n={len(correct_conf)}, mean={correct_conf.mean():.3f})",
        color="#1B998B",
    )
    ax1.hist(
        wrong_conf,
        bins=bins,
        alpha=0.65,
        label=f"Misclassified (n={len(wrong_conf)}, mean={wrong_conf.mean():.3f})",
        color="#D9534F",
    )
    ax1.set_title("Confidence Distribution: Correct vs. Misclassified", fontsize=12, pad=10)
    ax1.set_xlabel("Predicted Class Probability (max P)", fontsize=10.5)
    ax1.set_ylabel("Statement Count", fontsize=10.5)
    ax1.legend(loc="upper right", fontsize=9)

    valid_bins = [b for b in confidence_bins if b["accuracy"] is not None]
    b_labels = [b["bin"] for b in valid_bins]
    b_accs = [b["accuracy"] for b in valid_bins]
    b_counts = [b["count"] for b in valid_bins]

    bars = ax2.bar(b_labels, b_accs, color="#2E86AB")
    ax2.axhline(0.50, color="#7F8C8D", linestyle="--", lw=1.2, label="Random Chance (0.50)")
    ax2.set_title("Validation Accuracy Across Confidence Bins", fontsize=12, pad=10)
    ax2.set_xlabel("Confidence Bin", fontsize=10.5)
    ax2.set_ylabel("Empirical Accuracy", fontsize=10.5)
    ax2.set_ylim(0.0, 1.0)
    ax2.tick_params(axis="x", rotation=20)
    ax2.legend(loc="upper left", fontsize=9)

    for bar, acc, cnt in zip(bars, b_accs, b_counts):
        ax2.annotate(
            f"{acc:.2f}\n(n={cnt})",
            xy=(bar.get_x() + bar.get_width() / 2, acc),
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


def plot_six_label_error_comparison(
    six_class_rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot accuracy and error rate across all six original LIAR truthfulness labels."""
    _apply_style()
    labels = [f"{r['original_label']}\n(->{r['mapped_binary_label']}, n={r['count']})" for r in six_class_rows]
    accs = [r["accuracy"] for r in six_class_rows]
    errs = [r["error_rate"] for r in six_class_rows]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    b1 = ax.bar(x - width / 2, accs, width, label="Accuracy vs. Mapped Binary Label", color="#1B998B")
    b2 = ax.bar(x + width / 2, errs, width, label="Error Rate", color="#D9534F")

    ax.axhline(0.50, color="#7F8C8D", linestyle="--", lw=1.1, label="Random Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.0, 0.95)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=9)
    ax.set_title(
        "Binary Model Accuracy & Error Rate by Original LIAR 6-Class Label (Validation)",
        fontsize=12.5,
        pad=32,
    )

    for bars in (b1, b2):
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


def plot_feature_importance(
    lexical_features: dict[str, Any],
    output_path: Path,
    top_k: int = 15,
) -> Path:
    """Plot top positive (TRUE) and negative (FALSE) Logistic Regression coefficients."""
    _apply_style()
    pos = lexical_features["top_positive_true_features"][:top_k][::-1]
    neg = lexical_features["top_negative_false_features"][:top_k]

    terms = [r["term"] for r in neg] + [r["term"] for r in pos]
    coefs = [r["coefficient"] for r in neg] + [r["coefficient"] for r in pos]
    colors = ["#D9534F" if c < 0 else "#2E86AB" for c in coefs]

    fig, ax = plt.subplots(figsize=(9.6, 8.2))
    y = np.arange(len(terms))
    ax.barh(y, coefs, color=colors)
    ax.axvline(0.0, color="#333333", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(terms, fontsize=9)
    ax.set_title(
        f"Top {top_k} FALSE-Weighted vs. Top {top_k} TRUE-Weighted TF-IDF Features\n"
        "(Statistical Correlation Only — Does Not Establish Factual Truth)",
        fontsize=11.5,
        pad=12,
    )
    ax.set_xlabel("Logistic Regression Coefficient (Log-Odds Weight)", fontsize=10.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_uncertainty_abstention(
    abstention_rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot coverage vs. accuracy tradeoff across validation confidence thresholds."""
    _apply_style()
    thresholds = [r["confidence_threshold"] for r in abstention_rows]
    coverages = [r["coverage"] * 100.0 for r in abstention_rows]
    accuracies = [
        (r["covered_accuracy"] * 100.0) if r["covered_accuracy"] is not None else np.nan
        for r in abstention_rows
    ]
    abstained_accs = [
        (r["abstained_accuracy"] * 100.0) if r["abstained_accuracy"] is not None else np.nan
        for r in abstention_rows
    ]

    fig, ax1 = plt.subplots(figsize=(9.2, 5.4))
    l1 = ax1.plot(
        thresholds,
        accuracies,
        marker="o",
        lw=2.2,
        color="#1B998B",
        label="Accuracy on Covered Predictions (%)",
    )
    l2 = ax1.plot(
        thresholds,
        abstained_accs,
        marker="s",
        lw=1.8,
        linestyle="--",
        color="#D9534F",
        label="Accuracy on Abstained Predictions (%)",
    )
    ax1.set_xlabel("Minimum Confidence Threshold (Abstain if max P < threshold)", fontsize=10.5)
    ax1.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax1.set_ylim(45.0, 82.0)

    ax2 = ax1.twinx()
    l3 = ax2.plot(
        thresholds,
        coverages,
        marker="^",
        lw=2.0,
        color="#2E86AB",
        label="Prediction Coverage (%)",
    )
    ax2.set_ylabel("Coverage (%)", fontsize=10.5)
    ax2.set_ylim(0.0, 108.0)

    lines = l1 + l2 + l3
    labels = [line.get_label() for line in lines]
    ax1.legend(
        lines,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
        fontsize=9,
    )
    ax1.set_title("Validation Uncertainty & Abstention Policy Tradeoff", fontsize=12.5, pad=12)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_phase1_5_visualizations(
    output_dir: Path,
    pred_df: pd.DataFrame,
    six_class_rows: list[dict[str, Any]],
    confidence_bins: list[dict[str, Any]],
    abstention_rows: list[dict[str, Any]],
    lexical_features: dict[str, Any],
) -> list[str]:
    """Generate all five Phase 1.5 visualizations and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_fp_fn_outcome_analysis(pred_df, output_dir / "fp_fn_outcome_analysis.png"),
        plot_confidence_distribution(
            pred_df, confidence_bins, output_dir / "confidence_distribution.png"
        ),
        plot_six_label_error_comparison(
            six_class_rows, output_dir / "six_label_error_comparison.png"
        ),
        plot_feature_importance(lexical_features, output_dir / "feature_importance.png"),
        plot_uncertainty_abstention(
            abstention_rows, output_dir / "uncertainty_abstention_analysis.png"
        ),
    ]
    return [str(p) for p in paths]
