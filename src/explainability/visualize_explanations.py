"""Phase 1.6 local explanation visualizations saved under images/phase1_6/."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

if TYPE_CHECKING:
    from src.explainability.local_explainer import LocalExplainer, LocalExplanation


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")


def _wrap_text(text: str, width: int = 86) -> str:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        if cur and cur_len + 1 + len(w) > width:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += (1 if cur_len else 0) + len(w)
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)


def plot_local_feature_contributions(
    explanation: "LocalExplanation",
    output_path: Path,
    title_prefix: str,
) -> Path:
    """Plot signed positive (TRUE) and negative (FALSE) local TF-IDF contributions."""
    _apply_style()
    pos = sorted(explanation.positive_contributions, key=lambda c: c.contribution)
    neg = sorted(explanation.negative_contributions, key=lambda c: c.contribution)
    items = neg + pos

    terms = [c.term for c in items]
    contribs = [c.contribution for c in items]
    colors = ["#D9534F" if val < 0 else "#2E86AB" for val in contribs]

    fig, ax = plt.subplots(figsize=(9.5, max(5.2, 0.42 * len(items) + 1.8)))
    y = np.arange(len(terms))
    bars = ax.barh(y, contribs, color=colors)
    ax.axvline(0.0, color="#333333", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(terms, fontsize=9.5)

    max_abs = max((abs(v) for v in contribs), default=0.2)
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)

    for bar, val in zip(bars, contribs):
        offset = 4 if val >= 0 else -4
        ha = "left" if val >= 0 else "right"
        ax.annotate(
            f"{val:+.4f}",
            xy=(val, bar.get_y() + bar.get_height() / 2),
            xytext=(offset, 0),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.5,
        )

    wrapped = _wrap_text(explanation.statement, width=82)
    ax.set_title(
        f"{title_prefix} — Predicted: {explanation.predicted_label} "
        f"(P(TRUE)={explanation.prob_true:.3f}, P(FALSE)={explanation.prob_false:.3f})\n"
        f"\"{wrapped}\"",
        fontsize=10.5,
        pad=12,
    )
    ax.set_xlabel("Local Log-Odds Contribution (TF-IDF Weight × Logistic Coefficient)", fontsize=10)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_decision_score_waterfall(
    explanation: "LocalExplanation",
    output_path: Path,
    max_terms: int = 10,
) -> Path:
    """Plot cumulative log-odds steps from intercept to final decision score."""
    _apply_style()
    combined = list(explanation.positive_contributions) + list(explanation.negative_contributions)
    combined_sorted = sorted(combined, key=lambda c: abs(c.contribution), reverse=True)[:max_terms]
    # Order by contribution sign/magnitude cleanly for waterfall readability
    combined_display = sorted(combined_sorted, key=lambda c: c.contribution)

    shown_sum = sum(c.contribution for c in combined_display)
    remaining = explanation.feature_contributions_sum - shown_sum

    labels = ["Intercept (bias)"] + [f"'{c.term}'" for c in combined_display]
    deltas = [explanation.intercept] + [c.contribution for c in combined_display]
    if abs(remaining) > 1e-6:
        labels.append("Remaining active terms")
        deltas.append(remaining)

    starts: list[float] = []
    running = 0.0
    for idx, delta in enumerate(deltas):
        if idx == 0:
            starts.append(0.0)
            running = delta
        else:
            starts.append(running)
            running += delta

    labels.append("Final Decision Score (z)")
    final_score = explanation.model_decision_score

    fig, ax = plt.subplots(figsize=(10.5, max(5.6, 0.45 * len(labels) + 1.5)))
    y = np.arange(len(labels))

    for i in range(len(deltas)):
        delta = deltas[i]
        start = starts[i]
        if i == 0:
            color = "#7F8C8D"
        elif i == len(deltas) - 1 and labels[i] == "Remaining active terms":
            color = "#95A5A6"
        elif delta >= 0:
            color = "#2E86AB"
        else:
            color = "#D9534F"
        ax.barh(y[i], delta, left=start, color=color, height=0.65)
        end_x = start + delta
        ha = "left" if delta >= 0 else "right"
        offset = 4 if delta >= 0 else -4
        ax.annotate(
            f"{delta:+.4f}",
            xy=(end_x, y[i]),
            xytext=(offset, 0),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.5,
        )

    final_color = "#1B998B" if final_score >= 0 else "#C0392B"
    ax.barh(y[-1], final_score, left=0.0, color=final_color, height=0.65)
    ax.annotate(
        f"{final_score:+.4f} (P(TRUE)={explanation.prob_true:.3f})",
        xy=(final_score, y[-1]),
        xytext=(4 if final_score >= 0 else -4, 0),
        textcoords="offset points",
        ha="left" if final_score >= 0 else "right",
        va="center",
        fontsize=8.8,
        fontweight="bold",
    )

    ax.axvline(0.0, color="#222222", lw=1.1, linestyle="--", label="Decision Boundary (z = 0, P = 0.50)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.invert_yaxis()

    all_x = starts + [s + d for s, d in zip(starts, deltas)] + [0.0, final_score]
    pad = max(0.35, (max(all_x) - min(all_x)) * 0.28)
    ax.set_xlim(min(all_x) - pad * 0.45, max(all_x) + pad)

    ax.set_title(
        f"Decision-Score Waterfall — Predicted {explanation.predicted_label} "
        f"(z = {final_score:+.4f}, P(TRUE) = {explanation.prob_true:.4f})\n"
        f"\"{_wrap_text(explanation.statement, 82)}\"",
        fontsize=10.5,
        pad=12,
    )
    ax.set_xlabel("Cumulative Log-Odds Score (z)", fontsize=10)
    ax.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_global_vs_local_comparison(
    explainer: "LocalExplainer",
    explanation: "LocalExplanation",
    output_path: Path,
    top_n: int = 8,
) -> Path:
    """Compare top global model coefficients against local statement-specific contributions."""
    _apply_style()
    global_top = explainer.global_top_features(top_n=top_n // 2 + 2)
    g_items = sorted(global_top["negative"], key=lambda x: x["coefficient"]) + sorted(
        global_top["positive"], key=lambda x: x["coefficient"]
    )
    g_terms = [x["term"] for x in g_items]
    g_vals = [x["coefficient"] for x in g_items]
    g_colors = ["#D9534F" if v < 0 else "#2E86AB" for v in g_vals]

    l_items = sorted(explanation.negative_contributions, key=lambda c: c.contribution) + sorted(
        explanation.positive_contributions, key=lambda c: c.contribution
    )
    l_terms = [c.term for c in l_items]
    l_vals = [c.contribution for c in l_items]
    l_colors = ["#D9534F" if v < 0 else "#2E86AB" for v in l_vals]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2))

    y1 = np.arange(len(g_terms))
    ax1.barh(y1, g_vals, color=g_colors)
    ax1.axvline(0.0, color="#333333", lw=1.0)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(g_terms, fontsize=9)
    ax1.set_title("Global Model Coefficients (Across All 25,000 Features)", fontsize=11, pad=10)
    ax1.set_xlabel("Global Logistic Regression Coefficient (coef_)", fontsize=9.8)

    y2 = np.arange(len(l_terms))
    ax2.barh(y2, l_vals, color=l_colors)
    ax2.axvline(0.0, color="#333333", lw=1.0)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l_terms, fontsize=9)
    ax2.set_title("Local Contributions for Selected Statement (TF-IDF × coef_)", fontsize=11, pad=10)
    ax2.set_xlabel("Local Log-Odds Contribution", fontsize=9.8)

    fig.suptitle(
        "Global Model Importance vs. Local Prediction Explanation\n"
        f"Statement: \"{_wrap_text(explanation.statement, 95)}\"",
        fontsize=11.5,
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_phase1_6_visualizations(
    project_root: Path,
    explainer: "LocalExplainer | None" = None,
) -> list[str]:
    """Generate all four Phase 1.6 XAI charts using validation statements."""
    from src.explainability.local_explainer import LocalExplainer

    exp_engine = explainer or LocalExplainer.from_model_dir(
        project_root / "models" / "binary_baseline"
    )
    valid_path = project_root / "data" / "processed" / "validation_clean.csv"
    df = pd.read_csv(valid_path, dtype={"id": str, "statement": str}, keep_default_na=False)

    # Select representative validation TRUE and FALSE statements with both +/- features
    true_row = df[df["id"] == "7094.json"]
    false_row = df[df["id"] == "2426.json"]
    true_stmt = (
        str(true_row["statement"].iloc[0])
        if not true_row.empty
        else "Barack Obama is only the second Democrat in the last 75 years to win Ohio twice with more than 50 percent of the vote."
    )
    false_stmt = (
        str(false_row["statement"].iloc[0])
        if not false_row.empty
        else "The new health care law will cut $500 billion from Medicare. That will hurt the quality of our care."
    )

    exp_true = exp_engine.explain(true_stmt, top_n=8)
    exp_false = exp_engine.explain(false_stmt, top_n=8)

    out_dir = project_root / "images" / "phase1_6"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_local_feature_contributions(
            exp_true,
            out_dir / "true_prediction_explanation.png",
            "Local Explanation (Validation TRUE Example)",
        ),
        plot_local_feature_contributions(
            exp_false,
            out_dir / "false_prediction_explanation.png",
            "Local Explanation (Validation FALSE Example)",
        ),
        plot_decision_score_waterfall(
            exp_true,
            out_dir / "decision_score_waterfall.png",
        ),
        plot_global_vs_local_comparison(
            exp_engine,
            exp_true,
            out_dir / "global_vs_local_comparison.png",
        ),
    ]
    return [str(p) for p in paths]
