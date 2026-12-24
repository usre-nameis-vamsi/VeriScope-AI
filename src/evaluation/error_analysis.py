"""Phase 1.5 advanced error, six-class, confidence, robustness, and lexical analysis.

Operates strictly on the frozen Phase 1.4 model artifact and validation data
(plus controlled perturbation probes) without retraining or touching test data.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.pipeline import DEFAULT_MODEL_DIR, INT_TO_LABEL, LABEL_TO_INT, load_binary_model

SIX_CLASS_ORDER: tuple[str, ...] = (
    "pants-fire",
    "false",
    "barely-true",
    "half-true",
    "mostly-true",
    "true",
)


def _classify_outcome(y_true: int, y_pred: int) -> str:
    if y_true == 1 and y_pred == 1:
        return "TP"
    if y_true == 0 and y_pred == 0:
        return "TN"
    if y_true == 0 and y_pred == 1:
        return "FP"
    return "FN"


def generate_validation_predictions(
    project_root: Path,
    model_dir: Path | None = None,
) -> tuple[pd.DataFrame, Any, dict[str, Any]]:
    """Run frozen model inference on validation_clean.csv and return enriched DataFrame."""
    resolved_model_dir = model_dir or (project_root / DEFAULT_MODEL_DIR)
    pipeline, metadata = load_binary_model(resolved_model_dir)

    valid_path = project_root / "data" / "processed" / "validation_clean.csv"
    df = pd.read_csv(
        valid_path,
        dtype={"statement": str, "label": str, "binary_label": str},
        keep_default_na=False,
    )

    statements = df["statement"].tolist()
    cleaned = pipeline.named_steps["preprocessor"].transform(statements)
    probs = pipeline.predict_proba(statements)
    preds = pipeline.predict(statements).astype(int)
    decision_scores = pipeline.decision_function(statements)

    y_true = df["binary_label"].map(LABEL_TO_INT).to_numpy(dtype=int)
    prob_false = probs[:, 0]
    prob_true = probs[:, 1]
    confidence = np.maximum(prob_false, prob_true)
    uncertainty_margin = np.abs(prob_true - 0.5)

    out_df = df[
        [
            "source_row_number",
            "id",
            "label",
            "binary_label",
            "statement",
            "subject",
            "speaker",
            "party_affiliation",
        ]
    ].copy()
    out_df["cleaned_statement"] = cleaned
    out_df["word_count"] = [len(text.split()) for text in cleaned]
    out_df["char_count"] = [len(text) for text in cleaned]
    out_df["y_true"] = y_true
    out_df["y_pred"] = preds
    out_df["predicted_label"] = [INT_TO_LABEL[int(p)] for p in preds]
    out_df["is_correct"] = out_df["y_true"] == out_df["y_pred"]
    out_df["outcome"] = [
        _classify_outcome(int(yt), int(yp)) for yt, yp in zip(y_true, preds)
    ]
    out_df["prob_false"] = prob_false
    out_df["prob_true"] = prob_true
    out_df["confidence"] = confidence
    out_df["uncertainty_margin"] = uncertainty_margin
    out_df["decision_score"] = decision_scores

    return out_df, pipeline, metadata


def summarize_error_outcomes(pred_df: pd.DataFrame, top_k: int = 8) -> dict[str, Any]:
    """Summarize TP/TN/FP/FN counts, lengths, confidence stats, and top error examples."""
    outcome_summary: dict[str, Any] = {}
    for code in ("TN", "FP", "FN", "TP"):
        sub = pred_df[pred_df["outcome"] == code]
        outcome_summary[code] = {
            "count": int(len(sub)),
            "share": float(len(sub) / len(pred_df)) if len(pred_df) else 0.0,
            "mean_confidence": float(sub["confidence"].mean()) if len(sub) else 0.0,
            "median_confidence": float(sub["confidence"].median()) if len(sub) else 0.0,
            "mean_word_count": float(sub["word_count"].mean()) if len(sub) else 0.0,
            "median_word_count": float(sub["word_count"].median()) if len(sub) else 0.0,
        }

    def _sample_records(frame: pd.DataFrame, ascending: bool = False) -> list[dict[str, Any]]:
        ordered = frame.sort_values("confidence", ascending=ascending).head(top_k)
        return [
            {
                "id": str(row["id"]),
                "original_label": str(row["label"]),
                "actual_binary": str(row["binary_label"]),
                "predicted_binary": str(row["predicted_label"]),
                "confidence": round(float(row["confidence"]), 4),
                "prob_true": round(float(row["prob_true"]), 4),
                "word_count": int(row["word_count"]),
                "statement": str(row["statement"]),
            }
            for _, row in ordered.iterrows()
        ]

    return {
        "total_validation_samples": int(len(pred_df)),
        "overall_accuracy": float(pred_df["is_correct"].mean()),
        "outcome_summary": outcome_summary,
        "top_confident_false_positives": _sample_records(pred_df[pred_df["outcome"] == "FP"]),
        "top_confident_false_negatives": _sample_records(pred_df[pred_df["outcome"] == "FN"]),
        "top_confident_correct": _sample_records(pred_df[pred_df["is_correct"]]),
        "lowest_confidence_examples": _sample_records(pred_df, ascending=True),
    }


def analyze_six_class_performance(pred_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Evaluate binary classifier accuracy and error patterns across original 6 LIAR labels."""
    rows: list[dict[str, Any]] = []
    for orig_label in SIX_CLASS_ORDER:
        sub = pred_df[pred_df["label"] == orig_label]
        if len(sub) == 0:
            continue
        mapped_target = str(sub["binary_label"].iloc[0])
        acc = float(sub["is_correct"].mean())
        rows.append(
            {
                "original_label": orig_label,
                "mapped_binary_label": mapped_target,
                "count": int(len(sub)),
                "correct_count": int(sub["is_correct"].sum()),
                "error_count": int((~sub["is_correct"]).sum()),
                "accuracy": acc,
                "error_rate": float(1.0 - acc),
                "predicted_true_rate": float((sub["y_pred"] == 1).mean()),
                "mean_prob_true": float(sub["prob_true"].mean()),
                "mean_confidence": float(sub["confidence"].mean()),
            }
        )
    return rows


def compute_confidence_bins(pred_df: pd.DataFrame) -> dict[str, Any]:
    """Compute binned confidence statistics, high-confidence errors, and ECE."""
    edges = [0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 1.0001]
    labels = ["0.50-0.55", "0.55-0.60", "0.60-0.65", "0.65-0.70", "0.70-0.80", "0.80-1.00"]

    bins_summary: list[dict[str, Any]] = []
    ece = 0.0
    total = len(pred_df)

    for idx, label in enumerate(labels):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (pred_df["confidence"] >= lo) & (pred_df["confidence"] < hi)
        sub = pred_df[mask]
        n = int(len(sub))
        if n > 0:
            acc = float(sub["is_correct"].mean())
            mean_conf = float(sub["confidence"].mean())
            ece += (n / total) * abs(acc - mean_conf)
        else:
            acc = None
            mean_conf = None
        bins_summary.append(
            {
                "bin": label,
                "count": n,
                "share": float(n / total) if total else 0.0,
                "mean_confidence": mean_conf,
                "accuracy": acc,
                "error_count": int((~sub["is_correct"]).sum()) if n > 0 else 0,
            }
        )

    high_conf_mask = pred_df["confidence"] >= 0.70
    low_conf_mask = pred_df["confidence"] < 0.55
    high_conf_df = pred_df[high_conf_mask]
    low_conf_df = pred_df[low_conf_mask]
    high_conf_errors = high_conf_df[~high_conf_df["is_correct"]]

    return {
        "confidence_summary": {
            "mean": float(pred_df["confidence"].mean()),
            "median": float(pred_df["confidence"].median()),
            "std": float(pred_df["confidence"].std()),
            "min": float(pred_df["confidence"].min()),
            "max": float(pred_df["confidence"].max()),
            "mean_correct": float(pred_df.loc[pred_df["is_correct"], "confidence"].mean()),
            "mean_incorrect": float(pred_df.loc[~pred_df["is_correct"], "confidence"].mean()),
            "ece_confidence": float(ece),
        },
        "bins": bins_summary,
        "high_confidence_ge_0_70": {
            "count": int(len(high_conf_df)),
            "share": float(len(high_conf_df) / total) if total else 0.0,
            "accuracy": float(high_conf_df["is_correct"].mean()) if len(high_conf_df) else None,
            "incorrect_count": int(len(high_conf_errors)),
        },
        "low_confidence_lt_0_55": {
            "count": int(len(low_conf_df)),
            "share": float(len(low_conf_df) / total) if total else 0.0,
            "accuracy": float(low_conf_df["is_correct"].mean()) if len(low_conf_df) else None,
        },
    }


def evaluate_abstention_policy(
    pred_df: pd.DataFrame,
    thresholds: tuple[float, ...] = (0.50, 0.52, 0.55, 0.58, 0.60, 0.65, 0.70),
) -> list[dict[str, Any]]:
    """Explore selective abstention (abstain when confidence < threshold) on validation data."""
    total = len(pred_df)
    results: list[dict[str, Any]] = []
    for tau in thresholds:
        covered = pred_df[pred_df["confidence"] >= tau]
        abstained = pred_df[pred_df["confidence"] < tau]
        n_cov = int(len(covered))
        n_abs = int(len(abstained))
        cov_acc = float(covered["is_correct"].mean()) if n_cov > 0 else None
        abs_acc = float(abstained["is_correct"].mean()) if n_abs > 0 else None

        # Macro F1 on covered subset
        if n_cov > 0:
            f1s: list[float] = []
            for cls in (0, 1):
                tp = int(((covered["y_true"] == cls) & (covered["y_pred"] == cls)).sum())
                fp = int(((covered["y_true"] != cls) & (covered["y_pred"] == cls)).sum())
                fn = int(((covered["y_true"] == cls) & (covered["y_pred"] != cls)).sum())
                denom = 2 * tp + fp + fn
                f1s.append((2 * tp / denom) if denom > 0 else 0.0)
            cov_macro_f1 = float(sum(f1s) / 2.0)
        else:
            cov_macro_f1 = None

        results.append(
            {
                "confidence_threshold": float(tau),
                "covered_count": n_cov,
                "abstained_count": n_abs,
                "coverage": float(n_cov / total) if total else 0.0,
                "abstention_rate": float(n_abs / total) if total else 0.0,
                "covered_accuracy": cov_acc,
                "covered_macro_f1": cov_macro_f1,
                "abstained_accuracy": abs_acc,
            }
        )
    return results


def analyze_robustness(
    pipeline: Any,
    pred_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate robustness across validation length buckets and controlled input probes."""
    length_buckets = [
        ("<= 7 words", 0, 7),
        ("8-15 words", 8, 15),
        ("16-25 words", 16, 25),
        ("> 25 words", 26, 10000),
    ]
    bucket_results: list[dict[str, Any]] = []
    for label, lo, hi in length_buckets:
        sub = pred_df[(pred_df["word_count"] >= lo) & (pred_df["word_count"] <= hi)]
        bucket_results.append(
            {
                "bucket": label,
                "count": int(len(sub)),
                "accuracy": float(sub["is_correct"].mean()) if len(sub) else None,
                "mean_confidence": float(sub["confidence"].mean()) if len(sub) else None,
                "predicted_true_rate": float((sub["y_pred"] == 1).mean()) if len(sub) else None,
            }
        )

    def _probe(text: Any) -> dict[str, Any]:
        prob = pipeline.predict_proba([text])[0]
        pred_int = int(pipeline.predict([text])[0])
        cleaned = pipeline.named_steps["preprocessor"].transform([text])[0]
        return {
            "input": repr(text),
            "cleaned": cleaned,
            "predicted_label": INT_TO_LABEL[pred_int],
            "prob_true": round(float(prob[1]), 4),
            "confidence": round(float(max(prob[0], prob[1])), 4),
        }

    # 1. Empty / missing / whitespace probes
    empty_probes = [_probe(x) for x in ("", None, float("nan"), "   \t\n  ")]

    # 2. Unicode & whitespace invariance probes on real validation statements
    sample_stmts = pred_df["statement"].head(25).tolist()
    unicode_max_diff = 0.0
    whitespace_max_diff = 0.0
    punct_flips = 0
    punct_max_diff = 0.0

    for stmt in sample_stmts:
        p_orig = float(pipeline.predict_proba([stmt])[0][1])

        # Unicode variant (smart quotes, em-dash, NBSP)
        u_variant = (
            stmt.replace('"', "\u201c")
            .replace("'", "\u2019")
            .replace("-", "\u2014")
            .replace(" ", "\u00a0")
        )
        p_u = float(pipeline.predict_proba([u_variant])[0][1])
        unicode_max_diff = max(unicode_max_diff, abs(p_orig - p_u))

        # Whitespace variant
        ws_variant = "  \t " + "   \n ".join(stmt.split()) + "  \r\n"
        p_ws = float(pipeline.predict_proba([ws_variant])[0][1])
        whitespace_max_diff = max(whitespace_max_diff, abs(p_orig - p_ws))

        # Trailing punctuation perturbation
        stripped_punct = stmt.rstrip(".,!?;:") + "!!!"
        p_punct = float(pipeline.predict_proba([stripped_punct])[0][1])
        punct_max_diff = max(punct_max_diff, abs(p_orig - p_punct))
        if (p_orig >= 0.5) != (p_punct >= 0.5):
            punct_flips += 1

    # 3. Negation pair probes
    negation_pairs = [
        (
            "Unemployment fell in every state last year.",
            "Unemployment did not fall in every state last year.",
        ),
        (
            "The state budget increased school funding by 10 percent.",
            "The state budget never increased school funding by 10 percent.",
        ),
        (
            "Federal spending dropped after the reform passed.",
            "Federal spending did not drop after the reform passed.",
        ),
        (
            "The senator voted for the tax cut bill.",
            "The senator did not vote for the tax cut bill.",
        ),
    ]
    negation_results: list[dict[str, Any]] = []
    for pos_s, neg_s in negation_pairs:
        p_pos = _probe(pos_s)
        p_neg = _probe(neg_s)
        negation_results.append(
            {
                "affirmative": p_pos,
                "negated": p_neg,
                "prob_true_delta": round(p_neg["prob_true"] - p_pos["prob_true"], 4),
                "label_changed": p_pos["predicted_label"] != p_neg["predicted_label"],
            }
        )

    # 4. Very short claim probes
    short_probes = [
        _probe("On abortion"),
        _probe("On health care."),
        _probe("True."),
        _probe("Jobs increased."),
    ]

    return {
        "validation_length_buckets": bucket_results,
        "empty_and_missing_probes": empty_probes,
        "invariance_checks_25_validation_samples": {
            "unicode_max_prob_diff": float(unicode_max_diff),
            "whitespace_max_prob_diff": float(whitespace_max_diff),
            "punctuation_max_prob_diff": float(punct_max_diff),
            "punctuation_label_flips": int(punct_flips),
        },
        "negation_pair_probes": negation_results,
        "very_short_claim_probes": short_probes,
    }


def extract_top_lexical_features(
    pipeline: Any,
    project_root: Path,
    top_n: int = 20,
) -> dict[str, Any]:
    """Inspect Logistic Regression coefficients and training document frequencies."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]

    # Compute training document frequency for context
    train_path = project_root / "data" / "processed" / "train_clean.csv"
    train_df = pd.read_csv(
        train_path,
        dtype={"statement": str},
        usecols=["statement"],
        keep_default_na=False,
    )
    cleaned_train = preprocessor.transform(train_df["statement"].tolist())
    X_train_bin = vectorizer.transform(cleaned_train)
    doc_freq = np.asarray((X_train_bin > 0).sum(axis=0)).ravel()

    sorted_idx = np.argsort(coefs)
    neg_indices = sorted_idx[:top_n]
    pos_indices = sorted_idx[-top_n:][::-1]

    def _build_rows(indices: np.ndarray) -> list[dict[str, Any]]:
        return [
            {
                "term": str(feature_names[i]),
                "coefficient": round(float(coefs[i]), 4),
                "train_doc_freq": int(doc_freq[i]),
            }
            for i in indices
        ]

    # Inspect potentially misleading lexical patterns (e.g., speaker/framing/numbers/dates)
    top_pos = _build_rows(pos_indices)
    top_neg = _build_rows(neg_indices)

    return {
        "intercept": round(float(classifier.intercept_[0]), 4),
        "total_features": int(len(feature_names)),
        "top_positive_true_features": top_pos,
        "top_negative_false_features": top_neg,
    }


def run_phase1_5_analysis(project_root: Path | None = None) -> dict[str, Any]:
    """Run complete Phase 1.5 validation error analysis and save reports + charts."""
    from src.evaluation.visualize_phase1_5 import generate_phase1_5_visualizations

    root = project_root or Path(__file__).resolve().parent.parent
    pred_df, pipeline, metadata = generate_validation_predictions(root)

    reports_dir = root / "data" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pred_csv_path = reports_dir / "validation_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False, lineterminator="\n")

    error_summary = summarize_error_outcomes(pred_df)
    six_class = analyze_six_class_performance(pred_df)
    confidence_stats = compute_confidence_bins(pred_df)
    abstention_curve = evaluate_abstention_policy(pred_df)
    robustness = analyze_robustness(pipeline, pred_df)
    explainability = extract_top_lexical_features(pipeline, root, top_n=20)

    images_dir = root / "images" / "phase1_5"
    chart_paths = generate_phase1_5_visualizations(
        output_dir=images_dir,
        pred_df=pred_df,
        six_class_rows=six_class,
        confidence_bins=confidence_stats["bins"],
        abstention_rows=abstention_curve,
        lexical_features=explainability,
    )

    report_payload: dict[str, Any] = {
        "model_evaluated": metadata.get("selected_model", {}),
        "evaluation_split": "data/processed/validation_clean.csv (1,284 samples)",
        "test_set_untouched_note": (
            "Held-out test_clean.csv was NOT re-evaluated or used for any exploratory "
            "or abstention threshold experiments in Phase 1.5."
        ),
        "error_analysis": error_summary,
        "six_class_breakdown": six_class,
        "confidence_analysis": confidence_stats,
        "abstention_policy_validation": abstention_curve,
        "robustness_analysis": robustness,
        "explainability_lexical_features": explainability,
        "visualizations": [
            str(Path(p).relative_to(root)).replace("\\", "/") for p in chart_paths
        ],
    }

    report_json_path = reports_dir / "phase1_5_error_analysis.json"
    report_json_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return report_payload
