"""CLI demonstration for local Logistic Regression + TF-IDF prediction explanations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.local_explainer import LocalExplainer
from src.models.pipeline import DEFAULT_MODEL_DIR


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explain an individual statement prediction using the frozen VeriScope baseline."
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Claim or statement text to classify and explain.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=8,
        help="Maximum number of supporting and opposing features to display (default: 8).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_MODEL_DIR,
        help="Directory containing frozen model.joblib and metadata.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output instead of formatted text.",
    )
    return parser.parse_args(argv)


def format_explanation_text(exp_dict: dict[str, object]) -> str:
    lines = [
        "=" * 72,
        "VERISCOPE AI — LOCAL LINGUISTIC EXPLANATION (NOT FACTUAL VERIFICATION)",
        "=" * 72,
        f"Input Statement   : {exp_dict['statement']}",
        f"Cleaned Statement : {exp_dict['cleaned_statement']}",
        f"Model             : {exp_dict['model_name']}",
        f"Prediction        : {exp_dict['predicted_label']}",
        f"P(TRUE)           : {exp_dict['prob_true']:.4f}",
        f"P(FALSE)          : {exp_dict['prob_false']:.4f}",
        f"Confidence        : {exp_dict['confidence']:.4f}",
        (
            f"Decision Score    : {exp_dict['model_decision_score']:+.6f} "
            f"(intercept {exp_dict['intercept']:+.4f} + sum {exp_dict['feature_contributions_sum']:+.6f}, "
            f"err={exp_dict['reconstruction_error']:.2e})"
        ),
        "",
        "Top Supporting Features (pushing toward TRUE):",
    ]
    pos = exp_dict["positive_contributions"]
    if pos:
        for item in pos:
            lines.append(
                f"  + {item['term']:<24s} contrib={item['contribution']:+.4f} "
                f"(tfidf={item['tfidf_weight']:.4f}, coef={item['coefficient']:+.4f})"
            )
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("Top Opposing Features (pushing toward FALSE):")
    neg = exp_dict["negative_contributions"]
    if neg:
        for item in neg:
            lines.append(
                f"  - {item['term']:<24s} contrib={item['contribution']:+.4f} "
                f"(tfidf={item['tfidf_weight']:.4f}, coef={item['coefficient']:+.4f})"
            )
    else:
        lines.append("  (none)")

    lines.extend(
        [
            "",
            f"Explanation : {exp_dict['summary_explanation']}",
            f"Limitation  : {exp_dict['limitation_notice']}",
            "=" * 72,
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    explainer = LocalExplainer.from_model_dir(args.model_dir)
    explanation = explainer.explain(args.text, top_n=args.top_n).to_dict()
    if args.json:
        print(json.dumps(explanation, indent=2, ensure_ascii=False))
    else:
        print(format_explanation_text(explanation))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
