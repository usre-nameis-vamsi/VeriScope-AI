"""Mathematically exact local explanations for the TF-IDF + Logistic Regression baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.pipeline import Pipeline

from src.models.pipeline import DEFAULT_MODEL_DIR, INT_TO_LABEL, load_binary_model

# Keep negation terms out of the stop-word filter so coverage reflects polarity cues.
_MEANINGFUL_STOP_WORDS: frozenset[str] = frozenset(ENGLISH_STOP_WORDS) - {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "nothing",
    "nowhere",
    "none",
    "cannot",
    "cant",
    "without",
}

LIMITATION_NOTICE = (
    "Model-based linguistic explanation only: feature contributions show which TF-IDF "
    "words and bigrams shifted the Logistic Regression log-odds score based on patterns "
    "in the 2007-2016 LIAR dataset. They do NOT verify factual truth or consult external evidence."
)


@dataclass(frozen=True)
class VocabularyCoverage:
    """Read-only inspection of input token coverage inside the frozen TF-IDF vocabulary."""

    total_tokens: int
    meaningful_tokens: int
    in_vocabulary_tokens: int
    oov_terms: list[str]
    oov_count: int
    coverage_ratio: float
    is_low_coverage: bool
    coverage_level: str  # "high" | "limited" | "low"
    notice: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureContribution:
    """Single active TF-IDF feature contribution to a local prediction."""

    term: str
    tfidf_weight: float
    coefficient: float
    contribution: float
    direction: str  # "TRUE" or "FALSE"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LocalExplanation:
    """Structured local explanation for an individual statement prediction."""

    statement: str
    cleaned_statement: str
    predicted_label: str
    predicted_binary_int: int
    prob_true: float
    prob_false: float
    confidence: float
    intercept: float
    feature_contributions_sum: float
    reconstructed_decision_score: float
    model_decision_score: float
    reconstruction_error: float
    active_feature_count: int
    low_influence_feature_count: int
    is_empty_or_oov: bool
    positive_contributions: list[FeatureContribution]
    negative_contributions: list[FeatureContribution]
    low_influence_features: list[FeatureContribution]
    summary_explanation: str
    limitation_notice: str
    model_name: str
    vocabulary_coverage: VocabularyCoverage | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["positive_contributions"] = [c.to_dict() for c in self.positive_contributions]
        data["negative_contributions"] = [c.to_dict() for c in self.negative_contributions]
        data["low_influence_features"] = [c.to_dict() for c in self.low_influence_features]
        if self.vocabulary_coverage is not None:
            data["vocabulary_coverage"] = self.vocabulary_coverage.to_dict()
        return data


class LocalExplainer:
    """Compute exact additive log-odds feature contributions for TF-IDF + LogisticRegression."""

    def __init__(
        self,
        pipeline: Pipeline,
        metadata: dict[str, Any] | None = None,
        zero_tol: float = 1e-12,
        low_influence_threshold: float = 0.05,
    ) -> None:
        for step in ("preprocessor", "tfidf", "classifier"):
            if step not in pipeline.named_steps:
                raise ValueError(f"Expected pipeline step {step!r} in saved model.")

        classifier = pipeline.named_steps["classifier"]
        if not hasattr(classifier, "coef_") or not hasattr(classifier, "intercept_"):
            raise ValueError("Classifier must expose linear coef_ and intercept_ attributes.")

        self.pipeline = pipeline
        self.metadata = metadata or {}
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.vectorizer = pipeline.named_steps["tfidf"]
        self.classifier = classifier
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.vocabulary = self.vectorizer.vocabulary_
        self.tokenizer = self.vectorizer.build_tokenizer()
        self.coef = np.asarray(self.classifier.coef_[0], dtype=float)
        self.intercept = float(self.classifier.intercept_[0])
        self.zero_tol = float(zero_tol)
        self.low_influence_threshold = float(low_influence_threshold)
        self.model_name = self.metadata.get("selected_model", {}).get(
            "name", type(classifier).__name__
        )

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path | None = None,
        zero_tol: float = 1e-12,
        low_influence_threshold: float = 0.05,
    ) -> "LocalExplainer":
        """Load the frozen saved pipeline and metadata without modifying them."""
        resolved_dir = model_dir or DEFAULT_MODEL_DIR
        pipeline, metadata = load_binary_model(resolved_dir)
        return cls(
            pipeline=pipeline,
            metadata=metadata,
            zero_tol=zero_tol,
            low_influence_threshold=low_influence_threshold,
        )

    def global_top_features(self, top_n: int = 10) -> dict[str, list[dict[str, Any]]]:
        """Return top global positive and negative Logistic Regression coefficients."""
        if top_n < 1:
            raise ValueError("top_n must be >= 1")
        order = np.argsort(self.coef)
        neg_idx = order[:top_n]
        pos_idx = order[-top_n:][::-1]
        return {
            "positive": [
                {"term": str(self.feature_names[i]), "coefficient": float(self.coef[i])}
                for i in pos_idx
            ],
            "negative": [
                {"term": str(self.feature_names[i]), "coefficient": float(self.coef[i])}
                for i in neg_idx
            ],
        }

    def explain(self, statement: object, top_n: int = 8) -> LocalExplanation:
        """Produce a deterministic local explanation for a single input statement."""
        if top_n < 1:
            raise ValueError("top_n must be >= 1")

        raw_str = "" if statement is None else str(statement)
        if isinstance(statement, float) and np.isnan(statement):
            raw_str = ""

        cleaned = self.preprocessor.transform([statement])[0]
        vec = self.vectorizer.transform([cleaned])
        probs = self.pipeline.predict_proba([statement])[0]
        pred_int = int(self.pipeline.predict([statement])[0])
        model_score = float(self.pipeline.decision_function([statement])[0])

        indices = vec.indices
        weights = vec.data
        raw_contribs = weights * self.coef[indices]

        all_active: list[FeatureContribution] = []
        low_influence: list[FeatureContribution] = []

        for idx, tfidf_w, contrib_val in zip(indices, weights, raw_contribs):
            c_val = float(contrib_val)
            w_val = float(tfidf_w)
            if abs(w_val) <= self.zero_tol or abs(c_val) <= self.zero_tol:
                continue
            item = FeatureContribution(
                term=str(self.feature_names[int(idx)]),
                tfidf_weight=w_val,
                coefficient=float(self.coef[int(idx)]),
                contribution=c_val,
                direction="TRUE" if c_val > 0.0 else "FALSE",
            )
            all_active.append(item)
            if abs(c_val) < self.low_influence_threshold:
                low_influence.append(item)

        positive = sorted(
            (c for c in all_active if c.contribution > 0.0),
            key=lambda c: (-c.contribution, c.term),
        )[:top_n]
        negative = sorted(
            (c for c in all_active if c.contribution < 0.0),
            key=lambda c: (c.contribution, c.term),
        )[:top_n]
        low_influence_sorted = sorted(
            low_influence, key=lambda c: (abs(c.contribution), c.term)
        )

        contrib_sum = float(np.sum(raw_contribs)) if len(raw_contribs) else 0.0
        reconstructed_score = float(self.intercept + contrib_sum)
        reconstruction_error = float(abs(reconstructed_score - model_score))

        prob_false = float(probs[0])
        prob_true = float(probs[1])
        confidence = float(max(prob_false, prob_true))
        pred_label = INT_TO_LABEL[pred_int]
        is_empty_or_oov = len(all_active) == 0
        vocab_coverage = self.compute_vocabulary_coverage(cleaned)

        summary = self._build_summary(
            pred_label=pred_label,
            confidence=confidence,
            is_empty_or_oov=is_empty_or_oov,
            cleaned=cleaned,
            positive=positive,
            negative=negative,
            low_count=len(low_influence_sorted),
            total_active=len(all_active),
        )

        return LocalExplanation(
            statement=raw_str,
            cleaned_statement=cleaned,
            predicted_label=pred_label,
            predicted_binary_int=pred_int,
            prob_true=prob_true,
            prob_false=prob_false,
            confidence=confidence,
            intercept=self.intercept,
            feature_contributions_sum=contrib_sum,
            reconstructed_decision_score=reconstructed_score,
            model_decision_score=model_score,
            reconstruction_error=reconstruction_error,
            active_feature_count=len(all_active),
            low_influence_feature_count=len(low_influence_sorted),
            is_empty_or_oov=is_empty_or_oov,
            positive_contributions=positive,
            negative_contributions=negative,
            low_influence_features=low_influence_sorted,
            summary_explanation=summary,
            limitation_notice=LIMITATION_NOTICE,
            model_name=self.model_name,
            vocabulary_coverage=vocab_coverage,
        )

    def compute_vocabulary_coverage(self, cleaned_statement: str) -> VocabularyCoverage:
        """Inspect frozen TF-IDF vocabulary coverage for normalized statement tokens."""
        text_for_tokens = cleaned_statement.replace("<url>", " ").strip()
        raw_tokens = self.tokenizer(text_for_tokens) if text_for_tokens else []
        unique_tokens = list(dict.fromkeys(raw_tokens))
        meaningful = [t for t in unique_tokens if t not in _MEANINGFUL_STOP_WORDS]
        if not meaningful:
            meaningful = unique_tokens

        in_vocab = [t for t in meaningful if t in self.vocabulary]
        oov_all = [t for t in meaningful if t not in self.vocabulary]

        if not meaningful:
            return VocabularyCoverage(
                total_tokens=len(unique_tokens),
                meaningful_tokens=0,
                in_vocabulary_tokens=0,
                oov_terms=[],
                oov_count=0,
                coverage_ratio=0.0,
                is_low_coverage=True,
                coverage_level="low",
                notice=(
                    "No recognizable alphanumeric terms were found after text normalization."
                ),
            )

        ratio = round(len(in_vocab) / len(meaningful), 4)
        oov_count = len(oov_all)
        is_low = ratio < 0.80 or oov_count >= 3
        if ratio < 0.60:
            level = "low"
        elif is_low:
            level = "limited"
        else:
            level = "high"

        if is_low:
            notice = (
                f"{len(in_vocab)} of {len(meaningful)} meaningful terms ({ratio:.0%}) appear in "
                "the frozen LIAR vocabulary. Unrecognized terms reduce what the text classifier "
                "can evaluate; not every out-of-vocabulary word is critical, and unseen terms are "
                "NOT evidence that a statement is false or true."
            )
        elif oov_count > 0:
            notice = (
                f"{len(in_vocab)} of {len(meaningful)} meaningful terms ({ratio:.0%}) appear in "
                "the frozen LIAR vocabulary. Minor out-of-vocabulary terms do not establish truth "
                "or falsehood."
            )
        else:
            notice = (
                f"All {len(meaningful)} meaningful terms (100%) appear in the frozen LIAR "
                "vocabulary. Word familiarity reflects LIAR training overlap, not factual verification."
            )

        return VocabularyCoverage(
            total_tokens=len(unique_tokens),
            meaningful_tokens=len(meaningful),
            in_vocabulary_tokens=len(in_vocab),
            oov_terms=oov_all[:25],
            oov_count=oov_count,
            coverage_ratio=ratio,
            is_low_coverage=is_low,
            coverage_level=level,
            notice=notice,
        )

    def _build_summary(
        self,
        pred_label: str,
        confidence: float,
        is_empty_or_oov: bool,
        cleaned: str,
        positive: list[FeatureContribution],
        negative: list[FeatureContribution],
        low_count: int,
        total_active: int,
    ) -> str:
        if is_empty_or_oov:
            reason = (
                "The input is empty after preprocessing"
                if not cleaned
                else "None of the tokens matched the fitted TF-IDF vocabulary"
            )
            return (
                f"{reason}. With zero active features, the model relies solely on its "
                f"intercept ({self.intercept:+.4f}), predicting {pred_label} "
                f"({confidence:.1%} model confidence)."
            )

        pos_terms = ", ".join(f"'{c.term}' ({c.contribution:+.3f})" for c in positive[:3])
        neg_terms = ", ".join(f"'{c.term}' ({c.contribution:+.3f})" for c in negative[:3])

        parts = [
            f"Model predicted {pred_label} ({confidence:.1%} confidence) across "
            f"{total_active} matched TF-IDF feature(s) (intercept {self.intercept:+.4f})."
        ]
        if pos_terms:
            parts.append(f"Top features pushing toward TRUE: {pos_terms}.")
        else:
            parts.append("No active features pushed the score toward TRUE.")
        if neg_terms:
            parts.append(f"Top features pushing toward FALSE: {neg_terms}.")
        else:
            parts.append("No active features pushed the score toward FALSE.")
        if low_count > 0:
            parts.append(
                f"{low_count} additional matched feature(s) had minimal influence "
                f"(|contribution| < {self.low_influence_threshold:.2f})."
            )
        return " ".join(parts)


def explain_statement(
    statement: object,
    model_dir: Path | None = None,
    top_n: int = 8,
) -> dict[str, Any]:
    """Convenience function returning a JSON-serializable explanation dict."""
    explainer = LocalExplainer.from_model_dir(model_dir=model_dir)
    return explainer.explain(statement, top_n=top_n).to_dict()
