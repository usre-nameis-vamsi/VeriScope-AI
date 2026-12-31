"""Framework-independent inference service wrapping the frozen Phase 1.4 model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from src.config import DEFAULT_DISCLAIMER, DEFAULT_MODEL_DIR, InferenceConfig
from src.explainability.local_explainer import LocalExplainer
from src.inference.schemas import (
    ExplanationFeatureItem,
    ExplanationPayload,
    PredictionResponse,
    ProbabilityBreakdown,
    ValidationErrorDetail,
    VocabularyCoveragePayload,
)
from src.models.pipeline import INT_TO_LABEL, load_binary_model


class VeriScopePredictor:
    """Loads the frozen TF-IDF + Logistic Regression pipeline once and serves
    validated, JSON-serializable predictions with optional abstention and XAI.
    """

    def __init__(self, config: InferenceConfig | None = None) -> None:
        self.config = config or InferenceConfig()
        model_dir = Path(self.config.model_dir)
        self._pipeline, self._metadata = load_binary_model(model_dir)
        self._model_version: str = str(
            self._metadata.get("model_version")
            or self._metadata.get("selected_model", {}).get("name")
            or "binary-baseline"
        )
        self._disclaimer: str = self.config.disclaimer or DEFAULT_DISCLAIMER

        # Initialize LocalExplainer against the already-loaded pipeline (no second disk load).
        self._explainer: LocalExplainer | None
        try:
            self._explainer = LocalExplainer(
                pipeline=self._pipeline,
                metadata=self._metadata,
                low_influence_threshold=self.config.low_influence_threshold,
            )
            self._explainer_error: str | None = None
        except Exception as exc:  # pragma: no cover - defensive fallback
            self._explainer = None
            self._explainer_error = f"Local explainer unavailable: {exc}"

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path | str | None = None,
        abstention_threshold: float = 0.60,
    ) -> "VeriScopePredictor":
        """Construct a predictor from an explicit model directory."""
        resolved = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        return cls(
            InferenceConfig(
                model_dir=resolved,
                abstention_threshold=abstention_threshold,
            )
        )

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def metadata(self) -> dict[str, Any]:
        """Return a shallow copy of model metadata without exposing sklearn objects."""
        return dict(self._metadata)

    def _validate_statement(self, statement: Any) -> tuple[str | None, ValidationErrorDetail | None]:
        if statement is None:
            return None, ValidationErrorDetail(
                code="MISSING_INPUT",
                message="Statement is required and cannot be None.",
            )
        if isinstance(statement, float) and math.isnan(statement):
            return None, ValidationErrorDetail(
                code="MISSING_INPUT",
                message="Statement cannot be NaN.",
            )
        if not isinstance(statement, str):
            return None, ValidationErrorDetail(
                code="INVALID_TYPE",
                message=f"Statement must be a string, got {type(statement).__name__}.",
            )
        stripped = statement.strip()
        if len(stripped) < self.config.min_statement_length:
            return None, ValidationErrorDetail(
                code="EMPTY_INPUT",
                message="Statement cannot be empty or whitespace-only.",
            )
        if len(statement) > self.config.max_statement_length:
            return None, ValidationErrorDetail(
                code="INPUT_TOO_LONG",
                message=(
                    f"Statement length ({len(statement)}) exceeds maximum allowed "
                    f"({self.config.max_statement_length} characters)."
                ),
            )
        return statement, None

    def predict(
        self,
        statement: Any,
        include_explanation: bool = True,
        abstention_threshold: float | None = None,
        top_n_features: int | None = None,
    ) -> PredictionResponse:
        """Validate input, predict probabilities, apply abstention policy, and optionally explain."""
        threshold = (
            self.config.abstention_threshold
            if abstention_threshold is None
            else float(abstention_threshold)
        )
        if not (0.5 <= threshold <= 1.0):
            raise ValueError("abstention_threshold must be between 0.5 and 1.0.")

        top_n = (
            self.config.default_top_n_features
            if top_n_features is None
            else int(top_n_features)
        )
        if top_n < 1:
            raise ValueError("top_n_features must be >= 1.")

        validated_text, err = self._validate_statement(statement)
        if err is not None or validated_text is None:
            return PredictionResponse(
                status="invalid_input",
                prediction=None,
                probabilities=None,
                confidence=None,
                abstained=False,
                abstention_reason=None,
                explanation=ExplanationPayload(
                    available=False,
                    status="unavailable",
                    reason="Input failed validation; no prediction or explanation was generated.",
                ),
                model_version=self._model_version,
                disclaimer=self._disclaimer,
                error=err,
            )

        probs = self._pipeline.predict_proba([validated_text])[0]
        prob_false = float(probs[0])
        prob_true = float(probs[1])
        confidence = float(max(prob_false, prob_true))
        pred_int = int(self._pipeline.predict([validated_text])[0])
        raw_label = INT_TO_LABEL[pred_int]

        abstained = confidence < threshold
        if abstained:
            status: Any = "abstained"
            final_prediction: Any = "UNCERTAIN"
            abstention_reason: str | None = (
                f"Model confidence ({confidence:.4f}) is below the configured abstention "
                f"threshold ({threshold:.4f}); raw lean was {raw_label}."
            )
        else:
            status = "classified"
            final_prediction = raw_label
            abstention_reason = None

        explanation_payload = self._build_explanation_payload(
            validated_text=validated_text,
            include_explanation=include_explanation,
            top_n=top_n,
        )

        return PredictionResponse(
            status=status,
            prediction=final_prediction,
            probabilities=ProbabilityBreakdown(TRUE=prob_true, FALSE=prob_false),
            confidence=confidence,
            abstained=abstained,
            abstention_reason=abstention_reason,
            explanation=explanation_payload,
            model_version=self._model_version,
            disclaimer=self._disclaimer,
            error=None,
        )

    def predict_dict(
        self,
        statement: Any,
        include_explanation: bool = True,
        abstention_threshold: float | None = None,
        top_n_features: int | None = None,
    ) -> dict[str, Any]:
        """Return the prediction response as a JSON-serializable Python dictionary."""
        return self.predict(
            statement=statement,
            include_explanation=include_explanation,
            abstention_threshold=abstention_threshold,
            top_n_features=top_n_features,
        ).model_dump()

    def _build_explanation_payload(
        self,
        validated_text: str,
        include_explanation: bool,
        top_n: int,
    ) -> ExplanationPayload:
        if not include_explanation:
            vocab_cov = None
            if self._explainer is not None:
                cleaned = self._explainer.preprocessor.transform([validated_text])[0]
                vocab_cov = VocabularyCoveragePayload(
                    **self._explainer.compute_vocabulary_coverage(cleaned).to_dict()
                )
            return ExplanationPayload(
                available=False,
                status="omitted",
                reason="Explanation omitted by caller request (include_explanation=False).",
                vocabulary_coverage=vocab_cov,
            )
        if self._explainer is None:
            return ExplanationPayload(
                available=False,
                status="unavailable",
                reason=self._explainer_error or "Local explainer is not available.",
            )

        local_exp = self._explainer.explain(validated_text, top_n=top_n)
        return ExplanationPayload(
            available=True,
            status="included",
            reason=None,
            cleaned_statement=local_exp.cleaned_statement,
            intercept=local_exp.intercept,
            decision_score=local_exp.model_decision_score,
            active_feature_count=local_exp.active_feature_count,
            low_influence_feature_count=local_exp.low_influence_feature_count,
            positive_contributions=[
                ExplanationFeatureItem(**item.to_dict())
                for item in local_exp.positive_contributions
            ],
            negative_contributions=[
                ExplanationFeatureItem(**item.to_dict())
                for item in local_exp.negative_contributions
            ],
            summary=local_exp.summary_explanation,
            limitation_notice=local_exp.limitation_notice,
            vocabulary_coverage=(
                VocabularyCoveragePayload(**local_exp.vocabulary_coverage.to_dict())
                if local_exp.vocabulary_coverage is not None
                else None
            ),
        )
