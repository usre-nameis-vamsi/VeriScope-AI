"""Service wrapper managing the single VeriScopePredictor instance and persistence."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Sequence

from sqlalchemy.exc import SQLAlchemyError

from backend.app.core.config import BackendSettings
from backend.app.db.database import DatabaseManager
from backend.app.db.repositories import AnalysisRepository
from backend.app.schemas.model import ModelInfoResponse
from backend.app.schemas.predict import (
    ApiPredictionResponse,
    BatchPredictItem,
    BatchPredictResponse,
)
from src.config import DEFAULT_DISCLAIMER, InferenceConfig
from src.inference import PredictionResponse, VeriScopePredictor

logger = logging.getLogger("veriscope.service")


class InferenceService:
    """Loads VeriScopePredictor once at startup and exposes REST-friendly helpers."""

    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings
        t0 = time.perf_counter()
        inference_cfg = InferenceConfig(
            model_dir=settings.model_dir,
            abstention_threshold=settings.abstention_threshold,
            default_top_n_features=settings.default_top_n_features,
            max_statement_length=settings.max_statement_length,
            disclaimer=DEFAULT_DISCLAIMER,
        )
        self.predictor = VeriScopePredictor(inference_cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Loaded VeriScopePredictor model_version=%s in %.1f ms",
            self.predictor.model_version,
            elapsed_ms,
        )

    @property
    def is_loaded(self) -> bool:
        return self.predictor is not None

    @property
    def model_version(self) -> str:
        return self.predictor.model_version

    @staticmethod
    def _persist_single_result(
        statement: str,
        core_result: PredictionResponse,
        db_manager: DatabaseManager | None,
        user_id: uuid.UUID | None = None,
        *,
        analysis_type: str | None = "ml_single",
        batch_id: uuid.UUID | None = None,
        batch_index: int | None = None,
    ) -> ApiPredictionResponse:
        base_data = core_result.model_dump()
        if core_result.status == "invalid_input":
            return ApiPredictionResponse(
                **base_data,
                analysis_id=None,
                user_id=None,
                analysis_type=analysis_type,
                batch_id=str(batch_id) if batch_id is not None else None,
                batch_index=batch_index,
                persisted=False,
                persistence_error=None,
            )

        if db_manager is None or not db_manager.is_configured:
            return ApiPredictionResponse(
                **base_data,
                analysis_id=None,
                user_id=None,
                analysis_type=analysis_type,
                batch_id=str(batch_id) if batch_id is not None else None,
                batch_index=batch_index,
                persisted=False,
                persistence_error="Database is not configured; prediction was not saved.",
            )

        session = db_manager.get_session()
        try:
            record = AnalysisRepository.save_analysis(
                session,
                statement,
                core_result,
                user_id=user_id,
                analysis_type=analysis_type,
                batch_id=batch_id,
                batch_index=batch_index,
            )
            session.commit()
            return ApiPredictionResponse(
                **base_data,
                analysis_id=str(record.id),
                user_id=str(record.user_id) if record.user_id is not None else None,
                analysis_type=record.analysis_type,
                batch_id=str(record.batch_id) if record.batch_id is not None else None,
                batch_index=record.batch_index,
                persisted=True,
                persistence_error=None,
            )
        except SQLAlchemyError as exc:
            session.rollback()
            logger.warning("Failed to persist prediction (%s)", exc.__class__.__name__)
            return ApiPredictionResponse(
                **base_data,
                analysis_id=None,
                user_id=None,
                analysis_type=analysis_type,
                batch_id=str(batch_id) if batch_id is not None else None,
                batch_index=batch_index,
                persisted=False,
                persistence_error="Database transaction failed; prediction was not saved.",
            )
        finally:
            session.close()

    def predict_single(
        self,
        statement: str,
        include_explanation: bool = True,
        abstention_threshold: float | None = None,
        top_n_features: int | None = None,
        db_manager: DatabaseManager | None = None,
        user_id: uuid.UUID | None = None,
    ) -> ApiPredictionResponse:
        """Classify a single statement via VeriScopePredictor and persist when DB is ready."""
        core_result = self.predictor.predict(
            statement=statement,
            include_explanation=include_explanation,
            abstention_threshold=abstention_threshold,
            top_n_features=top_n_features,
        )
        if user_id is None and not self.settings.persist_anonymous_predictions:
            return ApiPredictionResponse(
                **core_result.model_dump(),
                analysis_id=None,
                user_id=None,
                analysis_type="ml_single",
                batch_id=None,
                batch_index=None,
                persisted=False,
                persistence_error=(
                    None
                    if core_result.status == "invalid_input"
                    else "Anonymous ML predictions are not persisted; sign in to save analysis history."
                ),
            )
        return self._persist_single_result(
            statement,
            core_result,
            db_manager,
            user_id=user_id,
            analysis_type="ml_single",
        )

    def predict_batch(
        self,
        statements: Sequence[Any],
        include_explanation: bool = True,
        abstention_threshold: float | None = None,
        top_n_features: int | None = None,
        db_manager: DatabaseManager | None = None,
        user_id: uuid.UUID | None = None,
    ) -> BatchPredictResponse:
        """Classify every item in a batch and persist valid predictions independently."""
        if len(statements) > self.settings.max_batch_size:
            raise ValueError(
                f"Batch size ({len(statements)}) exceeds limit ({self.settings.max_batch_size})."
            )

        batch_uuid = uuid.uuid4()
        items: list[BatchPredictItem] = []
        classified_count = 0
        abstained_count = 0
        invalid_count = 0
        persisted_count = 0

        for idx, raw_stmt in enumerate(statements):
            core_res = self.predictor.predict(
                statement=raw_stmt,
                include_explanation=include_explanation,
                abstention_threshold=abstention_threshold,
                top_n_features=top_n_features,
            )
            if core_res.status == "classified":
                classified_count += 1
            elif core_res.status == "abstained":
                abstained_count += 1
            else:
                invalid_count += 1

            if user_id is None and not self.settings.persist_anonymous_predictions:
                api_res = ApiPredictionResponse(
                    **core_res.model_dump(),
                    analysis_id=None,
                    user_id=None,
                    analysis_type="ml_batch",
                    batch_id=str(batch_uuid),
                    batch_index=idx,
                    persisted=False,
                    persistence_error=(
                        None
                        if core_res.status == "invalid_input"
                        else "Anonymous batch predictions are not persisted; sign in to save history."
                    ),
                )
            else:
                api_res = self._persist_single_result(
                    statement=raw_stmt if isinstance(raw_stmt, str) else "",
                    core_result=core_res,
                    db_manager=db_manager,
                    user_id=user_id,
                    analysis_type="ml_batch",
                    batch_id=batch_uuid,
                    batch_index=idx,
                )
            if api_res.persisted:
                persisted_count += 1
            items.append(BatchPredictItem(index=idx, result=api_res))

        return BatchPredictResponse(
            batch_id=str(batch_uuid),
            total_requested=len(statements),
            classified_count=classified_count,
            abstained_count=abstained_count,
            invalid_count=invalid_count,
            persisted_count=persisted_count,
            model_version=self.predictor.model_version,
            results=items,
            disclaimer=DEFAULT_DISCLAIMER,
        )

    def get_model_info(self) -> ModelInfoResponse:
        """Return sanitized model metadata with clear separation of validation vs. test metrics."""
        meta = self.predictor.metadata
        selected = meta.get("selected_model", {})
        best_lr = meta.get("best_logistic_regression_validation", {})
        best_svm = meta.get("best_linear_svm_validation", {})

        raw_datasets = meta.get("datasets", {})
        dataset_splits = {
            split_name: {
                "n_samples": info.get("n_samples"),
                "class_counts": info.get("class_counts"),
            }
            for split_name, info in raw_datasets.items()
        }

        val_lr_metrics = {
            k: v
            for k, v in best_lr.get("validation_metrics", {}).items()
            if k not in ("classification_report", "classification_report_text")
        }
        val_svm_metrics = {
            k: v
            for k, v in best_svm.get("validation_metrics", {}).items()
            if k not in ("classification_report", "classification_report_text")
        }
        frozen_test = {
            k: v
            for k, v in meta.get("test_evaluation", {}).items()
            if k not in ("classification_report", "classification_report_text")
        }
        frozen_test["evaluation_note"] = (
            "Evaluated once on held-out test_clean.csv (n=1,283) after validation selection; "
            "never used for hyperparameter tuning."
        )

        readiness = dict(meta.get("readiness_status", {}))
        production_validated = bool(readiness.get("production_validated", False))

        return ModelInfoResponse(
            model_name=str(selected.get("name", "logreg_c0.5_balanced_sub")),
            model_version=self.predictor.model_version,
            algorithm=str(selected.get("algorithm", "LogisticRegression")),
            dataset_name="LIAR (ACL 2017, Reconstructed Clean Splits)",
            dataset_splits=dataset_splits,
            binary_classification_mapping=meta.get("binary_label_mapping", {}),
            tfidf_configuration=meta.get("tfidf_config", {}),
            validation_metrics={
                "selection_split": "validation_clean.csv (n=1,284)",
                "selected_logistic_regression": {
                    "name": best_lr.get("name"),
                    "hyperparameters": selected.get("hyperparameters", {}),
                    "metrics": val_lr_metrics,
                },
                "comparison_linear_svm": {
                    "name": best_svm.get("name"),
                    "C": best_svm.get("C"),
                    "class_weight": best_svm.get("class_weight"),
                    "metrics": val_svm_metrics,
                },
            },
            frozen_test_metrics=frozen_test,
            known_limitations=list(meta.get("known_limitations", [])),
            production_validated=production_validated,
            readiness_status=readiness,
            disclaimer=DEFAULT_DISCLAIMER,
        )
