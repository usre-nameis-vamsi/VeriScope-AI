"""Repository encapsulating SQLAlchemy queries for analysis history and feedback."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.db.models import AnalysisFeedback, AnalysisHistory
from src.inference.schemas import PredictionResponse


class AnalysisRepository:
    """Data-access layer for analysis_history and analysis_feedback tables."""

    @staticmethod
    def save_analysis(
        session: Session,
        statement: str,
        prediction_result: PredictionResponse,
        user_id: uuid.UUID | None = None,
        *,
        analysis_type: str | None = None,
        batch_id: uuid.UUID | None = None,
        batch_index: int | None = None,
    ) -> AnalysisHistory:
        """Persist a classified or abstained prediction record."""
        if prediction_result.status == "invalid_input" or prediction_result.prediction is None:
            raise ValueError("Invalid inputs cannot be persisted as analysis records.")
        if prediction_result.probabilities is None or prediction_result.confidence is None:
            raise ValueError("Prediction probabilities and confidence are required for persistence.")

        explanation_payload: dict[str, Any] | None = (
            prediction_result.explanation.model_dump()
            if prediction_result.explanation.available
            else None
        )

        record = AnalysisHistory(
            user_id=user_id,
            analysis_type=analysis_type,
            batch_id=batch_id,
            batch_index=batch_index,
            statement=statement,
            prediction=prediction_result.prediction,
            true_probability=prediction_result.probabilities.TRUE,
            false_probability=prediction_result.probabilities.FALSE,
            confidence=prediction_result.confidence,
            abstained=prediction_result.abstained,
            abstention_reason=prediction_result.abstention_reason,
            model_version=prediction_result.model_version,
            explanation=explanation_payload,
        )
        session.add(record)
        session.flush()
        session.refresh(record)
        return record

    @staticmethod
    def get_analysis_by_id(
        session: Session,
        analysis_id: uuid.UUID,
        user_id: uuid.UUID | None = None,
    ) -> AnalysisHistory | None:
        """Fetch a single analysis record scoped to owner `user_id` when supplied."""
        filters = [AnalysisHistory.id == analysis_id]
        if user_id is not None:
            filters.append(AnalysisHistory.user_id == user_id)
        stmt = (
            select(AnalysisHistory)
            .options(selectinload(AnalysisHistory.feedback_items))
            .where(*filters)
        )
        return session.scalars(stmt).first()

    @staticmethod
    def list_analyses(
        session: Session,
        limit: int = 20,
        offset: int = 0,
        prediction: str | None = None,
        user_id: uuid.UUID | None = None,
        analysis_type: str | None = None,
        search: str | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
    ) -> tuple[list[AnalysisHistory], int]:
        """Return paginated analysis records (newest first) scoped to owner `user_id`."""
        base_filter = []
        if user_id is not None:
            base_filter.append(AnalysisHistory.user_id == user_id)
        if prediction is not None:
            normalized_pred = prediction.strip().upper()
            base_filter.append(func.upper(func.trim(AnalysisHistory.prediction)) == normalized_pred)
        if analysis_type is not None and analysis_type.strip():
            norm_type = analysis_type.strip().lower()
            if norm_type == "legacy":
                base_filter.append(AnalysisHistory.analysis_type.is_(None))
            else:
                base_filter.append(AnalysisHistory.analysis_type == norm_type)
        if search is not None and search.strip():
            base_filter.append(AnalysisHistory.statement.ilike(f"%{search.strip()}%"))
        if date_from is not None:
            base_filter.append(AnalysisHistory.created_at >= date_from)
        if date_to is not None:
            base_filter.append(AnalysisHistory.created_at <= date_to)

        count_stmt = select(func.count()).select_from(AnalysisHistory).where(*base_filter)
        total = int(session.scalar(count_stmt) or 0)

        rows_stmt = (
            select(AnalysisHistory)
            .options(selectinload(AnalysisHistory.feedback_items))
            .where(*base_filter)
            .order_by(AnalysisHistory.created_at.desc(), AnalysisHistory.id.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(session.scalars(rows_stmt).all())
        return items, total

    @staticmethod
    def delete_analysis(
        session: Session,
        analysis_id: uuid.UUID,
        user_id: uuid.UUID | None = None,
    ) -> bool:
        """Delete an analysis record (scoped by `user_id` when supplied) and cascade feedback."""
        filters = [AnalysisHistory.id == analysis_id]
        if user_id is not None:
            filters.append(AnalysisHistory.user_id == user_id)
        record = session.scalars(select(AnalysisHistory).where(*filters)).first()
        if record is None:
            return False
        session.delete(record)
        session.flush()
        return True

    @staticmethod
    def save_feedback(
        session: Session,
        analysis_id: uuid.UUID,
        feedback_type: str,
        comment: str | None = None,
        user_id: uuid.UUID | None = None,
    ) -> AnalysisFeedback | None:
        """Attach helpful/not_helpful feedback to an owned analysis record."""
        filters = [AnalysisHistory.id == analysis_id]
        if user_id is not None:
            filters.append(AnalysisHistory.user_id == user_id)
        parent = session.scalars(select(AnalysisHistory).where(*filters)).first()
        if parent is None:
            return None
        cleaned_comment = comment.strip() if isinstance(comment, str) and comment.strip() else None
        feedback = AnalysisFeedback(
            analysis_id=analysis_id,
            feedback_type=feedback_type,
            comment=cleaned_comment,
        )
        session.add(feedback)
        session.flush()
        session.refresh(feedback)
        return feedback

    @staticmethod
    def get_feedback_for_analysis(
        session: Session,
        analysis_id: uuid.UUID,
    ) -> list[AnalysisFeedback]:
        """List all feedback records for a given analysis ID (newest first)."""
        stmt = (
            select(AnalysisFeedback)
            .where(AnalysisFeedback.analysis_id == analysis_id)
            .order_by(AnalysisFeedback.created_at.desc(), AnalysisFeedback.id.desc())
        )
        return list(session.scalars(stmt).all())
