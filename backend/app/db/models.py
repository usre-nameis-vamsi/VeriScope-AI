"""SQLAlchemy 2.x ORM models for analysis history and user feedback."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    LargeBinary,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    """Registered VeriScope AI user account."""

    __tablename__ = "users"
    __table_args__ = (
        Index("ix_users_email", "email", unique=True),
        Index("ix_users_google_sub", "google_sub", unique=True),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    full_name: Mapped[str] = mapped_column(String(150), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    email: Mapped[str] = mapped_column(String(255), nullable=False)
    hashed_password: Mapped[str | None] = mapped_column(String(255), nullable=True)
    avatar_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    avatar_data: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    avatar_content_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    google_avatar_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    phone_number: Mapped[str | None] = mapped_column(String(32), nullable=True)
    auth_provider: Mapped[str] = mapped_column(
        String(32), nullable=False, default="local", server_default="local"
    )
    google_sub: Mapped[str | None] = mapped_column(String(255), nullable=True)
    email_verified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    token_version: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default="1"
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )

    analyses: Mapped[list["AnalysisHistory"]] = relationship(
        "AnalysisHistory",
        back_populates="user",
        passive_deletes=True,
    )
    fact_check_reports: Mapped[list["FactCheckReport"]] = relationship(
        "FactCheckReport",
        back_populates="user",
        passive_deletes=True,
    )
    support_notes: Mapped[list["SupportNote"]] = relationship(
        "SupportNote",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    @property
    def has_password(self) -> bool:
        return bool(self.hashed_password)


class AnalysisHistory(Base):
    """Persisted claim classification result and optional local explanation."""

    __tablename__ = "analysis_history"
    __table_args__ = (
        CheckConstraint(
            "prediction IN ('TRUE', 'FALSE', 'UNCERTAIN')",
            name="valid_prediction_label",
        ),
        Index("ix_analysis_history_created_at", "created_at"),
        Index("ix_analysis_history_prediction", "prediction"),
        Index("ix_analysis_history_model_version", "model_version"),
        Index("ix_analysis_history_user_id", "user_id"),
        Index("ix_analysis_history_analysis_type", "analysis_type"),
        Index("ix_analysis_history_batch_id", "batch_id"),
        Index("ix_analysis_history_user_created_id", "user_id", "created_at", "id"),
        Index("ix_analysis_history_user_type_created", "user_id", "analysis_type", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    analysis_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    batch_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    batch_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    prediction: Mapped[str] = mapped_column(String(16), nullable=False)
    true_probability: Mapped[float] = mapped_column(Float, nullable=False)
    false_probability: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    abstention_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    explanation: Mapped[dict[str, Any] | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    user: Mapped["User | None"] = relationship(
        "User",
        back_populates="analyses",
    )

    feedback_items: Mapped[list["AnalysisFeedback"]] = relationship(
        "AnalysisFeedback",
        back_populates="analysis",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="AnalysisFeedback.created_at.desc()",
    )


class AnalysisFeedback(Base):
    """User helpfulness feedback attached to an analysis record (no PII)."""

    __tablename__ = "analysis_feedback"
    __table_args__ = (
        CheckConstraint(
            "feedback_type IN ('helpful', 'not_helpful')",
            name="valid_feedback_type",
        ),
        Index("ix_analysis_feedback_analysis_id", "analysis_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("analysis_history.id", ondelete="CASCADE"),
        nullable=False,
    )
    feedback_type: Mapped[str] = mapped_column(String(32), nullable=False)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    analysis: Mapped["AnalysisHistory"] = relationship(
        "AnalysisHistory",
        back_populates="feedback_items",
    )


class FactCheckReport(Base):
    """Persisted Phase 6 external evidence fact-checking investigation report."""

    __tablename__ = "fact_check_reports"
    __table_args__ = (
        CheckConstraint(
            "overall_verdict IN ('SUPPORTED', 'CONTRADICTED', 'MIXED_EVIDENCE', 'INSUFFICIENT_EVIDENCE')",
            name="valid_fact_check_overall_verdict",
        ),
        Index("ix_fact_check_reports_user_id", "user_id"),
        Index("ix_fact_check_reports_created_at", "created_at"),
        Index("ix_fact_check_reports_overall_verdict", "overall_verdict"),
        Index("ix_fact_check_reports_analysis_type", "analysis_type"),
        Index("ix_fact_check_reports_batch_id", "batch_id"),
        Index("ix_fact_check_reports_user_created_id", "user_id", "created_at", "id"),
        Index("ix_fact_check_reports_user_type_created", "user_id", "analysis_type", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    analysis_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    batch_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    batch_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    input_text: Mapped[str] = mapped_column(Text, nullable=False)
    overall_verdict: Mapped[str] = mapped_column(String(32), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    provider_name: Mapped[str] = mapped_column(String(64), nullable=False)
    provider_is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ml_prediction_snapshot: Mapped[dict[str, Any] | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )
    limitations: Mapped[list[str]] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=False,
    )
    coverage_metadata: Mapped[dict[str, Any] | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    user: Mapped["User | None"] = relationship(
        "User",
        back_populates="fact_check_reports",
    )
    claims: Mapped[list["ExtractedClaim"]] = relationship(
        "ExtractedClaim",
        back_populates="report",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ExtractedClaim.claim_index.asc()",
    )
    evidence_items: Mapped[list["RetrievedEvidence"]] = relationship(
        "RetrievedEvidence",
        back_populates="report",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    assessments: Mapped[list["EvidenceAssessment"]] = relationship(
        "EvidenceAssessment",
        back_populates="report",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ExtractedClaim(Base):
    """Factual claim extracted from submitted text within a FactCheckReport."""

    __tablename__ = "extracted_claims"
    __table_args__ = (
        Index("ix_extracted_claims_report_id", "report_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    report_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("fact_check_reports.id", ondelete="CASCADE"),
        nullable=False,
    )
    claim_index: Mapped[int] = mapped_column(Integer, nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    cleaned_claim: Mapped[str] = mapped_column(Text, nullable=False)
    search_query: Mapped[str] = mapped_column(String(256), nullable=False)

    report: Mapped["FactCheckReport"] = relationship(
        "FactCheckReport",
        back_populates="claims",
    )
    evidence_items: Mapped[list["RetrievedEvidence"]] = relationship(
        "RetrievedEvidence",
        back_populates="claim",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    assessment: Mapped["EvidenceAssessment | None"] = relationship(
        "EvidenceAssessment",
        back_populates="claim",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )


class RetrievedEvidence(Base):
    """Normalized external (or mock-labelled) evidence item linked to an extracted claim."""

    __tablename__ = "retrieved_evidence"
    __table_args__ = (
        CheckConstraint(
            "classification IN ('SUPPORTING', 'CONTRADICTING', 'NEUTRAL', 'INSUFFICIENT_INFORMATION')",
            name="valid_evidence_classification",
        ),
        CheckConstraint(
            "directness IN ('direct', 'indirect')",
            name="valid_evidence_directness",
        ),
        Index("ix_retrieved_evidence_report_id", "report_id"),
        Index("ix_retrieved_evidence_claim_id", "claim_id"),
        Index("ix_retrieved_evidence_classification", "classification"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    report_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("fact_check_reports.id", ondelete="CASCADE"),
        nullable=False,
    )
    claim_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("extracted_claims.id", ondelete="CASCADE"),
        nullable=False,
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    publisher_domain: Mapped[str] = mapped_column(String(255), nullable=False)
    url: Mapped[str] = mapped_column(String(2048), nullable=False)
    excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    publication_date: Mapped[str | None] = mapped_column(String(64), nullable=True)
    retrieved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    classification: Mapped[str] = mapped_column(String(32), nullable=False)
    directness: Mapped[str] = mapped_column(String(32), nullable=False)
    classification_reason: Mapped[str] = mapped_column(Text, nullable=False)
    relevance_score: Mapped[float] = mapped_column(Float, nullable=False)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    source_metadata: Mapped[dict[str, Any] | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )

    report: Mapped["FactCheckReport"] = relationship(
        "FactCheckReport",
        back_populates="evidence_items",
    )
    claim: Mapped["ExtractedClaim"] = relationship(
        "ExtractedClaim",
        back_populates="evidence_items",
    )


class EvidenceAssessment(Base):
    """Per-claim evidence comparison assessment and coverage metrics."""

    __tablename__ = "evidence_assessments"
    __table_args__ = (
        CheckConstraint(
            "verdict IN ('SUPPORTED', 'CONTRADICTED', 'MIXED_EVIDENCE', 'INSUFFICIENT_EVIDENCE')",
            name="valid_claim_assessment_verdict",
        ),
        Index("ix_evidence_assessments_report_id", "report_id"),
        Index("ix_evidence_assessments_claim_id", "claim_id", unique=True),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    report_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("fact_check_reports.id", ondelete="CASCADE"),
        nullable=False,
    )
    claim_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("extracted_claims.id", ondelete="CASCADE"),
        nullable=False,
    )
    verdict: Mapped[str] = mapped_column(String(32), nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_coverage: Mapped[str] = mapped_column(String(255), nullable=False)
    supporting_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    contradicting_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    neutral_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    insufficient_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    limitations: Mapped[list[str]] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=False,
    )

    report: Mapped["FactCheckReport"] = relationship(
        "FactCheckReport",
        back_populates="assessments",
    )
    claim: Mapped["ExtractedClaim"] = relationship(
        "ExtractedClaim",
        back_populates="assessment",
    )


class SupportNote(Base):
    """Authenticated user's persisted in-app Help & Support note."""

    __tablename__ = "support_notes"
    __table_args__ = (
        Index("ix_support_notes_user_id", "user_id"),
        Index("ix_support_notes_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    topic: Mapped[str] = mapped_column(String(100), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    user: Mapped["User"] = relationship(
        "User",
        back_populates="support_notes",
    )
