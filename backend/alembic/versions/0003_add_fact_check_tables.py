"""Add Phase 6 fact-check reports, claims, evidence, and assessments tables.

Revision ID: 0003_add_fact_check_tables
Revises: 0002_add_users_and_auth
Create Date: 2026-12-19 20:45:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0003_add_fact_check_tables"
down_revision: Union[str, Sequence[str], None] = "0002_add_users_and_auth"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    json_type = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")

    op.create_table(
        "fact_check_reports",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("input_text", sa.Text(), nullable=False),
        sa.Column("overall_verdict", sa.String(length=32), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("provider_name", sa.String(length=64), nullable=False),
        sa.Column("provider_is_mock", sa.Boolean(), nullable=False),
        sa.Column("ml_prediction_snapshot", json_type, nullable=True),
        sa.Column("limitations", json_type, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "overall_verdict IN ('SUPPORTED', 'CONTRADICTED', 'MIXED_EVIDENCE', 'INSUFFICIENT_EVIDENCE')",
            name=op.f("ck_fact_check_reports_valid_fact_check_overall_verdict"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_fact_check_reports_user_id_users"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_fact_check_reports")),
    )
    op.create_index("ix_fact_check_reports_user_id", "fact_check_reports", ["user_id"], unique=False)
    op.create_index("ix_fact_check_reports_created_at", "fact_check_reports", ["created_at"], unique=False)
    op.create_index(
        "ix_fact_check_reports_overall_verdict",
        "fact_check_reports",
        ["overall_verdict"],
        unique=False,
    )

    op.create_table(
        "extracted_claims",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("report_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("claim_index", sa.Integer(), nullable=False),
        sa.Column("original_text", sa.Text(), nullable=False),
        sa.Column("cleaned_claim", sa.Text(), nullable=False),
        sa.Column("search_query", sa.String(length=256), nullable=False),
        sa.ForeignKeyConstraint(
            ["report_id"],
            ["fact_check_reports.id"],
            name=op.f("fk_extracted_claims_report_id_fact_check_reports"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_extracted_claims")),
    )
    op.create_index("ix_extracted_claims_report_id", "extracted_claims", ["report_id"], unique=False)

    op.create_table(
        "retrieved_evidence",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("report_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("claim_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("title", sa.String(length=500), nullable=False),
        sa.Column("publisher_domain", sa.String(length=255), nullable=False),
        sa.Column("url", sa.String(length=2048), nullable=False),
        sa.Column("excerpt", sa.Text(), nullable=False),
        sa.Column("publication_date", sa.String(length=64), nullable=True),
        sa.Column(
            "retrieved_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column("classification", sa.String(length=32), nullable=False),
        sa.Column("directness", sa.String(length=32), nullable=False),
        sa.Column("classification_reason", sa.Text(), nullable=False),
        sa.Column("relevance_score", sa.Float(), nullable=False),
        sa.Column("is_mock", sa.Boolean(), nullable=False),
        sa.Column("source_metadata", json_type, nullable=True),
        sa.CheckConstraint(
            "classification IN ('SUPPORTING', 'CONTRADICTING', 'NEUTRAL', 'INSUFFICIENT_INFORMATION')",
            name=op.f("ck_retrieved_evidence_valid_evidence_classification"),
        ),
        sa.CheckConstraint(
            "directness IN ('direct', 'indirect')",
            name=op.f("ck_retrieved_evidence_valid_evidence_directness"),
        ),
        sa.ForeignKeyConstraint(
            ["claim_id"],
            ["extracted_claims.id"],
            name=op.f("fk_retrieved_evidence_claim_id_extracted_claims"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["report_id"],
            ["fact_check_reports.id"],
            name=op.f("fk_retrieved_evidence_report_id_fact_check_reports"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_retrieved_evidence")),
    )
    op.create_index("ix_retrieved_evidence_report_id", "retrieved_evidence", ["report_id"], unique=False)
    op.create_index("ix_retrieved_evidence_claim_id", "retrieved_evidence", ["claim_id"], unique=False)
    op.create_index(
        "ix_retrieved_evidence_classification",
        "retrieved_evidence",
        ["classification"],
        unique=False,
    )

    op.create_table(
        "evidence_assessments",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("report_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("claim_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("verdict", sa.String(length=32), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("evidence_coverage", sa.String(length=255), nullable=False),
        sa.Column("supporting_count", sa.Integer(), nullable=False),
        sa.Column("contradicting_count", sa.Integer(), nullable=False),
        sa.Column("neutral_count", sa.Integer(), nullable=False),
        sa.Column("insufficient_count", sa.Integer(), nullable=False),
        sa.Column("limitations", json_type, nullable=False),
        sa.CheckConstraint(
            "verdict IN ('SUPPORTED', 'CONTRADICTED', 'MIXED_EVIDENCE', 'INSUFFICIENT_EVIDENCE')",
            name=op.f("ck_evidence_assessments_valid_claim_assessment_verdict"),
        ),
        sa.ForeignKeyConstraint(
            ["claim_id"],
            ["extracted_claims.id"],
            name=op.f("fk_evidence_assessments_claim_id_extracted_claims"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["report_id"],
            ["fact_check_reports.id"],
            name=op.f("fk_evidence_assessments_report_id_fact_check_reports"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_evidence_assessments")),
    )
    op.create_index(
        "ix_evidence_assessments_report_id", "evidence_assessments", ["report_id"], unique=False
    )
    op.create_index(
        "ix_evidence_assessments_claim_id", "evidence_assessments", ["claim_id"], unique=True
    )


def downgrade() -> None:
    op.drop_index("ix_evidence_assessments_claim_id", table_name="evidence_assessments")
    op.drop_index("ix_evidence_assessments_report_id", table_name="evidence_assessments")
    op.drop_table("evidence_assessments")

    op.drop_index("ix_retrieved_evidence_classification", table_name="retrieved_evidence")
    op.drop_index("ix_retrieved_evidence_claim_id", table_name="retrieved_evidence")
    op.drop_index("ix_retrieved_evidence_report_id", table_name="retrieved_evidence")
    op.drop_table("retrieved_evidence")

    op.drop_index("ix_extracted_claims_report_id", table_name="extracted_claims")
    op.drop_table("extracted_claims")

    op.drop_index("ix_fact_check_reports_overall_verdict", table_name="fact_check_reports")
    op.drop_index("ix_fact_check_reports_created_at", table_name="fact_check_reports")
    op.drop_index("ix_fact_check_reports_user_id", table_name="fact_check_reports")
    op.drop_table("fact_check_reports")
