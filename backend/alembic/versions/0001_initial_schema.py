"""Create analysis_history and analysis_feedback tables.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-19 18:55:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    explanation_type = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")

    op.create_table(
        "analysis_history",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("statement", sa.Text(), nullable=False),
        sa.Column("prediction", sa.String(length=16), nullable=False),
        sa.Column("true_probability", sa.Float(), nullable=False),
        sa.Column("false_probability", sa.Float(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("abstained", sa.Boolean(), nullable=False),
        sa.Column("abstention_reason", sa.Text(), nullable=True),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("explanation", explanation_type, nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "prediction IN ('TRUE', 'FALSE', 'UNCERTAIN')",
            name=op.f("ck_analysis_history_valid_prediction_label"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_analysis_history")),
    )
    op.create_index("ix_analysis_history_created_at", "analysis_history", ["created_at"], unique=False)
    op.create_index("ix_analysis_history_prediction", "analysis_history", ["prediction"], unique=False)
    op.create_index(
        "ix_analysis_history_model_version", "analysis_history", ["model_version"], unique=False
    )

    op.create_table(
        "analysis_feedback",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("analysis_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("feedback_type", sa.String(length=32), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "feedback_type IN ('helpful', 'not_helpful')",
            name=op.f("ck_analysis_feedback_valid_feedback_type"),
        ),
        sa.ForeignKeyConstraint(
            ["analysis_id"],
            ["analysis_history.id"],
            name=op.f("fk_analysis_feedback_analysis_id_analysis_history"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_analysis_feedback")),
    )
    op.create_index(
        "ix_analysis_feedback_analysis_id", "analysis_feedback", ["analysis_id"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_analysis_feedback_analysis_id", table_name="analysis_feedback")
    op.drop_table("analysis_feedback")
    op.drop_index("ix_analysis_history_model_version", table_name="analysis_history")
    op.drop_index("ix_analysis_history_prediction", table_name="analysis_history")
    op.drop_index("ix_analysis_history_created_at", table_name="analysis_history")
    op.drop_table("analysis_history")
