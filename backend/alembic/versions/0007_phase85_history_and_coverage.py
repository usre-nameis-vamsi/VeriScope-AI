"""Add Phase 8.5 analysis_type, batch grouping, and coverage metadata columns.

Revision ID: 0007_phase85_history_and_coverage
Revises: 0006_user_avatar_storage
Create Date: 2026-12-28 23:00:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0007_phase85_history"
down_revision: Union[str, Sequence[str], None] = "0006_user_avatar_storage"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Non-destructive, nullable columns only: preserves all existing analysis_history and fact_check_reports rows.
    with op.batch_alter_table("analysis_history", schema=None) as batch_op:
        batch_op.add_column(sa.Column("analysis_type", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("batch_id", sa.Uuid(as_uuid=True), nullable=True))
        batch_op.add_column(sa.Column("batch_index", sa.Integer(), nullable=True))
        batch_op.create_index("ix_analysis_history_analysis_type", ["analysis_type"], unique=False)
        batch_op.create_index("ix_analysis_history_batch_id", ["batch_id"], unique=False)

    json_variant = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")
    with op.batch_alter_table("fact_check_reports", schema=None) as batch_op:
        batch_op.add_column(sa.Column("analysis_type", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("batch_id", sa.Uuid(as_uuid=True), nullable=True))
        batch_op.add_column(sa.Column("batch_index", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("coverage_metadata", json_variant, nullable=True))
        batch_op.create_index("ix_fact_check_reports_analysis_type", ["analysis_type"], unique=False)
        batch_op.create_index("ix_fact_check_reports_batch_id", ["batch_id"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("fact_check_reports", schema=None) as batch_op:
        batch_op.drop_index("ix_fact_check_reports_batch_id")
        batch_op.drop_index("ix_fact_check_reports_analysis_type")
        batch_op.drop_column("coverage_metadata")
        batch_op.drop_column("batch_index")
        batch_op.drop_column("batch_id")
        batch_op.drop_column("analysis_type")

    with op.batch_alter_table("analysis_history", schema=None) as batch_op:
        batch_op.drop_index("ix_analysis_history_batch_id")
        batch_op.drop_index("ix_analysis_history_analysis_type")
        batch_op.drop_column("batch_index")
        batch_op.drop_column("batch_id")
        batch_op.drop_column("analysis_type")
