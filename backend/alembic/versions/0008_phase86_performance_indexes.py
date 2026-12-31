"""Add Phase 8.6 composite indexes for history pagination and filtered queries.

Revision ID: 0008_phase86_performance_indexes
Revises: 0007_phase85_history
Create Date: 2026-12-30 16:00:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0008_phase86_performance_indexes"
down_revision: Union[str, Sequence[str], None] = "0007_phase85_history"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Non-destructive composite indexes aligned with user-scoped newest-first pagination & analysis_type filtering.
    with op.batch_alter_table("analysis_history", schema=None) as batch_op:
        batch_op.create_index(
            "ix_analysis_history_user_created_id",
            ["user_id", "created_at", "id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_analysis_history_user_type_created",
            ["user_id", "analysis_type", "created_at"],
            unique=False,
        )

    with op.batch_alter_table("fact_check_reports", schema=None) as batch_op:
        batch_op.create_index(
            "ix_fact_check_reports_user_created_id",
            ["user_id", "created_at", "id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_fact_check_reports_user_type_created",
            ["user_id", "analysis_type", "created_at"],
            unique=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("fact_check_reports", schema=None) as batch_op:
        batch_op.drop_index("ix_fact_check_reports_user_type_created")
        batch_op.drop_index("ix_fact_check_reports_user_created_id")

    with op.batch_alter_table("analysis_history", schema=None) as batch_op:
        batch_op.drop_index("ix_analysis_history_user_type_created")
        batch_op.drop_index("ix_analysis_history_user_created_id")
