"""Add PostgreSQL binary avatar storage columns on users.

Revision ID: 0006_user_avatar_storage
Revises: 0005_support_notes_google_avatar
Create Date: 2026-12-24 21:40:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0006_user_avatar_storage"
down_revision: Union[str, Sequence[str], None] = "0005_support_notes_google_avatar"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Non-destructive alteration: preserves all existing users, passwords, and legacy avatar_url values.
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.add_column(sa.Column("avatar_data", sa.LargeBinary(), nullable=True))
        batch_op.add_column(sa.Column("avatar_content_type", sa.String(length=64), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_column("avatar_content_type")
        batch_op.drop_column("avatar_data")
