"""Add profile customization, token_version revocation, and Google OAuth fields to users.

Revision ID: 0004_profile_google_oauth
Revises: 0003_add_fact_check_tables
Create Date: 2026-12-20 21:45:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004_profile_google_oauth"
down_revision: Union[str, Sequence[str], None] = "0003_add_fact_check_tables"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Non-destructive alteration: preserves existing users, hashes, and timestamps.
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.alter_column(
            "hashed_password",
            existing_type=sa.String(length=255),
            nullable=True,
        )
        batch_op.add_column(sa.Column("display_name", sa.String(length=100), nullable=True))
        batch_op.add_column(sa.Column("avatar_url", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("phone_number", sa.String(length=32), nullable=True))
        batch_op.add_column(
            sa.Column(
                "auth_provider",
                sa.String(length=32),
                server_default="local",
                nullable=False,
            )
        )
        batch_op.add_column(sa.Column("google_sub", sa.String(length=255), nullable=True))
        batch_op.add_column(
            sa.Column(
                "email_verified",
                sa.Boolean(),
                server_default=sa.false(),
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column(
                "token_version",
                sa.Integer(),
                server_default="1",
                nullable=False,
            )
        )
        batch_op.create_index("ix_users_google_sub", ["google_sub"], unique=True)


def downgrade() -> None:
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_index("ix_users_google_sub")
        batch_op.drop_column("token_version")
        batch_op.drop_column("email_verified")
        batch_op.drop_column("google_sub")
        batch_op.drop_column("auth_provider")
        batch_op.drop_column("phone_number")
        batch_op.drop_column("avatar_url")
        batch_op.drop_column("display_name")
        batch_op.alter_column(
            "hashed_password",
            existing_type=sa.String(length=255),
            nullable=False,
        )
