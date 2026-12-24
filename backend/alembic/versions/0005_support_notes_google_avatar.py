"""Add google_avatar_url on users and persistent support_notes table.

Revision ID: 0005_support_notes_google_avatar
Revises: 0004_profile_google_oauth
Create Date: 2026-12-20 22:50:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0005_support_notes_google_avatar"
down_revision: Union[str, Sequence[str], None] = "0004_profile_google_oauth"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.add_column(sa.Column("google_avatar_url", sa.Text(), nullable=True))

    op.create_table(
        "support_notes",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("topic", sa.String(length=100), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_support_notes_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_support_notes")),
    )
    op.create_index("ix_support_notes_user_id", "support_notes", ["user_id"], unique=False)
    op.create_index("ix_support_notes_created_at", "support_notes", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_support_notes_created_at", table_name="support_notes")
    op.drop_index("ix_support_notes_user_id", table_name="support_notes")
    op.drop_table("support_notes")

    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_column("google_avatar_url")
