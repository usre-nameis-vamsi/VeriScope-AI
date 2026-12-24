"""Repository encapsulating SQLAlchemy queries for authenticated support notes."""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import SupportNote


class SupportNoteRepository:
    """User-scoped CRUD operations for the `support_notes` table."""

    @staticmethod
    def create_note(
        session: Session,
        *,
        user_id: uuid.UUID,
        topic: str,
        message: str,
    ) -> SupportNote:
        note = SupportNote(
            user_id=user_id,
            topic=topic.strip(),
            message=message.strip(),
        )
        session.add(note)
        session.flush()
        session.refresh(note)
        return note

    @staticmethod
    def list_notes_for_user(
        session: Session,
        *,
        user_id: uuid.UUID,
    ) -> list[SupportNote]:
        stmt = (
            select(SupportNote)
            .where(SupportNote.user_id == user_id)
            .order_by(SupportNote.created_at.desc(), SupportNote.id.desc())
        )
        return list(session.scalars(stmt).all())

    @staticmethod
    def delete_note(
        session: Session,
        *,
        note_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> bool:
        stmt = select(SupportNote).where(
            SupportNote.id == note_id,
            SupportNote.user_id == user_id,
        )
        note = session.scalars(stmt).first()
        if note is None:
            return False
        session.delete(note)
        session.flush()
        return True
