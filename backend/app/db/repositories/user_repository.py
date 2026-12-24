"""Repository encapsulating SQLAlchemy queries for user accounts."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.security import normalize_email
from backend.app.db.models import User


class UserRepository:
    """Data-access layer for the `users` table."""

    @staticmethod
    def get_by_id(session: Session, user_id: uuid.UUID) -> User | None:
        return session.get(User, user_id)

    @staticmethod
    def get_by_email(session: Session, email: str) -> User | None:
        normalized = normalize_email(email)
        stmt = select(User).where(User.email == normalized)
        return session.scalars(stmt).first()

    @staticmethod
    def get_by_google_sub(session: Session, google_sub: str) -> User | None:
        stmt = select(User).where(User.google_sub == google_sub.strip())
        return session.scalars(stmt).first()

    @staticmethod
    def create_user(
        session: Session,
        *,
        full_name: str,
        email: str,
        hashed_password: str,
    ) -> User:
        user = User(
            full_name=full_name.strip(),
            email=normalize_email(email),
            hashed_password=hashed_password,
            auth_provider="local",
            email_verified=False,
            token_version=1,
            is_active=True,
        )
        session.add(user)
        session.flush()
        session.refresh(user)
        return user

    @staticmethod
    def create_google_user(
        session: Session,
        *,
        full_name: str,
        email: str,
        google_sub: str,
        avatar_url: str | None = None,
    ) -> User:
        user = User(
            full_name=full_name.strip(),
            email=normalize_email(email),
            hashed_password=None,
            avatar_url=None,
            google_avatar_url=avatar_url,
            auth_provider="google",
            google_sub=google_sub.strip(),
            email_verified=True,
            token_version=1,
            is_active=True,
        )
        session.add(user)
        session.flush()
        session.refresh(user)
        return user

    @staticmethod
    def link_google_account(
        session: Session,
        user: User,
        *,
        google_sub: str,
        avatar_url: str | None = None,
    ) -> User:
        """Link an existing verified-email account to Google without clobbering customized fields."""
        user.google_sub = google_sub.strip()
        user.email_verified = True
        providers = {p.strip() for p in (user.auth_provider or "local").split(",") if p.strip()}
        providers.add("google")
        user.auth_provider = ",".join(sorted(providers))
        if avatar_url:
            user.google_avatar_url = avatar_url
        user.updated_at = datetime.now(timezone.utc)
        session.add(user)
        session.flush()
        session.refresh(user)
        return user

    @staticmethod
    def update_full_name(
        session: Session,
        user: User,
        full_name: str,
    ) -> User:
        user.full_name = full_name.strip()
        user.updated_at = datetime.now(timezone.utc)
        session.add(user)
        session.flush()
        session.refresh(user)
        return user

    @staticmethod
    def update_profile(
        session: Session,
        user: User,
        *,
        full_name: str | None = None,
        display_name: str | None = None,
        phone_number: str | None = None,
        avatar_url: str | None = None,
        fields_set: set[str] | None = None,
    ) -> User:
        provided = fields_set or set()
        if "full_name" in provided and full_name is not None:
            user.full_name = full_name.strip()
        if "display_name" in provided:
            user.display_name = display_name.strip() if display_name else None
        if "phone_number" in provided:
            user.phone_number = phone_number.strip() if phone_number else None
        if "avatar_url" in provided:
            cleaned_avatar = avatar_url.strip() if avatar_url else None
            user.avatar_url = cleaned_avatar
            internal_prefix = f"/api/v1/users/{user.id}/avatar"
            if not cleaned_avatar or not cleaned_avatar.startswith(internal_prefix):
                user.avatar_data = None
                user.avatar_content_type = None
        user.updated_at = datetime.now(timezone.utc)
        session.add(user)
        session.flush()
        session.refresh(user)
        return user

    @staticmethod
    def update_avatar(
        session: Session,
        user: User,
        *,
        image_bytes: bytes,
        content_type: str,
        avatar_url: str,
    ) -> User:
        user.avatar_data = image_bytes
        user.avatar_content_type = content_type
        user.avatar_url = avatar_url
        user.updated_at = datetime.now(timezone.utc)
        session.add(user)
        session.flush()
        session.refresh(user)
        return user

    @staticmethod
    def clear_avatar(session: Session, user: User) -> User:
        user.avatar_data = None
        user.avatar_content_type = None
        user.avatar_url = None
        user.updated_at = datetime.now(timezone.utc)
        session.add(user)
        session.flush()
        session.refresh(user)
        return user

    @staticmethod
    def update_password(
        session: Session,
        user: User,
        *,
        hashed_password: str,
    ) -> User:
        user.hashed_password = hashed_password
        user.token_version = int(user.token_version or 1) + 1
        providers = {p.strip() for p in (user.auth_provider or "").split(",") if p.strip()}
        providers.add("local")
        user.auth_provider = ",".join(sorted(providers))
        user.updated_at = datetime.now(timezone.utc)
        session.add(user)
        session.flush()
        session.refresh(user)
        return user
