"""Reusable FastAPI authentication dependencies."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.app.core.config import BackendSettings
from backend.app.core.security import TokenError, TokenRevocationStore, decode_access_token
from backend.app.db.database import DatabaseManager, get_db
from backend.app.db.models import User
from backend.app.db.repositories import UserRepository

_BEARER_SCHEME = HTTPBearer(auto_error=False)


def _unauthorized(message: str = "Authentication credentials were invalid or missing.") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=message,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _decode_and_check_revocation(
    credentials: HTTPAuthorizationCredentials | None,
    request: Request,
) -> tuple[uuid.UUID, dict[str, Any]]:
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized("Missing Bearer authentication token.")

    settings: BackendSettings = request.app.state.settings
    try:
        payload = decode_access_token(
            credentials.credentials,
            secret_key=settings.jwt_secret_key,
            algorithm=settings.jwt_algorithm,
        )
    except TokenError as exc:
        raise _unauthorized(exc.message) from exc

    revocation_store: TokenRevocationStore | None = getattr(
        request.app.state, "revoked_tokens", None
    )
    jti = str(payload.get("jti", ""))
    if revocation_store is not None and jti and revocation_store.is_revoked(jti):
        raise _unauthorized("Access token has been revoked. Please log in again.")

    try:
        user_id = uuid.UUID(str(payload["sub"]))
    except ValueError as exc:
        raise _unauthorized("Token subject is not a valid user identifier.") from exc

    return user_id, payload


def get_current_token_payload(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_BEARER_SCHEME),
) -> dict[str, Any]:
    """Validate Bearer token and return decoded JWT claims."""
    _, payload = _decode_and_check_revocation(credentials, request)
    return payload


def _assert_active_and_token_version(user: User | None, payload: dict[str, Any]) -> User:
    if user is None:
        raise _unauthorized("Authenticated user account was not found.")
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )
    token_tv = payload.get("tv", 1)
    try:
        parsed_tv = int(token_tv)
    except (TypeError, ValueError) as exc:
        raise _unauthorized("Invalid token version claim.") from exc
    if parsed_tv != int(user.token_version or 1):
        raise _unauthorized("Session invalidated after password change. Please log in again.")
    return user


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_BEARER_SCHEME),
    db: Session = Depends(get_db),
) -> User:
    """Resolve and verify the currently authenticated active user."""
    user_id, payload = _decode_and_check_revocation(credentials, request)
    user = UserRepository.get_by_id(db, user_id)
    return _assert_active_and_token_version(user, payload)


def get_optional_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_BEARER_SCHEME),
) -> User | None:
    """Return authenticated User if Bearer header is present; None for anonymous requests."""
    raw_auth = request.headers.get("authorization")
    if credentials is None:
        if raw_auth is not None and raw_auth.strip():
            raise _unauthorized("Invalid authorization scheme. Expected Bearer token.")
        return None

    user_id, payload = _decode_and_check_revocation(credentials, request)
    db_manager: DatabaseManager | None = getattr(request.app.state, "db_manager", None)
    if db_manager is None or not db_manager.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is required to resolve authenticated user context.",
        )

    session = db_manager.get_session()
    try:
        user = UserRepository.get_by_id(session, user_id)
        return _assert_active_and_token_version(user, payload)
    finally:
        session.close()
