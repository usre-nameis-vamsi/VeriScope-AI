"""User profile & password management endpoints (`/api/v1/users/me`)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_current_token_payload, get_current_user
from backend.app.core.config import BackendSettings
from backend.app.core.security import (
    TokenRevocationStore,
    create_access_token,
    hash_password,
    verify_password,
)
from backend.app.db.database import get_db
from backend.app.db.models import User
from backend.app.db.repositories import UserRepository
from backend.app.schemas.auth import (
    PasswordChangeRequest,
    PasswordChangeResponse,
    UserResponse,
    UserUpdateRequest,
)
from backend.app.schemas.common import ErrorResponse

router = APIRouter(prefix="/users")

_MAX_AVATAR_UPLOAD_BYTES = 2 * 1024 * 1024
_ALLOWED_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/jpg", "image/webp", "image/gif"})


def _detect_image_mime_type(data: bytes, declared_content_type: str | None) -> str | None:
    """Validate uploaded avatar bytes by magic signature rather than filename extension."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        detected = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        detected = "image/jpeg"
    elif data.startswith((b"GIF87a", b"GIF89a")):
        detected = "image/gif"
    elif len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        detected = "image/webp"
    else:
        return None

    normalized_declared = (declared_content_type or "").split(";", 1)[0].strip().lower()
    if normalized_declared and normalized_declared not in _ALLOWED_IMAGE_TYPES:
        return None
    return detected


@router.get(
    "/me",
    response_model=UserResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid, revoked, or expired JWT."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Retrieve the authenticated user's profile",
)
def get_user_profile(
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    return UserResponse.model_validate(current_user)


@router.patch(
    "/me",
    response_model=UserResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid, revoked, or expired JWT."},
        422: {"model": ErrorResponse, "description": "Invalid update payload or disallowed fields."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Update the authenticated user's customizable profile fields",
    description=(
        "Allows updating `full_name`, `display_name`, `phone_number`, and `avatar_url`. "
        "Email changes and password updates require separate verified workflows."
    ),
)
def update_user_profile(
    payload: UserUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserResponse:
    user_in_session = UserRepository.get_by_id(db, current_user.id)
    assert user_in_session is not None
    updated = UserRepository.update_profile(
        db,
        user_in_session,
        full_name=payload.full_name,
        display_name=payload.display_name,
        phone_number=payload.phone_number,
        avatar_url=payload.avatar_url,
        fields_set=set(payload.model_fields_set),
    )
    db.commit()
    db.refresh(updated)
    return UserResponse.model_validate(updated)


@router.post(
    "/me/avatar",
    response_model=UserResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Missing or empty image upload."},
        401: {"model": ErrorResponse, "description": "Missing, invalid, revoked, or expired JWT."},
        413: {"model": ErrorResponse, "description": "Image exceeds 2 MB limit."},
        422: {"model": ErrorResponse, "description": "Unsupported or invalid image file."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Upload and persist a profile image in PostgreSQL",
    description=(
        "Validates PNG/JPEG/WEBP/GIF image uploads up to 2 MB, stores binary bytes in "
        "PostgreSQL, and updates the user's persistent `avatar_url` endpoint."
    ),
)
async def upload_user_avatar(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserResponse:
    raw_bytes = await file.read(_MAX_AVATAR_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Profile photo file is empty.",
        )
    if len(raw_bytes) > _MAX_AVATAR_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Profile photo must be 2 MB or smaller.",
        )

    detected_mime = _detect_image_mime_type(raw_bytes, file.content_type)
    if detected_mime is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Profile photo must be a valid PNG, JPEG, WEBP, or GIF image.",
        )

    user_in_session = UserRepository.get_by_id(db, current_user.id)
    assert user_in_session is not None
    version_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    avatar_url = f"/api/v1/users/{user_in_session.id}/avatar?v={version_ms}"

    updated = UserRepository.update_avatar(
        db,
        user_in_session,
        image_bytes=raw_bytes,
        content_type=detected_mime,
        avatar_url=avatar_url,
    )
    db.commit()
    db.refresh(updated)
    return UserResponse.model_validate(updated)


@router.delete(
    "/me/avatar",
    response_model=UserResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid, revoked, or expired JWT."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Remove custom profile image and stored avatar bytes",
)
def delete_user_avatar(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserResponse:
    user_in_session = UserRepository.get_by_id(db, current_user.id)
    assert user_in_session is not None
    updated = UserRepository.clear_avatar(db, user_in_session)
    db.commit()
    db.refresh(updated)
    return UserResponse.model_validate(updated)


@router.get(
    "/{user_id}/avatar",
    responses={
        404: {"model": ErrorResponse, "description": "Profile avatar not found."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Serve a user's persisted custom profile image",
)
def get_user_avatar(
    user_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> Response:
    user = UserRepository.get_by_id(db, user_id)
    if user is None or not user.avatar_data or not user.avatar_content_type:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Profile image not found.",
        )
    return Response(
        content=bytes(user.avatar_data),
        media_type=user.avatar_content_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "public, max-age=300",
        },
    )


@router.post(
    "/me/password",
    response_model=PasswordChangeResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Current password incorrect or missing."},
        401: {"model": ErrorResponse, "description": "Missing, invalid, revoked, or expired JWT."},
        422: {"model": ErrorResponse, "description": "Weak or mismatched new password."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Change password and revoke previous active sessions",
    description=(
        "Verifies the authenticated user's current password via Argon2id (when a local password "
        "is set), hashes the new password with Argon2id, increments `token_version` to revoke all "
        "prior tokens across devices, revokes the current token ID, and issues a fresh access token."
    ),
)
def change_user_password(
    request: Request,
    payload: PasswordChangeRequest,
    current_user: User = Depends(get_current_user),
    token_payload: dict[str, Any] = Depends(get_current_token_payload),
    db: Session = Depends(get_db),
) -> PasswordChangeResponse:
    user_in_session = UserRepository.get_by_id(db, current_user.id)
    assert user_in_session is not None

    if user_in_session.hashed_password:
        if not payload.current_password:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is required to change your password.",
            )
        if not verify_password(payload.current_password, user_in_session.hashed_password):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is incorrect.",
            )

    new_hash = hash_password(payload.new_password)
    updated_user = UserRepository.update_password(
        db,
        user_in_session,
        hashed_password=new_hash,
    )
    db.commit()
    db.refresh(updated_user)

    revocation_store: TokenRevocationStore | None = getattr(
        request.app.state, "revoked_tokens", None
    )
    jti = token_payload.get("jti")
    exp = token_payload.get("exp")
    if revocation_store is not None and isinstance(jti, str) and isinstance(exp, int):
        revocation_store.revoke(jti, exp)

    settings: BackendSettings = request.app.state.settings
    fresh_token, expires_in, _ = create_access_token(
        subject=str(updated_user.id),
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
        expires_minutes=settings.jwt_access_token_expire_minutes,
        extra_claims={
            "email": updated_user.email,
            "tv": int(updated_user.token_version or 1),
        },
    )

    return PasswordChangeResponse(
        password_updated=True,
        sessions_revoked=True,
        message="Password updated successfully. All previous sessions have been revoked.",
        access_token=fresh_token,
        token_type="bearer",
        expires_in=expires_in,
        user=UserResponse.model_validate(updated_user),
    )
