"""Pydantic schemas for authentication and user profile endpoints."""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator

from backend.app.core.security import normalize_email, validate_password_strength

_PHONE_PATTERN = re.compile(r"^\+?[0-9()\-\s]{7,20}$")
_INTERNAL_AVATAR_PATH_PATTERN = re.compile(
    r"^/api/v1/users/[0-9a-fA-F-]{36}/avatar(\?v=[0-9]+)?$"
)
_DATA_IMAGE_PREFIXES = (
    "data:image/png;base64,",
    "data:image/jpeg;base64,",
    "data:image/jpg;base64,",
    "data:image/webp;base64,",
    "data:image/gif;base64,",
)
_MAX_AVATAR_LENGTH = 350000


def _validate_safe_avatar(value: str | None) -> str | None:
    if value is None:
        return None
    trimmed = value.strip()
    if not trimmed:
        return None
    if len(trimmed) > _MAX_AVATAR_LENGTH:
        raise ValueError("Profile image payload is too large (max ~250 KB encoded).")
    lower = trimmed.lower()
    if lower.startswith("blob:"):
        raise ValueError(
            "Temporary browser blob URLs cannot be saved as persistent profile images."
        )
    if _INTERNAL_AVATAR_PATH_PATTERN.match(trimmed):
        return trimmed
    if lower.startswith(("https://", "http://localhost:", "http://127.0.0.1:")):
        if len(trimmed) > 2048 or any(ch.isspace() for ch in trimmed):
            raise ValueError("Avatar URL must be a valid URL without whitespace.")
        return trimmed
    if lower.startswith(_DATA_IMAGE_PREFIXES):
        return trimmed
    raise ValueError(
        "Profile image must be an uploaded image, HTTPS URL, or PNG/JPEG/WEBP/GIF data URI."
    )


class RegisterRequest(BaseModel):
    """Payload to register a new VeriScope AI account."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "full_name": "Alex Rivera",
                "email": "alex.rivera@example.com",
                "password": "StrongPassword123",
            }
        },
    )

    full_name: str = Field(..., min_length=2, max_length=150)
    email: EmailStr = Field(..., max_length=255)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("full_name")
    @classmethod
    def clean_full_name(cls, value: str) -> str:
        trimmed = " ".join(value.split())
        if len(trimmed) < 2:
            raise ValueError("Full name must contain at least 2 non-whitespace characters.")
        return trimmed

    @field_validator("email")
    @classmethod
    def normalize_user_email(cls, value: EmailStr) -> str:
        return normalize_email(str(value))

    @field_validator("password")
    @classmethod
    def check_password_strength(cls, value: str) -> str:
        return validate_password_strength(value)


class LoginRequest(BaseModel):
    """Payload to authenticate with email and password."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "email": "alex.rivera@example.com",
                "password": "StrongPassword123",
            }
        },
    )

    email: EmailStr = Field(..., max_length=255)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_login_email(cls, value: EmailStr) -> str:
        return normalize_email(str(value))


class UserUpdateRequest(BaseModel):
    """Allowed profile customization updates (email and password are updated elsewhere)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "full_name": "Alex M. Rivera",
                "display_name": "AlexR",
                "phone_number": "+1 555-010-2020",
            }
        },
    )

    full_name: str | None = Field(default=None, min_length=2, max_length=150)
    display_name: str | None = Field(default=None, max_length=100)
    phone_number: str | None = Field(default=None, max_length=32)
    avatar_url: str | None = Field(default=None)

    @field_validator("full_name")
    @classmethod
    def clean_updated_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = " ".join(value.split())
        if len(trimmed) < 2:
            raise ValueError("Full name must contain at least 2 non-whitespace characters.")
        return trimmed

    @field_validator("display_name")
    @classmethod
    def clean_display_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = " ".join(value.split())
        if not trimmed:
            return None
        if len(trimmed) < 2:
            raise ValueError("Display name must contain at least 2 non-whitespace characters.")
        return trimmed

    @field_validator("phone_number")
    @classmethod
    def clean_phone_number(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = " ".join(value.split())
        if not trimmed:
            return None
        if not _PHONE_PATTERN.match(trimmed):
            raise ValueError("Phone number must be 7-20 digits and may include +, -, spaces, or parentheses.")
        return trimmed

    @field_validator("avatar_url")
    @classmethod
    def validate_avatar(cls, value: str | None) -> str | None:
        return _validate_safe_avatar(value)


class UserResponse(BaseModel):
    """Sanitized user representation (never exposes hashed_password)."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID
    full_name: str
    display_name: str | None = None
    email: str
    avatar_url: str | None = None
    google_avatar_url: str | None = None
    phone_number: str | None = None
    auth_provider: str = "local"
    email_verified: bool = False
    has_password: bool = True
    is_active: bool
    created_at: datetime
    updated_at: datetime


class PasswordChangeRequest(BaseModel):
    """Payload to change or set password for the authenticated user."""

    model_config = ConfigDict(extra="forbid")

    current_password: str | None = Field(default=None, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)

    @field_validator("new_password")
    @classmethod
    def check_new_password_strength(cls, value: str) -> str:
        return validate_password_strength(value)

    @model_validator(mode="after")
    def verify_passwords_match(self) -> "PasswordChangeRequest":
        if self.new_password != self.confirm_password:
            raise ValueError("New password and confirmation do not match.")
        if self.current_password and self.current_password == self.new_password:
            raise ValueError("New password must be different from your current password.")
        return self


class PasswordChangeResponse(BaseModel):
    """Confirmation returned after password update and prior-session revocation."""

    model_config = ConfigDict(extra="forbid")

    password_updated: bool = True
    sessions_revoked: bool = True
    message: str
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserResponse


class GoogleConfigResponse(BaseModel):
    """Public non-secret Google OAuth configuration status."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool
    client_id: str | None = None
    redirect_uri: str | None = None
    code_flow_enabled: bool = False
    message: str


class GoogleAuthRequest(BaseModel):
    """Verified Google Identity credential token or OAuth authorization code."""

    model_config = ConfigDict(extra="forbid")

    credential: str | None = Field(default=None, min_length=10, max_length=8192)
    code: str | None = Field(default=None, min_length=4, max_length=4096)
    redirect_uri: str | None = Field(default=None, max_length=1024)

    @model_validator(mode="after")
    def require_credential_or_code(self) -> "GoogleAuthRequest":
        has_cred = bool(self.credential and self.credential.strip())
        has_code = bool(self.code and self.code.strip())
        if not has_cred and not has_code:
            raise ValueError("Either a Google ID token `credential` or OAuth `code` is required.")
        return self


class AuthResponse(BaseModel):
    """JWT Bearer token + user profile returned after registration or login."""

    model_config = ConfigDict(extra="forbid")

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserResponse


class LogoutResponse(BaseModel):
    """Confirmation returned after token revocation/logout."""

    model_config = ConfigDict(extra="forbid")

    logged_out: bool = True
    message: str
