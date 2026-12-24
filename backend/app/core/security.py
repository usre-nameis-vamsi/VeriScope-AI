"""Password hashing, email normalization, password policy, and JWT utilities."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from jwt import ExpiredSignatureError, InvalidTokenError

_PASSWORD_HASHER = PasswordHasher()
# Pre-computed Argon2 hash used to keep login timing constant when an email does not exist.
_DUMMY_HASH: str = _PASSWORD_HASHER.hash("DummyPasswordCheck#2026")


class TokenError(Exception):
    """Raised when an access token is missing, malformed, revoked, or expired."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def normalize_email(email: str) -> str:
    """Trim whitespace and lowercase an email address consistently."""
    return email.strip().lower()


def validate_password_strength(password: str) -> str:
    """Validate password complexity requirements without mutating the password."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    if len(password) > 128:
        raise ValueError("Password must not exceed 128 characters.")
    if password != password.strip():
        raise ValueError("Password must not begin or end with whitespace.")
    if not any(ch.isupper() for ch in password):
        raise ValueError("Password must include at least one uppercase letter.")
    if not any(ch.islower() for ch in password):
        raise ValueError("Password must include at least one lowercase letter.")
    if not any(ch.isdigit() for ch in password):
        raise ValueError("Password must include at least one digit.")
    return password


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _PASSWORD_HASHER.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against an Argon2 hash cleanly."""
    try:
        return bool(_PASSWORD_HASHER.verify(hashed_password, plain_password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def verify_dummy_password(plain_password: str) -> None:
    """Run constant-work verification when an account lookup misses to mitigate timing leaks."""
    verify_password(plain_password, _DUMMY_HASH)


def create_access_token(
    *,
    subject: str,
    secret_key: str,
    algorithm: str = "HS256",
    expires_minutes: int = 60,
    extra_claims: dict[str, Any] | None = None,
) -> tuple[str, int, str]:
    """Create a signed JWT access token. Returns (token, expires_in_seconds, jti)."""
    now = datetime.now(timezone.utc)
    expires_delta = timedelta(minutes=expires_minutes)
    exp = now + expires_delta
    jti = str(uuid.uuid4())
    payload: dict[str, Any] = {
        "sub": str(subject),
        "type": "access",
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    if extra_claims:
        payload.update(extra_claims)
    token = jwt.encode(payload, secret_key, algorithm=algorithm)
    return token, int(expires_delta.total_seconds()), jti


def decode_access_token(
    token: str,
    *,
    secret_key: str,
    algorithm: str = "HS256",
) -> dict[str, Any]:
    """Decode and validate a JWT access token."""
    try:
        payload = jwt.decode(
            token,
            secret_key,
            algorithms=[algorithm],
            options={"require": ["sub", "exp", "iat", "jti"]},
        )
    except ExpiredSignatureError as exc:
        raise TokenError("TOKEN_EXPIRED", "Access token has expired.") from exc
    except InvalidTokenError as exc:
        raise TokenError("INVALID_TOKEN", "Invalid authentication token.") from exc

    if payload.get("type") != "access":
        raise TokenError("INVALID_TOKEN", "Invalid token type.")
    if not isinstance(payload.get("sub"), str) or not payload["sub"]:
        raise TokenError("INVALID_TOKEN", "Token subject is missing.")
    return payload


class TokenRevocationStore:
    """In-memory per-process store of logged-out JWT IDs (`jti`) pruned on expiration."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._revoked: dict[str, int] = {}

    def revoke(self, jti: str, exp_timestamp: int) -> None:
        now_ts = int(datetime.now(timezone.utc).timestamp())
        with self._lock:
            self._prune_unlocked(now_ts)
            self._revoked[jti] = exp_timestamp

    def is_revoked(self, jti: str) -> bool:
        now_ts = int(datetime.now(timezone.utc).timestamp())
        with self._lock:
            self._prune_unlocked(now_ts)
            return jti in self._revoked

    def _prune_unlocked(self, now_ts: int) -> None:
        expired = [token_id for token_id, exp in self._revoked.items() if exp <= now_ts]
        for token_id in expired:
            del self._revoked[token_id]
