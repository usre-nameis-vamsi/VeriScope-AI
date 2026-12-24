"""Server-side Google OAuth 2.0 / Google Identity ID token verification."""

from __future__ import annotations

from dataclasses import dataclass

import requests
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

from backend.app.core.security import normalize_email

GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
_VALID_GOOGLE_ISSUERS = frozenset({"accounts.google.com", "https://accounts.google.com"})


class GoogleAuthError(Exception):
    """Raised when Google OAuth verification or exchange fails."""

    def __init__(self, code: str, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class VerifiedGoogleIdentity:
    """Verified claims extracted strictly from a cryptographically verified Google ID token."""

    sub: str
    email: str
    email_verified: bool
    full_name: str
    picture: str | None


def verify_google_id_token(
    raw_id_token: str,
    *,
    client_id: str,
) -> VerifiedGoogleIdentity:
    """
    Verify Google ID token signature, issuer, audience, expiration, and verified email.

    Never trusts client-supplied profile JSON outside the verified token claims.
    """
    token = raw_id_token.strip()
    if not token:
        raise GoogleAuthError("GOOGLE_TOKEN_MISSING", "Google credential token is required.")

    try:
        claims = google_id_token.verify_oauth2_token(
            token,
            google_requests.Request(),
            audience=client_id,
        )
    except ValueError as exc:
        raise GoogleAuthError(
            "GOOGLE_TOKEN_INVALID",
            "Google identity token could not be verified.",
            status_code=401,
        ) from exc
    except Exception as exc:
        raise GoogleAuthError(
            "GOOGLE_VERIFICATION_UNAVAILABLE",
            "Unable to verify Google token against Google public keys.",
            status_code=503,
        ) from exc

    issuer = str(claims.get("iss", "")).strip()
    if issuer not in _VALID_GOOGLE_ISSUERS:
        raise GoogleAuthError(
            "GOOGLE_INVALID_ISSUER",
            "Google identity token issuer is not trusted.",
            status_code=401,
        )

    sub = str(claims.get("sub", "")).strip()
    email = normalize_email(str(claims.get("email", "")))
    email_verified = claims.get("email_verified") is True
    if not sub or not email:
        raise GoogleAuthError(
            "GOOGLE_MISSING_CLAIMS",
            "Google token is missing required subject or email claims.",
            status_code=401,
        )
    if not email_verified:
        raise GoogleAuthError(
            "GOOGLE_EMAIL_UNVERIFIED",
            "Google account email address is not verified.",
            status_code=403,
        )

    raw_name = str(claims.get("name") or "").strip()
    fallback_name = email.split("@", 1)[0][:80] or "VeriScope User"
    full_name = " ".join((raw_name or fallback_name).split())[:150]
    if len(full_name) < 2:
        full_name = "VeriScope User"

    picture_raw = str(claims.get("picture") or "").strip()
    picture = picture_raw if picture_raw.startswith("https://") else None

    return VerifiedGoogleIdentity(
        sub=sub,
        email=email,
        email_verified=True,
        full_name=full_name,
        picture=picture,
    )


def exchange_google_auth_code(
    code: str,
    *,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
    timeout_seconds: float = 8.0,
) -> VerifiedGoogleIdentity:
    """Exchange a Google OAuth 2.0 authorization code and verify its returned ID token."""
    if not client_secret or not redirect_uri:
        raise GoogleAuthError(
            "GOOGLE_OAUTH_INCOMPLETE_CONFIG",
            "Authorization code flow requires GOOGLE_CLIENT_SECRET and GOOGLE_REDIRECT_URI.",
            status_code=503,
        )
    try:
        resp = requests.post(
            GOOGLE_TOKEN_ENDPOINT,
            data={
                "code": code.strip(),
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        raise GoogleAuthError(
            "GOOGLE_EXCHANGE_FAILED",
            "Failed to communicate with Google OAuth token endpoint.",
            status_code=503,
        ) from exc

    if resp.status_code != 200:
        raise GoogleAuthError(
            "GOOGLE_CODE_REJECTED",
            "Google authorization code exchange was rejected.",
            status_code=401,
        )

    payload = resp.json()
    raw_id_token = str(payload.get("id_token") or "").strip()
    if not raw_id_token:
        raise GoogleAuthError(
            "GOOGLE_TOKEN_MISSING",
            "Google token exchange did not return an ID token.",
            status_code=401,
        )
    return verify_google_id_token(raw_id_token, client_id=client_id)
