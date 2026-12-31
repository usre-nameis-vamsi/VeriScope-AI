"""Authentication REST endpoints: register, login, current user, and logout."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_current_token_payload, get_current_user
from backend.app.core.config import BackendSettings
from backend.app.core.security import (
    TokenRevocationStore,
    create_access_token,
    hash_password,
    verify_dummy_password,
    verify_password,
)
from backend.app.db.database import get_db
from backend.app.db.models import User
from backend.app.db.repositories import UserRepository
from backend.app.schemas.auth import (
    AuthResponse,
    GoogleAuthRequest,
    GoogleConfigResponse,
    LoginRequest,
    LogoutResponse,
    RegisterRequest,
    UserResponse,
)
from backend.app.schemas.common import ErrorResponse
from backend.app.services.google_oauth import (
    GoogleAuthError,
    exchange_google_auth_code,
    verify_google_id_token,
)

router = APIRouter(prefix="/auth")


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        409: {"model": ErrorResponse, "description": "Email address already registered."},
        422: {"model": ErrorResponse, "description": "Validation or weak-password failure."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Register a new user account",
    description=(
        "Creates a new active user with normalized lowercase email, Argon2 password hashing, "
        "and returns a signed JWT access token. Existing ownerless analysis records are never "
        "reassigned to newly registered accounts."
    ),
)
def register_user(
    request: Request,
    payload: RegisterRequest,
    db: Session = Depends(get_db),
) -> AuthResponse:
    existing = UserRepository.get_by_email(db, payload.email)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )

    password_hash = hash_password(payload.password)
    try:
        user = UserRepository.create_user(
            db,
            full_name=payload.full_name,
            email=payload.email,
            hashed_password=password_hash,
        )
        db.commit()
        db.refresh(user)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        ) from exc

    settings: BackendSettings = request.app.state.settings
    token, expires_in, _ = create_access_token(
        subject=str(user.id),
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
        expires_minutes=settings.jwt_access_token_expire_minutes,
        extra_claims={"email": user.email, "tv": int(user.token_version or 1)},
    )
    return AuthResponse(
        access_token=token,
        token_type="bearer",
        expires_in=expires_in,
        user=UserResponse.model_validate(user),
    )


@router.post(
    "/login",
    response_model=AuthResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Invalid email or password."},
        403: {"model": ErrorResponse, "description": "Account is inactive."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Authenticate and receive a Bearer JWT access token",
    description=(
        "Verifies normalized email and Argon2 password without revealing whether the "
        "email exists on credential failures."
    ),
)
def login_user(
    request: Request,
    payload: LoginRequest,
    db: Session = Depends(get_db),
) -> AuthResponse:
    user = UserRepository.get_by_email(db, payload.email)
    if user is None:
        verify_dummy_password(payload.password)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.hashed_password:
        verify_dummy_password(payload.password)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )

    settings: BackendSettings = request.app.state.settings
    token, expires_in, _ = create_access_token(
        subject=str(user.id),
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
        expires_minutes=settings.jwt_access_token_expire_minutes,
        extra_claims={"email": user.email, "tv": int(user.token_version or 1)},
    )
    return AuthResponse(
        access_token=token,
        token_type="bearer",
        expires_in=expires_in,
        user=UserResponse.model_validate(user),
    )


@router.get(
    "/me",
    response_model=UserResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid, revoked, or expired JWT."},
        503: {"model": ErrorResponse, "description": "Database unavailable."},
    },
    summary="Return the currently authenticated user",
)
def get_authenticated_me(
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    return UserResponse.model_validate(current_user)


@router.post(
    "/logout",
    response_model=LogoutResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing, invalid, revoked, or expired JWT."},
    },
    summary="Revoke the active Bearer access token and log out",
    description=(
        "Revokes the current JWT token ID (`jti`) in the server-side revocation store and "
        "instructs the client to discard its stored Bearer token."
    ),
)
def logout_user(
    request: Request,
    token_payload: dict[str, Any] = Depends(get_current_token_payload),
) -> LogoutResponse:
    revocation_store: TokenRevocationStore | None = getattr(
        request.app.state, "revoked_tokens", None
    )
    jti = token_payload.get("jti")
    exp = token_payload.get("exp")
    if revocation_store is not None and isinstance(jti, str) and isinstance(exp, int):
        revocation_store.revoke(jti, exp)
    return LogoutResponse(
        logged_out=True,
        message="Successfully logged out and revoked the current access token.",
    )


@router.get(
    "/google/config",
    response_model=GoogleConfigResponse,
    summary="Inspect public Google OAuth availability",
    description=(
        "Reports whether GOOGLE_CLIENT_ID is configured on the backend without exposing secrets."
    ),
)
def get_google_oauth_config(request: Request) -> GoogleConfigResponse:
    settings: BackendSettings = request.app.state.settings
    enabled = bool(settings.google_client_id)
    return GoogleConfigResponse(
        enabled=enabled,
        client_id=settings.google_client_id if enabled else None,
        redirect_uri=settings.google_redirect_uri if enabled else None,
        code_flow_enabled=bool(
            enabled and settings.google_client_secret and settings.google_redirect_uri
        ),
        message=(
            "Google Sign-In is configured and available."
            if enabled
            else "Google OAuth is not configured yet (set GOOGLE_CLIENT_ID on the backend)."
        ),
    )


@router.post(
    "/google",
    response_model=AuthResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Invalid or expired Google token."},
        403: {"model": ErrorResponse, "description": "Unverified Google email or inactive account."},
        503: {"model": ErrorResponse, "description": "Google OAuth not configured or verification unavailable."},
    },
    summary="Sign in or sign up using verified Google OAuth identity token",
    description=(
        "Verifies Google token signature, issuer, audience, expiration, and verified email "
        "server-side. Never trusts client-submitted profile fields."
    ),
)
def authenticate_with_google(
    request: Request,
    payload: GoogleAuthRequest,
    db: Session = Depends(get_db),
) -> AuthResponse:
    settings: BackendSettings = request.app.state.settings
    if not settings.google_client_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Google OAuth is not configured on this server. Configure GOOGLE_CLIENT_ID "
                "(and GOOGLE_REDIRECT_URI) in backend environment variables."
            ),
        )

    try:
        if payload.credential:
            identity = verify_google_id_token(
                payload.credential,
                client_id=settings.google_client_id,
            )
        else:
            effective_redirect = settings.google_redirect_uri or ""
            if payload.redirect_uri and settings.google_redirect_uri:
                if payload.redirect_uri.strip().rstrip("/") != settings.google_redirect_uri.strip().rstrip("/"):
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail="OAuth redirect_uri does not match the configured server redirect URI.",
                    )
                effective_redirect = settings.google_redirect_uri
            elif payload.redirect_uri:
                effective_redirect = payload.redirect_uri
            identity = exchange_google_auth_code(
                payload.code or "",
                client_id=settings.google_client_id,
                client_secret=settings.google_client_secret or "",
                redirect_uri=effective_redirect,
            )
    except GoogleAuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    user = UserRepository.get_by_google_sub(db, identity.sub)
    if user is None:
        existing_by_email = UserRepository.get_by_email(db, identity.email)
        if existing_by_email is not None:
            if existing_by_email.google_sub and existing_by_email.google_sub != identity.sub:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="This email is already linked to a different Google identity.",
                )
            user = UserRepository.link_google_account(
                db,
                existing_by_email,
                google_sub=identity.sub,
                avatar_url=identity.picture,
            )
        else:
            user = UserRepository.create_google_user(
                db,
                full_name=identity.full_name,
                email=identity.email,
                google_sub=identity.sub,
                avatar_url=identity.picture,
            )
        db.commit()
        db.refresh(user)
    else:
        if identity.picture and user.google_avatar_url != identity.picture:
            user = UserRepository.link_google_account(
                db,
                user,
                google_sub=identity.sub,
                avatar_url=identity.picture,
            )
            db.commit()
            db.refresh(user)

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )

    token, expires_in, _ = create_access_token(
        subject=str(user.id),
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
        expires_minutes=settings.jwt_access_token_expire_minutes,
        extra_claims={"email": user.email, "tv": int(user.token_version or 1)},
    )
    return AuthResponse(
        access_token=token,
        token_type="bearer",
        expires_in=expires_in,
        user=UserResponse.model_validate(user),
    )
