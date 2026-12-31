"""Comprehensive Phase 5 tests for JWT auth, Argon2 security, profiles, and user-scoped history."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.app.core.config import BackendSettings
from backend.app.core.security import verify_password
from backend.app.db.database import DatabaseManager
from backend.app.db.models import AnalysisHistory, User
from backend.app.main import create_app
from backend.tests.test_db_and_history import _migrate_sqlite_db

TEST_JWT_SECRET = "test-only-veriscope-jwt-secret-key-minimum-32-chars"


@pytest.fixture
def auth_env(tmp_path: Path):
    db_file = tmp_path / "veriscope_auth_test.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        environment="development",
        database_url=db_url,
        jwt_secret_key=TEST_JWT_SECRET,
        jwt_secret_configured=True,
        jwt_algorithm="HS256",
        jwt_access_token_expire_minutes=60,
        rate_limit_fact_check_batch_max=20,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, db_url, settings


def _register_and_headers(
    client: TestClient,
    *,
    full_name: str,
    email: str,
    password: str = "ValidPass123",
) -> tuple[dict, dict[str, str]]:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": full_name, "email": email, "password": password},
    )
    assert res.status_code == 201, res.text
    body = res.json()
    return body, {"Authorization": f"Bearer {body['access_token']}"}


def test_registration_duplicate_email_normalization_and_password_hashing(auth_env) -> None:
    client, db_url, _ = auth_env
    res = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Alex Rivera",
            "email": "  Alex.Rivera@Example.COM ",
            "password": "StrongPassword123",
        },
    )
    assert res.status_code == 201
    body = res.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "alex.rivera@example.com"
    assert "hashed_password" not in body["user"]

    # Password stored as Argon2 hash, never plaintext
    manager = DatabaseManager(db_url)
    session = manager.get_session()
    try:
        user_row = session.scalars(
            select(User).where(User.email == "alex.rivera@example.com")
        ).first()
        assert user_row is not None
        assert user_row.hashed_password != "StrongPassword123"
        assert user_row.hashed_password.startswith("$argon2")
        assert verify_password("StrongPassword123", user_row.hashed_password) is True
        assert verify_password("WrongPassword123", user_row.hashed_password) is False
    finally:
        session.close()
        manager.dispose()

    # Duplicate normalized email rejected with 409
    dup = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Duplicate User",
            "email": "alex.rivera@example.com",
            "password": "AnotherPassword123",
        },
    )
    assert dup.status_code == 409


def test_invalid_email_and_weak_password_validation(auth_env) -> None:
    client, _, _ = auth_env
    bad_email = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Test User", "email": "not-an-email", "password": "ValidPass123"},
    )
    assert bad_email.status_code == 422

    weak_pw = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Test User", "email": "user@example.com", "password": "short"},
    )
    assert weak_pw.status_code == 422


def test_login_success_and_credential_rejection_without_enumeration(auth_env) -> None:
    client, _, _ = auth_env
    _register_and_headers(
        client,
        full_name="Jordan Lee",
        email="jordan@example.com",
        password="ValidPassword9",
    )

    ok_login = client.post(
        "/api/v1/auth/login",
        json={"email": "JORDAN@example.com", "password": "ValidPassword9"},
    )
    assert ok_login.status_code == 200
    assert ok_login.json()["user"]["email"] == "jordan@example.com"
    assert ok_login.json()["access_token"]

    bad_pw = client.post(
        "/api/v1/auth/login",
        json={"email": "jordan@example.com", "password": "WrongPassword9"},
    )
    unknown_email = client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.com", "password": "WrongPassword9"},
    )
    assert bad_pw.status_code == 401
    assert unknown_email.status_code == 401
    assert bad_pw.json()["error"]["message"] == unknown_email.json()["error"]["message"]


def test_token_rejection_missing_invalid_expired_and_logout_revocation(auth_env) -> None:
    client, _, settings = auth_env
    auth_body, headers = _register_and_headers(
        client, full_name="Morgan Cruz", email="morgan@example.com"
    )
    user_id = auth_body["user"]["id"]

    # Missing token rejection
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.get("/api/v1/users/me").status_code == 401
    assert client.get("/api/v1/history").status_code == 401

    # Invalid / tampered token rejection
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": "Bearer not.a.valid.jwt"}).status_code
        == 401
    )

    # Expired token rejection
    past = datetime.now(timezone.utc) - timedelta(minutes=10)
    expired_token = jwt.encode(
        {
            "sub": user_id,
            "type": "access",
            "jti": str(uuid.uuid4()),
            "iat": int((past - timedelta(minutes=5)).timestamp()),
            "exp": int(past.timestamp()),
        },
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    expired_res = client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_token}"}
    )
    assert expired_res.status_code == 401
    assert "expired" in expired_res.json()["error"]["message"].lower()

    # Valid current-user endpoint
    me_res = client.get("/api/v1/auth/me", headers=headers)
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "morgan@example.com"

    # Logout revokes active JWT
    logout_res = client.post("/api/v1/auth/logout", headers=headers)
    assert logout_res.status_code == 200
    assert logout_res.json()["logged_out"] is True

    after_logout = client.get("/api/v1/auth/me", headers=headers)
    assert after_logout.status_code == 401


def test_profile_retrieval_and_restricted_update(auth_env) -> None:
    client, _, _ = auth_env
    _, headers = _register_and_headers(
        client, full_name="Taylor Kim", email="taylor@example.com"
    )

    profile = client.get("/api/v1/users/me", headers=headers)
    assert profile.status_code == 200
    assert profile.json()["full_name"] == "Taylor Kim"
    assert profile.json()["is_active"] is True
    assert "hashed_password" not in profile.json()

    updated = client.patch(
        "/api/v1/users/me", headers=headers, json={"full_name": "Taylor M. Kim"}
    )
    assert updated.status_code == 200
    assert updated.json()["full_name"] == "Taylor M. Kim"

    # Email and password changes are disallowed via profile PATCH
    disallowed = client.patch(
        "/api/v1/users/me",
        headers=headers,
        json={"full_name": "Taylor M. Kim", "email": "hacked@example.com"},
    )
    assert disallowed.status_code == 422


def test_ownership_isolation_predictions_and_anonymous_policy(auth_env) -> None:
    client, db_url, _ = auth_env

    # 1. Anonymous prediction compatibility BEFORE registering users
    anon_single = client.post(
        "/api/v1/predict",
        json={
            "statement": "Anonymous public claim about state highway spending.",
            "include_explanation": False,
        },
    )
    assert anon_single.status_code == 200
    anon_body = anon_single.json()
    assert anon_body["persisted"] is True
    assert anon_body["user_id"] is None
    anon_id = anon_body["analysis_id"]

    # 2. Register User A and User B
    user_a, headers_a = _register_and_headers(
        client, full_name="User Alpha", email="alpha@example.com"
    )
    _, headers_b = _register_and_headers(
        client, full_name="User Beta", email="beta@example.com"
    )

    # 3. Authenticated single prediction for User A
    auth_single = client.post(
        "/api/v1/predict",
        headers=headers_a,
        json={
            "statement": "The state education budget grew by five percent.",
            "include_explanation": True,
        },
    )
    assert auth_single.status_code == 200
    a_single_body = auth_single.json()
    assert a_single_body["persisted"] is True
    assert a_single_body["user_id"] == user_a["user"]["id"]
    a_id = a_single_body["analysis_id"]

    # 4. Authenticated batch prediction for User A
    auth_batch = client.post(
        "/api/v1/predict/batch",
        headers=headers_a,
        json={
            "statements": [
                "Municipal water testing passed annual benchmarks.",
                "   ",
            ],
            "include_explanation": False,
        },
    )
    assert auth_batch.status_code == 200
    batch_body = auth_batch.json()
    assert batch_body["persisted_count"] == 1
    assert batch_body["results"][0]["result"]["user_id"] == user_a["user"]["id"]
    assert batch_body["results"][1]["result"]["status"] == "invalid_input"
    assert batch_body["results"][1]["result"]["persisted"] is False

    # 5. User A sees only their 2 records; anonymous record is NEVER assigned or shown
    hist_a = client.get("/api/v1/history", headers=headers_a)
    assert hist_a.status_code == 200
    assert hist_a.json()["total"] == 2
    assert all(item["user_id"] == user_a["user"]["id"] for item in hist_a.json()["items"])

    # 6. User B sees 0 records
    hist_b = client.get("/api/v1/history", headers=headers_b)
    assert hist_b.status_code == 200
    assert hist_b.json()["total"] == 0

    # 7. Cross-user access, deletion, and feedback return 404 (not 403, avoiding enumeration)
    assert client.get(f"/api/v1/history/{a_id}", headers=headers_b).status_code == 404
    assert client.delete(f"/api/v1/history/{a_id}", headers=headers_b).status_code == 404
    assert (
        client.post(
            f"/api/v1/history/{a_id}/feedback",
            headers=headers_b,
            json={"feedback_type": "helpful"},
        ).status_code
        == 404
    )

    # 8. Anonymous record remains ownerless in DB and returns 404 via user-scoped history routes
    assert client.get(f"/api/v1/history/{anon_id}", headers=headers_a).status_code == 404
    assert client.delete(f"/api/v1/history/{anon_id}", headers=headers_a).status_code == 404
    assert (
        client.post(
            f"/api/v1/history/{anon_id}/feedback",
            headers=headers_a,
            json={"feedback_type": "not_helpful"},
        ).status_code
        == 404
    )

    manager = DatabaseManager(db_url)
    session = manager.get_session()
    try:
        anon_row = session.get(AnalysisHistory, uuid.UUID(anon_id))
        assert anon_row is not None
        assert anon_row.user_id is None
        # User A's record survived User B's failed delete
        a_row = session.get(AnalysisHistory, uuid.UUID(a_id))
        assert a_row is not None
    finally:
        session.close()
        manager.dispose()


def test_phase852_fact_check_anonymous_and_token_authorization_policy(auth_env) -> None:
    client, _, settings = auth_env
    _, headers_a = _register_and_headers(
        client,
        full_name="Policy Owner",
        email="policy.a@example.com",
    )
    _, headers_b = _register_and_headers(
        client,
        full_name="Other User",
        email="policy.b@example.com",
    )

    # 1. Anonymous analyze and batch are allowed without persistence and never attributed to a user
    anon_fc = client.post(
        "/api/v1/fact-check/analyze",
        json={"text": "The Earth revolves around the Sun.", "include_ml_comparison": False},
    )
    assert anon_fc.status_code == 200
    assert anon_fc.json()["persisted"] is False
    assert anon_fc.json()["user_id"] is None

    anon_batch = client.post(
        "/api/v1/fact-check/batch",
        json={"items": ["The Earth is flat."], "include_ml_comparison": False},
    )
    assert anon_batch.status_code == 200
    assert anon_batch.json()["persisted_count"] == 0

    # 2. Private history & deletion routes block anonymous access
    assert client.get("/api/v1/fact-check/history").status_code == 401
    fake_id = str(uuid.uuid4())
    assert client.get(f"/api/v1/fact-check/history/{fake_id}").status_code == 401
    assert client.delete(f"/api/v1/fact-check/history/{fake_id}").status_code == 401

    # 3. Invalid scheme, invalid JWT, and expired JWT are always rejected with 401 (even on public analyze/batch)
    expired_payload = {
        "sub": str(uuid.uuid4()),
        "jti": str(uuid.uuid4()),
        "tv": 1,
        "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
    }
    expired_jwt = jwt.encode(
        expired_payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm
    )
    for bad_hdrs in (
        {"Authorization": "Token not-bearer"},
        {"Authorization": "Bearer invalid.jwt.value"},
        {"Authorization": f"Bearer {expired_jwt}"},
    ):
        assert client.post(
            "/api/v1/fact-check/analyze",
            headers=bad_hdrs,
            json={"text": "The Earth revolves around the Sun."},
        ).status_code == 401
        assert client.post(
            "/api/v1/fact-check/batch",
            headers=bad_hdrs,
            json={"items": ["The Earth is flat."]},
        ).status_code == 401
        assert client.get("/api/v1/fact-check/history", headers=bad_hdrs).status_code == 401

    # 4. Cross-user report access and deletion return 404, preserving owner's record
    saved = client.post(
        "/api/v1/fact-check/analyze",
        headers=headers_a,
        json={"text": "The Earth is flat.", "include_ml_comparison": False},
    )
    assert saved.status_code == 200
    report_id = saved.json()["report_id"]
    assert report_id is not None

    assert client.get(f"/api/v1/fact-check/history/{report_id}", headers=headers_b).status_code == 404
    assert client.delete(f"/api/v1/fact-check/history/{report_id}", headers=headers_b).status_code == 404
    assert client.get(f"/api/v1/fact-check/history/{report_id}", headers=headers_a).status_code == 200
