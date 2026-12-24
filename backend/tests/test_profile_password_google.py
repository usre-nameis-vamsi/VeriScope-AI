"""Phase 7.1 automated backend tests: profile customization, password change, history filters, and Google OAuth."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import BackendSettings
from backend.app.main import create_app
from backend.app.services import google_oauth
from backend.tests.test_db_and_history import _migrate_sqlite_db


def _make_client(tmp_path: Path, **setting_overrides: object) -> TestClient:
    db_file = tmp_path / "phase7_1_test.db"
    db_url = _migrate_sqlite_db(db_file)
    params: dict[str, object] = {
        "database_url": db_url,
        "jwt_secret_key": "test-secret-key-at-least-32-bytes-long-001",
        "jwt_secret_configured": True,
        "evidence_search_provider": "mock",
    }
    params.update(setting_overrides)
    app = create_app(BackendSettings(**params))  # type: ignore[arg-type]
    return TestClient(app)


def _register(client: TestClient, full_name: str, email: str, password: str = "StrongPass123") -> dict:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": full_name, "email": email, "password": password},
    )
    assert res.status_code == 201, res.text
    return res.json()


def test_profile_customization_validation_and_persistence(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        reg = _register(client, "Alex Rivera", "alex@example.com")
        headers = {"Authorization": f"Bearer {reg['access_token']}"}

        # Reject insecure javascript: avatar and invalid phone number
        bad_avatar = client.patch(
            "/api/v1/users/me",
            headers=headers,
            json={"avatar_url": "javascript:alert(1)"},
        )
        assert bad_avatar.status_code == 422

        bad_phone = client.patch(
            "/api/v1/users/me",
            headers=headers,
            json={"phone_number": "abc"},
        )
        assert bad_phone.status_code == 422

        # Reject email mutation
        bad_email = client.patch(
            "/api/v1/users/me",
            headers=headers,
            json={"email": "other@example.com"},
        )
        assert bad_email.status_code == 422

        # Save valid profile customization including PNG data URI avatar
        png_data_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        updated = client.patch(
            "/api/v1/users/me",
            headers=headers,
            json={
                "full_name": "Alex M. Rivera",
                "display_name": "AlexR",
                "phone_number": "+1 555-010-2020",
                "avatar_url": png_data_uri,
            },
        )
        assert updated.status_code == 200, updated.text
        body = updated.json()
        assert body["full_name"] == "Alex M. Rivera"
        assert body["display_name"] == "AlexR"
        assert body["phone_number"] == "+1 555-010-2020"
        assert body["avatar_url"] == png_data_uri
        assert body["auth_provider"] == "local"
        assert body["has_password"] is True
        assert "hashed_password" not in body

        me = client.get("/api/v1/users/me", headers=headers)
        assert me.status_code == 200
        assert me.json()["display_name"] == "AlexR"


def test_password_change_verifies_current_and_revokes_prior_sessions(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        reg = _register(client, "Jordan Lee", "jordan@example.com", "OldPassword123")
        token_session_1 = reg["access_token"]

        # Simulate second browser session logged in before password change
        login2 = client.post(
            "/api/v1/auth/login",
            json={"email": "jordan@example.com", "password": "OldPassword123"},
        )
        assert login2.status_code == 200
        token_session_2 = login2.json()["access_token"]

        # Incorrect current password rejected
        wrong_cur = client.post(
            "/api/v1/users/me/password",
            headers={"Authorization": f"Bearer {token_session_1}"},
            json={
                "current_password": "WrongPassword999",
                "new_password": "NewPassword456",
                "confirm_password": "NewPassword456",
            },
        )
        assert wrong_cur.status_code == 400

        # Weak/mismatching new password rejected
        weak_pw = client.post(
            "/api/v1/users/me/password",
            headers={"Authorization": f"Bearer {token_session_1}"},
            json={
                "current_password": "OldPassword123",
                "new_password": "short",
                "confirm_password": "short",
            },
        )
        assert weak_pw.status_code == 422

        mismatch_pw = client.post(
            "/api/v1/users/me/password",
            headers={"Authorization": f"Bearer {token_session_1}"},
            json={
                "current_password": "OldPassword123",
                "new_password": "NewPassword456",
                "confirm_password": "DifferentPassword456",
            },
        )
        assert mismatch_pw.status_code == 422

        # Successful password change
        ok_change = client.post(
            "/api/v1/users/me/password",
            headers={"Authorization": f"Bearer {token_session_1}"},
            json={
                "current_password": "OldPassword123",
                "new_password": "NewPassword456",
                "confirm_password": "NewPassword456",
            },
        )
        assert ok_change.status_code == 200, ok_change.text
        changed_body = ok_change.json()
        assert changed_body["password_updated"] is True
        assert changed_body["sessions_revoked"] is True
        fresh_token = changed_body["access_token"]

        # Both old tokens MUST now fail with 401 due to token_version increment & revocation
        assert (
            client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {token_session_1}"}).status_code
            == 401
        )
        assert (
            client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {token_session_2}"}).status_code
            == 401
        )

        # Fresh token works
        assert (
            client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {fresh_token}"}).status_code
            == 200
        )

        # Old password rejected, new password works
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"email": "jordan@example.com", "password": "OldPassword123"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"email": "jordan@example.com", "password": "NewPassword456"},
            ).status_code
            == 200
        )


def test_google_oauth_unconfigured_state(tmp_path: Path) -> None:
    with _make_client(tmp_path, google_client_id=None) as client:
        cfg_res = client.get("/api/v1/auth/google/config")
        assert cfg_res.status_code == 200
        cfg = cfg_res.json()
        assert cfg["enabled"] is False
        assert cfg["client_id"] is None

        auth_res = client.post("/api/v1/auth/google", json={"credential": "fake.jwt.token"})
        assert auth_res.status_code == 503


def test_google_oauth_token_verification_creation_and_safe_linking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_claims: dict[str, object] = {}

    def fake_verify(token: str, request_obj: object, audience: str) -> dict[str, object]:
        assert audience == "test-google-client-id.apps.googleusercontent.com"
        if token == "invalid-token":
            raise ValueError("Invalid signature")
        return dict(mock_claims)

    monkeypatch.setattr(google_oauth.google_id_token, "verify_oauth2_token", fake_verify)

    with _make_client(
        tmp_path,
        google_client_id="test-google-client-id.apps.googleusercontent.com",
    ) as client:
        cfg_res = client.get("/api/v1/auth/google/config")
        assert cfg_res.status_code == 200
        assert cfg_res.json()["enabled"] is True

        # 1. Invalid token rejected
        assert client.post("/api/v1/auth/google", json={"credential": "invalid-token"}).status_code == 401

        # 2. Untrusted issuer rejected
        mock_claims.clear()
        mock_claims.update(
            {
                "iss": "https://untrusted.example.com",
                "sub": "g-123",
                "email": "user@example.com",
                "email_verified": True,
                "name": "Google User",
            }
        )
        assert client.post("/api/v1/auth/google", json={"credential": "good-signature-token"}).status_code == 401

        # 3. Unverified email rejected
        mock_claims.update({"iss": "https://accounts.google.com", "email_verified": False})
        assert client.post("/api/v1/auth/google", json={"credential": "good-signature-token"}).status_code == 403

        # 4. First-time verified Google user creates account safely
        mock_claims.update(
            {
                "iss": "https://accounts.google.com",
                "sub": "google-sub-001",
                "email": "FirstGoogle@Example.com",
                "email_verified": True,
                "name": "Sam Patel",
                "picture": "https://lh3.googleusercontent.com/a/sample-avatar",
            }
        )
        first_res = client.post("/api/v1/auth/google", json={"credential": "valid-google-jwt-1"})
        assert first_res.status_code == 200, first_res.text
        first_data = first_res.json()
        assert first_data["user"]["email"] == "firstgoogle@example.com"
        assert first_data["user"]["full_name"] == "Sam Patel"
        assert first_data["user"]["auth_provider"] == "google"
        assert first_data["user"]["email_verified"] is True
        assert first_data["user"]["has_password"] is False

        # Customize user profile and confirm next Google login does NOT overwrite custom edits
        g_headers = {"Authorization": f"Bearer {first_data['access_token']}"}
        client.patch(
            "/api/v1/users/me",
            headers=g_headers,
            json={"full_name": "Samir Custom", "display_name": "SamirP"},
        )
        mock_claims["name"] = "Changed In Google"
        second_res = client.post("/api/v1/auth/google", json={"credential": "valid-google-jwt-2"})
        assert second_res.status_code == 200
        assert second_res.json()["user"]["full_name"] == "Samir Custom"
        assert second_res.json()["user"]["display_name"] == "SamirP"

        # 5. Google-only user can set a local password without current_password
        set_pw = client.post(
            "/api/v1/users/me/password",
            headers={"Authorization": f"Bearer {second_res.json()['access_token']}"},
            json={
                "new_password": "LocalAddedPass123",
                "confirm_password": "LocalAddedPass123",
            },
        )
        assert set_pw.status_code == 200
        assert set_pw.json()["user"]["has_password"] is True
        assert set_pw.json()["user"]["auth_provider"] == "google,local"

        # 6. Safe email linking for existing local account
        _register(client, "Local First", "localfirst@example.com", "LocalPass123")
        mock_claims.clear()
        mock_claims.update(
            {
                "iss": "accounts.google.com",
                "sub": "google-sub-002",
                "email": "localfirst@example.com",
                "email_verified": True,
                "name": "Google Override Attempt",
                "picture": "https://lh3.googleusercontent.com/a/local-avatar",
            }
        )
        linked = client.post("/api/v1/auth/google", json={"credential": "valid-link-jwt"})
        assert linked.status_code == 200
        linked_user = linked.json()["user"]
        assert linked_user["full_name"] == "Local First"
        assert linked_user["auth_provider"] == "google,local"
        assert linked_user["email_verified"] is True

        # 7. Conflicting google_sub for same email rejected
        mock_claims["sub"] = "google-sub-DIFFERENT"
        conflict = client.post("/api/v1/auth/google", json={"credential": "valid-conflict-jwt"})
        assert conflict.status_code == 409


def test_history_filter_accuracy_and_case_normalization(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        reg = _register(client, "Filter Tester", "filter@example.com")
        headers = {"Authorization": f"Bearer {reg['access_token']}"}

        # Create TRUE, FALSE, and UNCERTAIN analyses
        r_true = client.post(
            "/api/v1/predict",
            headers=headers,
            json={
                "statement": (
                    "Barack Obama is only the second Democrat in the last 75 years to win Ohio "
                    "twice with more than 50 percent of the vote."
                ),
                "abstention_threshold": 0.50,
            },
        )
        assert r_true.status_code == 200
        assert r_true.json()["prediction"] == "TRUE"

        r_false = client.post(
            "/api/v1/predict",
            headers=headers,
            json={
                "statement": (
                    "The new health care law will cut $500 billion from Medicare. "
                    "That will hurt the quality of our care."
                ),
                "abstention_threshold": 0.50,
            },
        )
        assert r_false.status_code == 200
        assert r_false.json()["prediction"] == "FALSE"

        r_uncertain = client.post(
            "/api/v1/predict",
            headers=headers,
            json={
                "statement": "The government announced a new economic policy.",
                "abstention_threshold": 0.99,
            },
        )
        assert r_uncertain.status_code == 200
        assert r_uncertain.json()["prediction"] == "UNCERTAIN"

        # Also persist a fact-check report so we confirm separate isolation
        r_fc = client.post(
            "/api/v1/fact-check/analyze",
            headers=headers,
            json={"text": "Unemployment fell below 5 percent in the fourth quarter."},
        )
        assert r_fc.status_code == 200

        all_ml = client.get("/api/v1/history", headers=headers).json()
        assert all_ml["total"] == 3

        for label in ("TRUE", "FALSE", "UNCERTAIN"):
            filtered = client.get(f"/api/v1/history?prediction={label}", headers=headers).json()
            assert filtered["total"] == 1
            assert [item["prediction"] for item in filtered["items"]] == [label]

        # Lowercase param normalized cleanly
        lower_res = client.get("/api/v1/history?prediction=true", headers=headers)
        assert lower_res.status_code == 200
        assert lower_res.json()["total"] == 1

        # Invalid filter rejected cleanly
        bad_filter = client.get("/api/v1/history?prediction=SUPPORTED", headers=headers)
        assert bad_filter.status_code == 422


def test_password_update_persists_across_logout_relogin_and_preserves_google_oauth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_verify(token: str, request_obj: object, audience: str) -> dict[str, object]:
        return {
            "iss": "https://accounts.google.com",
            "sub": "google-sub-pw-preserve",
            "email": "pw.persist@example.com",
            "email_verified": True,
            "name": "PW Persist User",
            "picture": "https://lh3.googleusercontent.com/a/pw-persist",
        }

    monkeypatch.setattr(google_oauth.google_id_token, "verify_oauth2_token", fake_verify)

    db_file = tmp_path / "pw_persist_reopen.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        database_url=db_url,
        jwt_secret_key="test-secret-key-at-least-32-bytes-long-002",
        jwt_secret_configured=True,
        google_client_id="test-google-client-id.apps.googleusercontent.com",
        evidence_search_provider="mock",
    )

    with TestClient(create_app(settings)) as client:
        reg = _register(client, "PW Persist", "pw.persist@example.com", "InitialPass123")
        tok1 = reg["access_token"]

        # Link Google account before password change
        google_res = client.post("/api/v1/auth/google", json={"credential": "mock.google.jwt"})
        assert google_res.status_code == 200

        # Incorrect current password does not alter stored hash
        bad_change = client.post(
            "/api/v1/users/me/password",
            headers={"Authorization": f"Bearer {tok1}"},
            json={
                "current_password": "WrongInitial999",
                "new_password": "UpdatedPass456",
                "confirm_password": "UpdatedPass456",
            },
        )
        assert bad_change.status_code == 400

        # Update password with valid current password
        ok_change = client.post(
            "/api/v1/users/me/password",
            headers={"Authorization": f"Bearer {tok1}"},
            json={
                "current_password": "InitialPass123",
                "new_password": "UpdatedPass456",
                "confirm_password": "UpdatedPass456",
            },
        )
        assert ok_change.status_code == 200
        tok2 = ok_change.json()["access_token"]

        # Logout
        assert (
            client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {tok2}"}).status_code
            == 200
        )

    # Fresh app instance simulating container restart / fresh session
    with TestClient(create_app(settings)) as fresh_client:
        assert (
            fresh_client.post(
                "/api/v1/auth/login",
                json={"email": "pw.persist@example.com", "password": "InitialPass123"},
            ).status_code
            == 401
        )
        new_login = fresh_client.post(
            "/api/v1/auth/login",
            json={"email": "pw.persist@example.com", "password": "UpdatedPass456"},
        )
        assert new_login.status_code == 200

        # Google OAuth login still succeeds cleanly after password change
        google_after = fresh_client.post(
            "/api/v1/auth/google",
            json={"credential": "mock.google.jwt"},
        )
        assert google_after.status_code == 200
        assert google_after.json()["user"]["auth_provider"] == "google,local"


def test_profile_and_avatar_upload_persist_across_sessions_and_enforce_ownership(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "profile_avatar_persist.db"
    db_url = _migrate_sqlite_db(db_file)
    settings = BackendSettings(
        database_url=db_url,
        jwt_secret_key="test-secret-key-at-least-32-bytes-long-003",
        jwt_secret_configured=True,
        evidence_search_provider="mock",
    )
    valid_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00"
        b"\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    with TestClient(create_app(settings)) as client:
        user_a = _register(client, "User Alpha", "alpha@example.com", "AlphaPass123")
        user_b = _register(client, "User Beta", "beta@example.com", "BetaPass123")
        headers_a = {"Authorization": f"Bearer {user_a['access_token']}"}
        headers_b = {"Authorization": f"Bearer {user_b['access_token']}"}

        # Reject blob URL and non-image spoofed upload
        blob_res = client.patch(
            "/api/v1/users/me",
            headers=headers_a,
            json={"avatar_url": "blob:http://localhost:8080/temp-object-id"},
        )
        assert blob_res.status_code == 422

        fake_img = client.post(
            "/api/v1/users/me/avatar",
            headers=headers_a,
            files={"file": ("evil.png", b"not-a-real-png-header", "image/png")},
        )
        assert fake_img.status_code == 422

        # Update profile details + upload real PNG avatar for User A
        patch_res = client.patch(
            "/api/v1/users/me",
            headers=headers_a,
            json={
                "full_name": "Alpha Persisted",
                "display_name": "AlphaP",
                "phone_number": "+1 555-888-9999",
            },
        )
        assert patch_res.status_code == 200

        upload_res = client.post(
            "/api/v1/users/me/avatar",
            headers=headers_a,
            files={"file": ("avatar.png", valid_png, "image/png")},
        )
        assert upload_res.status_code == 200, upload_res.text
        avatar_url = upload_res.json()["avatar_url"]
        assert avatar_url is not None
        assert avatar_url.startswith(f"/api/v1/users/{user_a['user']['id']}/avatar?v=")

        # Cross-user isolation: User B updating/deleting their own profile does not touch User A
        client.patch("/api/v1/users/me", headers=headers_b, json={"display_name": "BetaOnly"})
        assert client.delete("/api/v1/users/me/avatar", headers=headers_b).status_code == 200

        # Unauthenticated upload blocked
        assert (
            client.post(
                "/api/v1/users/me/avatar",
                files={"file": ("avatar.png", valid_png, "image/png")},
            ).status_code
            == 401
        )

        # Logout User A
        assert (
            client.post("/api/v1/auth/logout", headers=headers_a).status_code == 200
        )

    # Fresh app instance & fresh login for User A -> all details and avatar URL/bytes persist
    with TestClient(create_app(settings)) as fresh_client:
        login_a = fresh_client.post(
            "/api/v1/auth/login",
            json={"email": "alpha@example.com", "password": "AlphaPass123"},
        )
        assert login_a.status_code == 200
        login_user = login_a.json()["user"]
        assert login_user["full_name"] == "Alpha Persisted"
        assert login_user["display_name"] == "AlphaP"
        assert login_user["phone_number"] == "+1 555-888-9999"
        assert login_user["avatar_url"] == avatar_url

        me_a = fresh_client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {login_a.json()['access_token']}"},
        )
        assert me_a.status_code == 200
        assert me_a.json()["avatar_url"] == avatar_url

        img_res = fresh_client.get(avatar_url)
        assert img_res.status_code == 200
        assert img_res.headers["content-type"].startswith("image/png")
        assert img_res.content == valid_png

        # Delete avatar removes stored bytes cleanly
        del_res = fresh_client.delete(
            "/api/v1/users/me/avatar",
            headers={"Authorization": f"Bearer {login_a.json()['access_token']}"},
        )
        assert del_res.status_code == 200
        assert del_res.json()["avatar_url"] is None
        assert fresh_client.get(avatar_url).status_code == 404
