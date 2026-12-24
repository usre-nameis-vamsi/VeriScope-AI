"""Phase 7.2 backend tests: persistent support notes (ownership & validation) and avatar priority."""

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


def _make_client(tmp_path: Path, **overrides: object) -> TestClient:
    db_url = _migrate_sqlite_db(tmp_path / "phase7_2_test.db")
    params: dict[str, object] = {
        "database_url": db_url,
        "jwt_secret_key": "phase72-test-secret-key-min-32-chars-ok",
        "jwt_secret_configured": True,
        "evidence_search_provider": "mock",
    }
    params.update(overrides)
    return TestClient(create_app(BackendSettings(**params)))  # type: ignore[arg-type]


def _register_user(client: TestClient, full_name: str, email: str) -> dict:
    res = client.post(
        "/api/v1/auth/register",
        json={"full_name": full_name, "email": email, "password": "StrongPassword123"},
    )
    assert res.status_code == 201, res.text
    return res.json()


def test_support_note_crud_validation_and_user_ownership(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # Unauthenticated requests rejected
        assert client.get("/api/v1/support/notes").status_code == 401
        assert (
            client.post(
                "/api/v1/support/notes",
                json={"topic": "General Question", "message": "Test note"},
            ).status_code
            == 401
        )

        user_a = _register_user(client, "User Alpha", "alpha@example.com")
        user_b = _register_user(client, "User Beta", "beta@example.com")
        headers_a = {"Authorization": f"Bearer {user_a['access_token']}"}
        headers_b = {"Authorization": f"Bearer {user_b['access_token']}"}

        # Validation rejects empty/whitespace and >2000-char messages
        assert (
            client.post(
                "/api/v1/support/notes",
                headers=headers_a,
                json={"topic": "General Question", "message": "   "},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/support/notes",
                headers=headers_a,
                json={"topic": "General Question", "message": "x" * 2001},
            ).status_code
            == 422
        )

        # User A saves a note
        created = client.post(
            "/api/v1/support/notes",
            headers=headers_a,
            json={"topic": "Fact-Check Evidence", "message": "Why was WHO listed as primary?"},
        )
        assert created.status_code == 201, created.text
        note = created.json()
        note_id = note["id"]
        assert note["topic"] == "Fact-Check Evidence"
        assert note["message"] == "Why was WHO listed as primary?"
        assert note["user_id"] == user_a["user"]["id"]

        # User A sees it; User B sees empty list and cannot delete User A's note (404)
        list_a = client.get("/api/v1/support/notes", headers=headers_a)
        assert list_a.status_code == 200
        assert list_a.json()["total"] == 1
        assert list_a.json()["items"][0]["id"] == note_id

        list_b = client.get("/api/v1/support/notes", headers=headers_b)
        assert list_b.status_code == 200
        assert list_b.json()["total"] == 0

        del_b = client.delete(f"/api/v1/support/notes/{note_id}", headers=headers_b)
        assert del_b.status_code == 404

        # User A still has the note and can delete it permanently
        del_a = client.delete(f"/api/v1/support/notes/{note_id}", headers=headers_a)
        assert del_a.status_code == 200
        assert del_a.json()["deleted"] is True

        list_a_after = client.get("/api/v1/support/notes", headers=headers_a)
        assert list_a_after.json()["total"] == 0


def test_google_avatar_preserved_separately_from_custom_uploaded_avatar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims = {
        "iss": "https://accounts.google.com",
        "sub": "google-avatar-sub-1",
        "email": "gavatar@example.com",
        "email_verified": True,
        "name": "Maya Lin",
        "picture": "https://lh3.googleusercontent.com/a/google-pic-v1",
    }

    monkeypatch.setattr(
        google_oauth.google_id_token,
        "verify_oauth2_token",
        lambda token, req, audience: dict(claims),
    )

    with _make_client(tmp_path, google_client_id="client-123.apps.googleusercontent.com") as client:
        first = client.post("/api/v1/auth/google", json={"credential": "valid-google-token-1"})
        assert first.status_code == 200, first.text
        user_1 = first.json()["user"]
        assert user_1["avatar_url"] is None
        assert user_1["google_avatar_url"] == "https://lh3.googleusercontent.com/a/google-pic-v1"

        headers = {"Authorization": f"Bearer {first.json()['access_token']}"}
        custom_png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        patched = client.patch("/api/v1/users/me", headers=headers, json={"avatar_url": custom_png})
        assert patched.status_code == 200
        assert patched.json()["avatar_url"] == custom_png
        assert patched.json()["google_avatar_url"] == "https://lh3.googleusercontent.com/a/google-pic-v1"

        # Subsequent Google sign-in refreshes google_avatar_url without clobbering custom avatar_url
        claims["picture"] = "https://lh3.googleusercontent.com/a/google-pic-v2"
        second = client.post("/api/v1/auth/google", json={"credential": "valid-google-token-2"})
        assert second.status_code == 200
        user_2 = second.json()["user"]
        assert user_2["avatar_url"] == custom_png
        assert user_2["google_avatar_url"] == "https://lh3.googleusercontent.com/a/google-pic-v2"

        # Clearing custom avatar preserves google_avatar_url so UI cleanly falls back to Google photo
        cleared = client.patch("/api/v1/users/me", headers=headers, json={"avatar_url": None})
        assert cleared.status_code == 200
        assert cleared.json()["avatar_url"] is None
        assert cleared.json()["google_avatar_url"] == "https://lh3.googleusercontent.com/a/google-pic-v2"
