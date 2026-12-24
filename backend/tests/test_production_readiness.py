"""Phase 7 automated tests for production readiness, config validation, probes, and security."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import BackendSettings, build_settings_from_env
from backend.app.core.logging import redact_sensitive_text
from backend.app.db.database import DatabaseManager
from backend.app.main import create_app
from scripts.reconstruct_datasets import sha256_file

EXPECTED_MODEL_SHA256 = "A733048A109679D3F615A8C4BF317C5FE41B4D64D2AEA2CA2DDEB41DDF6D60A0"


def _valid_prod_settings(tmp_path: Path, **overrides: object) -> BackendSettings:
    db_file = tmp_path / "prod_test.db"
    params: dict[str, object] = {
        "environment": "production",
        "cors_origins": ["https://veriscope.example.com"],
        "jwt_secret_key": "a" * 64,
        "jwt_secret_configured": True,
        "database_url": f"sqlite:///{db_file.as_posix()}",
        "evidence_search_provider": "mock",
        "enable_docs": False,
    }
    params.update(overrides)
    return BackendSettings(**params)  # type: ignore[arg-type]


def test_production_config_rejects_insecure_defaults(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}"

    with pytest.raises(ValueError, match="Wildcard"):
        _valid_prod_settings(tmp_path, cors_origins=["*"])

    with pytest.raises(ValueError, match="Invalid CORS origin"):
        _valid_prod_settings(tmp_path, cors_origins=["veriscope.example.com"])

    with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
        _valid_prod_settings(tmp_path, jwt_secret_configured=False, jwt_secret_key="x" * 64)

    with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
        _valid_prod_settings(tmp_path, jwt_secret_key="short-secret")

    with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
        _valid_prod_settings(tmp_path, jwt_secret_key="REPLACE_WITH_" + "a" * 32)

    with pytest.raises(ValueError, match="DATABASE_URL"):
        _valid_prod_settings(tmp_path, database_url=None)

    with pytest.raises(ValueError, match="DATABASE_URL"):
        _valid_prod_settings(
            tmp_path,
            database_url="postgresql+psycopg://USERNAME:PASSWORD@localhost:5432/veriscope_db",
        )

    valid = _valid_prod_settings(tmp_path, database_url=db_url)
    assert valid.environment == "production"
    assert valid.enable_docs is False


def test_env_aliases_and_redaction(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'alias.sqlite').as_posix()}"
    monkeypatch.delenv("VERISCOPE_ENV", raising=False)
    monkeypatch.delenv("VERISCOPE_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("VERISCOPE_LOG_LEVEL", raising=False)
    monkeypatch.delenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", raising=False)

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://app.veriscope.example/")
    monkeypatch.setenv("LOG_LEVEL", "warning")
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "45")
    monkeypatch.setenv("JWT_SECRET_KEY", "9" * 48)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("VERISCOPE_ENABLE_DOCS", "false")

    cfg = build_settings_from_env()
    assert cfg.environment == "production"
    assert cfg.cors_origins == ["https://app.veriscope.example"]
    assert cfg.log_level == "WARNING"
    assert cfg.jwt_access_token_expire_minutes == 45
    assert cfg.enable_docs is False

    redacted = redact_sensitive_text(
        "Bearer eyJhbGciOiJIUzI1NiJ9.abc.def tvly-secret123 postgresql+psycopg://user:s3cr3t@db:5432/veriscope_db"
    )
    assert "eyJhbGciOiJIUzI1NiJ9" not in redacted
    assert "tvly-secret123" not in redacted
    assert "s3cr3t" not in redacted


def test_liveness_readiness_and_security_headers(tmp_path: Path) -> None:
    cfg = _valid_prod_settings(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404

        for path in ("/health", "/api/v1/health"):
            res = client.get(path)
            assert res.status_code == 200
            body = res.json()
            assert body["status"] == "healthy"
            assert body["model_loaded"] is True
            assert body["database_configured"] is True
            assert body["database_connected"] is True
            assert "sqlite" not in json.dumps(body).lower()

        for path in ("/ready", "/api/v1/ready"):
            res = client.get(path)
            assert res.status_code == 200
            body = res.json()
            assert body["status"] == "ready"
            assert body["checks"] == {
                "model": True,
                "database": True,
                "evidence_provider_initialized": True,
            }
            assert body["evidence_provider_name"] == "mock"
            assert body["evidence_provider_mode"] == "mock"
            assert "tvly" not in json.dumps(body).lower()

        # Verify security response headers on both API and root probes
        api_res = client.get("/api/v1/health")
        assert api_res.headers["X-Content-Type-Options"] == "nosniff"
        assert api_res.headers["X-Frame-Options"] == "DENY"
        assert api_res.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
        assert "no-store" in api_res.headers["Cache-Control"]


def test_readiness_returns_503_when_db_or_model_unavailable(tmp_path: Path) -> None:
    cfg = _valid_prod_settings(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Simulate unreachable database while keeping configured manager
        broken_db = DatabaseManager("postgresql+psycopg://bad:bad@127.0.0.1:1/nonexistent", connect_timeout=1)
        original_db = app.state.db_manager
        app.state.db_manager = broken_db
        try:
            r_ready = client.get("/api/v1/ready")
            assert r_ready.status_code == 503
            payload = r_ready.json()
            assert payload["status"] == "not_ready"
            assert payload["database_configured"] is True
            assert payload["database_connected"] is False
            assert payload["checks"]["database"] is False
            assert "bad:bad" not in json.dumps(payload)

            r_root_ready = client.get("/ready")
            assert r_root_ready.status_code == 503
        finally:
            broken_db.dispose()
            app.state.db_manager = original_db

        # Simulate unloaded model
        original_service = app.state.inference_service
        app.state.inference_service = None
        try:
            r_unloaded = client.get("/api/v1/ready")
            assert r_unloaded.status_code == 503
            assert r_unloaded.json()["checks"]["model"] is False
        finally:
            app.state.inference_service = original_service


def test_cors_allowlist_and_sanitized_production_errors(tmp_path: Path) -> None:
    cfg = _valid_prod_settings(tmp_path, cors_origins=["https://trusted.veriscope.ai"])
    app = create_app(cfg)

    @app.get("/api/v1/_test_crash")
    def _crash() -> None:
        raise RuntimeError("sensitive internal detail postgresql://u:p@host/db")

    with TestClient(app, raise_server_exceptions=False) as client:
        allowed = client.get(
            "/api/v1/health",
            headers={"Origin": "https://trusted.veriscope.ai"},
        )
        assert allowed.headers.get("Access-Control-Allow-Origin") == "https://trusted.veriscope.ai"

        blocked = client.get(
            "/api/v1/health",
            headers={"Origin": "https://evil.example.net"},
        )
        assert "Access-Control-Allow-Origin" not in blocked.headers

        err_res = client.get("/api/v1/_test_crash")
        assert err_res.status_code == 500
        err_json = err_res.json()
        assert err_json["error"]["code"] == "INTERNAL_SERVER_ERROR"
        assert err_json["error"]["details"] is None
        assert "postgresql://" not in json.dumps(err_json)
        assert "sensitive internal detail" not in json.dumps(err_json)


def test_docker_and_production_artifacts_hygiene() -> None:
    required_files = [
        ".dockerignore",
        ".env.example",
        ".env.production.example",
        "backend/Dockerfile",
        "backend/docker-entrypoint.sh",
        "backend/requirements.txt",
        "frontend/Dockerfile",
        "frontend/nginx.conf",
        "docker-compose.yml",
        "docker-compose.external-db.yml",
        "docs/PRODUCTION_DEPLOYMENT.md",
    ]
    for rel in required_files:
        assert (PROJECT_ROOT / rel).is_file(), f"Missing Phase 7 file: {rel}"

    backend_df = (PROJECT_ROOT / "backend/Dockerfile").read_text(encoding="utf-8")
    assert "USER veriscope" in backend_df
    assert "--reload" not in backend_df

    entrypoint = (PROJECT_ROOT / "backend/docker-entrypoint.sh").read_text(encoding="utf-8")
    assert "--reload" not in entrypoint
    assert "alembic upgrade head" in entrypoint

    reqs = (PROJECT_ROOT / "backend/requirements.txt").read_text(encoding="utf-8")
    assert "requests==" in reqs

    nginx_conf = (PROJECT_ROOT / "frontend/nginx.conf").read_text(encoding="utf-8")
    assert "try_files $uri $uri/ /index.html;" in nginx_conf
    assert "location /api/" in nginx_conf
    assert "proxy_pass http://backend:8000;" in nginx_conf

    compose_txt = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "postgres_data:/var/lib/postgresql/data" in compose_txt
    assert "condition: service_healthy" in compose_txt
    assert "5432:5432" not in compose_txt
    assert "./backend/.env" in compose_txt
    assert "http://localhost:8080" in compose_txt
    assert "GOOGLE_CLIENT_ID: ${GOOGLE_CLIENT_ID:-}" not in compose_txt
    assert "GOOGLE_CLIENT_SECRET: ${GOOGLE_CLIENT_SECRET:-}" not in compose_txt
    assert "GOOGLE_REDIRECT_URI: ${GOOGLE_REDIRECT_URI:-}" not in compose_txt

    for env_template in (".env.example", ".env.production.example"):
        content = (PROJECT_ROOT / env_template).read_text(encoding="utf-8")
        assert "tvly-dev-" not in content
        assert "tvly-prod-" not in content

    assert sha256_file(PROJECT_ROOT / "models/binary_baseline/model.joblib") == EXPECTED_MODEL_SHA256
