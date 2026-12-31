"""Automated database, Alembic migration, and history API tests using an isolated temp DB."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from backend.app.core.config import BackendSettings
from backend.app.db.database import DatabaseManager
from backend.app.db.models import AnalysisFeedback, AnalysisHistory
from backend.app.db.repositories import AnalysisRepository
from backend.app.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"


def _make_alembic_config(db_url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def _migrate_sqlite_db(db_path: Path) -> str:
    db_url = f"sqlite:///{db_path.as_posix()}"
    command.upgrade(_make_alembic_config(db_url), "head")
    return db_url


@pytest.fixture
def isolated_db_url(tmp_path: Path) -> str:
    db_file = tmp_path / "veriscope_test.db"
    return _migrate_sqlite_db(db_file)


@pytest.fixture
def db_client(isolated_db_url: str):
    settings = BackendSettings(
        environment="development",
        database_url=isolated_db_url,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_alembic_upgrade_downgrade_and_reupgrade(tmp_path: Path) -> None:
    db_file = tmp_path / "alembic_cycle.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    cfg = _make_alembic_config(db_url)

    command.upgrade(cfg, "head")
    manager = DatabaseManager(db_url)
    assert manager.engine is not None
    inspector = inspect(manager.engine)
    assert set(inspector.get_table_names()) >= {
        "users",
        "analysis_history",
        "analysis_feedback",
        "fact_check_reports",
        "extracted_claims",
        "retrieved_evidence",
        "evidence_assessments",
    }
    user_cols = {col["name"] for col in inspector.get_columns("users")}
    assert {
        "id",
        "full_name",
        "email",
        "hashed_password",
        "is_active",
        "created_at",
        "updated_at",
    }.issubset(user_cols)
    history_cols = {col["name"] for col in inspector.get_columns("analysis_history")}
    assert {
        "id",
        "user_id",
        "statement",
        "prediction",
        "true_probability",
        "false_probability",
        "confidence",
        "abstained",
        "abstention_reason",
        "model_version",
        "explanation",
        "created_at",
    }.issubset(history_cols)
    feedback_cols = {col["name"] for col in inspector.get_columns("analysis_feedback")}
    assert {"id", "analysis_id", "feedback_type", "comment", "created_at"}.issubset(feedback_cols)
    manager.dispose()

    command.downgrade(cfg, "base")
    manager2 = DatabaseManager(db_url)
    assert manager2.engine is not None
    inspector2 = inspect(manager2.engine)
    assert "users" not in inspector2.get_table_names()
    assert "analysis_history" not in inspector2.get_table_names()
    assert "analysis_feedback" not in inspector2.get_table_names()
    assert "fact_check_reports" not in inspector2.get_table_names()
    manager2.dispose()

    command.upgrade(cfg, "head")
    manager3 = DatabaseManager(db_url)
    assert manager3.engine is not None
    assert "analysis_history" in inspect(manager3.engine).get_table_names()
    manager3.dispose()


def test_database_manager_connection_and_constraints(isolated_db_url: str) -> None:
    manager = DatabaseManager(isolated_db_url)
    ok, err = manager.check_connection()
    assert ok is True
    assert err is None

    session = manager.get_session()
    try:
        bad_row = AnalysisHistory(
            statement="Constraint check test",
            prediction="INVALID_LABEL",
            true_probability=0.5,
            false_probability=0.5,
            confidence=0.5,
            abstained=False,
            model_version="test_v1",
        )
        session.add(bad_row)
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()
    finally:
        session.close()
        manager.dispose()


def _auth_headers(client: TestClient, email: str = "phase4_owner@example.com") -> dict[str, str]:
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Phase Four Tester",
            "email": email,
            "password": "TestPassword123",
        },
    )
    assert reg.status_code == 201, reg.text
    return {"Authorization": f"Bearer {reg.json()['access_token']}"}


def test_single_predict_persistence_and_history_lifecycle(db_client: TestClient) -> None:
    health = db_client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["database_configured"] is True
    assert health.json()["database_connected"] is True

    headers = _auth_headers(db_client, "single_lifecycle@example.com")

    # Classified prediction
    pred_res = db_client.post(
        "/api/v1/predict",
        headers=headers,
        json={
            "statement": "The state budget allocation increased by four percent this fiscal year.",
            "include_explanation": True,
            "abstention_threshold": 0.50,
        },
    )
    assert pred_res.status_code == 200
    pred_body = pred_res.json()
    assert pred_body["persisted"] is True
    assert pred_body["persistence_error"] is None
    assert pred_body["analysis_id"] is not None
    first_id = pred_body["analysis_id"]

    # Abstained prediction persistence
    abst_res = db_client.post(
        "/api/v1/predict",
        headers=headers,
        json={
            "statement": "Taxes increased last year in some municipalities.",
            "include_explanation": False,
            "abstention_threshold": 0.99,
        },
    )
    assert abst_res.status_code == 200
    abst_body = abst_res.json()
    assert abst_body["prediction"] == "UNCERTAIN"
    assert abst_body["abstained"] is True
    assert abst_body["persisted"] is True
    second_id = abst_body["analysis_id"]

    # List history newest-first with pagination
    list_res = db_client.get("/api/v1/history?page=1&page_size=1", headers=headers)
    assert list_res.status_code == 200
    list_body = list_res.json()
    assert list_body["total"] == 2
    assert list_body["total_pages"] == 2
    assert len(list_body["items"]) == 1
    assert list_body["items"][0]["id"] == second_id

    # Filter by prediction=UNCERTAIN
    filtered_res = db_client.get("/api/v1/history?prediction=UNCERTAIN", headers=headers)
    assert filtered_res.status_code == 200
    filtered_body = filtered_res.json()
    assert filtered_body["total"] == 1
    assert filtered_body["items"][0]["id"] == second_id

    # Submit helpful feedback on first analysis
    fb_res = db_client.post(
        f"/api/v1/history/{first_id}/feedback",
        headers=headers,
        json={"feedback_type": "helpful", "comment": "Useful statistical term weights."},
    )
    assert fb_res.status_code == 201
    fb_body = fb_res.json()
    assert fb_body["analysis_id"] == first_id
    assert fb_body["feedback_type"] == "helpful"

    # Detail retrieval includes stored explanation and feedback
    detail_res = db_client.get(f"/api/v1/history/{first_id}", headers=headers)
    assert detail_res.status_code == 200
    detail_body = detail_res.json()
    assert detail_body["explanation"] is not None
    assert detail_body["explanation"]["available"] is True
    assert len(detail_body["feedback_items"]) == 1

    # Delete cascades feedback and removes detail
    del_res = db_client.delete(f"/api/v1/history/{first_id}", headers=headers)
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert del_res.json()["deletion_policy"] == "cascade_delete_feedback"

    missing_res = db_client.get(f"/api/v1/history/{first_id}", headers=headers)
    assert missing_res.status_code == 404


def test_batch_predict_persists_valid_items_only(db_client: TestClient) -> None:
    headers = _auth_headers(db_client, "batch_lifecycle@example.com")
    res = db_client.post(
        "/api/v1/predict/batch",
        headers=headers,
        json={
            "statements": [
                "The unemployment rate fell in three consecutive quarters.",
                "   ",
                "Congress passed a bipartisan infrastructure bill last month.",
            ],
            "include_explanation": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total_requested"] == 3
    assert body["invalid_count"] == 1
    assert body["persisted_count"] == 2

    items = body["results"]
    assert items[0]["index"] == 0
    assert items[0]["result"]["persisted"] is True
    assert items[0]["result"]["analysis_id"] is not None

    assert items[1]["index"] == 1
    assert items[1]["result"]["status"] == "invalid_input"
    assert items[1]["result"]["persisted"] is False
    assert items[1]["result"]["analysis_id"] is None

    assert items[2]["index"] == 2
    assert items[2]["result"]["persisted"] is True
    assert items[2]["result"]["analysis_id"] is not None

    hist = db_client.get("/api/v1/history", headers=headers).json()
    assert hist["total"] == 2


def test_feedback_foreign_key_missing_analysis_returns_404(db_client: TestClient) -> None:
    headers = _auth_headers(db_client, "fk_missing@example.com")
    unknown_id = str(uuid.uuid4())
    res = db_client.post(
        f"/api/v1/history/{unknown_id}/feedback",
        headers=headers,
        json={"feedback_type": "not_helpful", "comment": "Orphan target"},
    )
    assert res.status_code == 404


def test_database_unconfigured_behavior() -> None:
    app = create_app(BackendSettings(environment="development", database_url=None))
    with TestClient(app) as client:
        health = client.get("/api/v1/health").json()
        assert health["database_configured"] is False
        assert health["database_connected"] is False

        pred = client.post(
            "/api/v1/predict",
            json={"statement": "Schools received state funding.", "include_explanation": False},
        )
        assert pred.status_code == 200
        assert pred.json()["persisted"] is False
        assert pred.json()["analysis_id"] is None
        assert "not configured" in pred.json()["persistence_error"].lower()

        hist = client.get("/api/v1/history")
        assert hist.status_code == 503


def test_database_transaction_failure_does_not_claim_saved(
    isolated_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(BackendSettings(environment="development", database_url=isolated_db_url))

    def _raise_db_error(*_args, **_kwargs):
        raise SQLAlchemyError("Simulated database outage")

    with TestClient(app) as client:
        headers = _auth_headers(client, "tx_fail@example.com")
        monkeypatch.setattr(AnalysisRepository, "save_analysis", _raise_db_error)
        res = client.post(
            "/api/v1/predict",
            headers=headers,
            json={"statement": "Federal highway grants increased this year."},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["persisted"] is False
        assert body["analysis_id"] is None
        assert "failed" in body["persistence_error"].lower()

        monkeypatch.undo()
        hist = client.get("/api/v1/history", headers=headers).json()
        assert hist["total"] == 0


def test_repository_feedback_retrieval(isolated_db_url: str) -> None:
    manager = DatabaseManager(isolated_db_url)
    session = manager.get_session()
    try:
        from src.config import InferenceConfig
        from src.inference import VeriScopePredictor

        predictor = VeriScopePredictor(InferenceConfig())
        result = predictor.predict("Public transit ridership rose last quarter.")
        saved = AnalysisRepository.save_analysis(
            session, "Public transit ridership rose last quarter.", result
        )
        fb = AnalysisRepository.save_feedback(
            session, saved.id, "helpful", "Accurate confidence note."
        )
        assert fb is not None
        session.commit()

        feedback_rows = AnalysisRepository.get_feedback_for_analysis(session, saved.id)
        assert len(feedback_rows) == 1
        assert feedback_rows[0].feedback_type == "helpful"

        stored_feedback = session.scalars(select(AnalysisFeedback)).all()
        assert len(stored_feedback) == 1
    finally:
        session.close()
        manager.dispose()


def test_phase85_history_analysis_type_batch_grouping_filters_and_legacy(isolated_db_url: str) -> None:
    app = create_app(
        BackendSettings(
            environment="development",
            database_url=isolated_db_url,
            jwt_secret_key="phase85-history-filter-secret-key-32-chars",
        )
    )
    with TestClient(app) as client:
        headers = _auth_headers(client, "phase85_hist@example.com")

        # 1. Single ML prediction -> analysis_type == 'ml_single'
        single_res = client.post(
            "/api/v1/predict",
            headers=headers,
            json={"statement": "Federal highway spending increased by 6 percent this quarter."},
        )
        assert single_res.status_code == 200
        single_body = single_res.json()
        assert single_body["analysis_type"] == "ml_single"
        assert single_body["batch_id"] is None

        # 2. Batch ML prediction -> analysis_type == 'ml_batch' with shared batch_id and batch_index
        batch_res = client.post(
            "/api/v1/predict/batch",
            headers=headers,
            json={
                "statements": [
                    "Unemployment fell slightly last month.",
                    "Congress passed an annual appropriations bill.",
                ],
                "include_explanation": False,
            },
        )
        assert batch_res.status_code == 200
        batch_body = batch_res.json()
        assert batch_body["batch_id"] is not None
        assert batch_body["results"][0]["result"]["analysis_type"] == "ml_batch"
        assert batch_body["results"][0]["result"]["batch_id"] == batch_body["batch_id"]
        assert batch_body["results"][1]["result"]["batch_index"] == 1

        # 3. Insert an authentic legacy record (analysis_type=None) directly into DB
        manager = app.state.db_manager
        sess = manager.get_session()
        try:
            from backend.app.db.models import User
            user = sess.scalars(select(User).where(User.email == "phase85_hist@example.com")).one()
            from src.config import InferenceConfig
            from src.inference import VeriScopePredictor

            pred = VeriScopePredictor(InferenceConfig()).predict("Legacy unlabeled claim record.")
            AnalysisRepository.save_analysis(sess, "Legacy unlabeled claim record.", pred, user_id=user.id)
            sess.commit()
        finally:
            sess.close()

        # 4. Verify analysis_type and search filters without fabricating types for legacy NULLs
        batch_only = client.get("/api/v1/history?analysis_type=ml_batch", headers=headers).json()
        assert batch_only["total"] == 2
        assert all(item["batch_id"] == batch_body["batch_id"] for item in batch_only["items"])

        legacy_only = client.get("/api/v1/history?analysis_type=legacy", headers=headers).json()
        assert legacy_only["total"] == 1
        assert legacy_only["items"][0]["analysis_type"] is None

        search_res = client.get("/api/v1/history?search=appropriations", headers=headers).json()
        assert search_res["total"] == 1
        assert "appropriations" in search_res["items"][0]["statement"].lower()


def test_phase851_ml_batch_three_items_grouping_refresh_ownership_and_delete(isolated_db_url: str) -> None:
    app = create_app(
        BackendSettings(
            environment="development",
            database_url=isolated_db_url,
            jwt_secret_key="phase851-d14-batch-secret-key-at-least-32-chars",
        )
    )
    with TestClient(app) as client:
        headers_a = _auth_headers(client, "d14_owner@example.com")
        headers_b = _auth_headers(client, "d14_other@example.com")

        three_statements = [
            "The Earth revolves around the Sun.",
            "India gained independence in 1947.",
            "The United States has 75 states.",
        ]
        batch_res = client.post(
            "/api/v1/predict/batch",
            headers=headers_a,
            json={"statements": three_statements, "include_explanation": False},
        )
        assert batch_res.status_code == 200
        batch_data = batch_res.json()
        batch_id = batch_data["batch_id"]
        assert batch_data["total_requested"] == 3
        assert batch_data["persisted_count"] == 3

        # Re-fetch persisted history (simulating page refresh) and verify order, batch_id, and model_version
        hist = client.get("/api/v1/history?page=1&page_size=10&analysis_type=ml_batch", headers=headers_a).json()
        assert hist["total"] == 3
        ordered = sorted(hist["items"], key=lambda r: r["batch_index"])
        assert [r["statement"] for r in ordered] == three_statements
        assert all(r["batch_id"] == batch_id for r in ordered)
        assert all(r["model_version"] == "1.0.0-logreg-c0.5-balanced" for r in ordered)

        # User B cannot access or delete User A's batch items
        other_hist = client.get("/api/v1/history", headers=headers_b).json()
        assert other_hist["total"] == 0
        target_id = ordered[0]["id"]
        assert client.get(f"/api/v1/history/{target_id}", headers=headers_b).status_code == 404
        assert client.delete(f"/api/v1/history/{target_id}", headers=headers_b).status_code == 404

        # Owner deletes one item cleanly and remaining 2 persist
        assert client.delete(f"/api/v1/history/{target_id}", headers=headers_a).status_code == 200
        after_del = client.get("/api/v1/history?analysis_type=ml_batch", headers=headers_a).json()
        assert after_del["total"] == 2
