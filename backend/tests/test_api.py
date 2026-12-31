"""Automated FastAPI TestClient suite for VeriScope AI backend."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import BackendSettings
from backend.app.main import create_app
from scripts.reconstruct_datasets import sha256_file
import src.inference.predictor as predictor_mod


@pytest.fixture()
def client() -> TestClient:
    app = create_app(BackendSettings())
    with TestClient(app) as test_client:
        yield test_client


def test_startup_loads_model_once_across_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    load_calls = 0
    original_loader = predictor_mod.load_binary_model

    def counting_loader(model_dir: Path | None = None):
        nonlocal load_calls
        load_calls += 1
        return original_loader(model_dir)

    monkeypatch.setattr(predictor_mod, "load_binary_model", counting_loader)

    app = create_app(BackendSettings())
    with TestClient(app) as test_client:
        assert load_calls == 1
        svc_before = app.state.inference_service
        for _ in range(3):
            r = test_client.post(
                "/api/v1/predict",
                json={"statement": "Unemployment fell below 5 percent last year."},
            )
            assert r.status_code == 200
        assert load_calls == 1
        assert app.state.inference_service is svc_before


def test_health_and_openapi_docs_endpoints(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["app_name"] == "VeriScope AI API"
    assert data["model_loaded"] is True
    assert data["model_version"] == "1.0.0-logreg-c0.5-balanced"
    assert "Fake_News_Detection" not in json.dumps(data)
    assert "model.joblib" not in json.dumps(data)

    docs = client.get("/docs")
    redoc = client.get("/redoc")
    openapi = client.get("/openapi.json")
    assert docs.status_code == 200
    assert redoc.status_code == 200
    assert openapi.status_code == 200
    assert openapi.json()["info"]["title"] == "VeriScope AI API"


def test_single_predict_true_false_and_explanations(client: TestClient) -> None:
    true_stmt = (
        "Barack Obama is only the second Democrat in the last 75 years to win Ohio "
        "twice with more than 50 percent of the vote."
    )
    false_stmt = (
        "The new health care law will cut $500 billion from Medicare. "
        "That will hurt the quality of our care."
    )

    r_true = client.post(
        "/api/v1/predict",
        json={
            "statement": true_stmt,
            "include_explanation": True,
            "abstention_threshold": 0.50,
            "top_n_features": 5,
        },
    )
    assert r_true.status_code == 200
    d_true = r_true.json()
    assert d_true["status"] == "classified"
    assert d_true["prediction"] == "TRUE"
    assert d_true["abstained"] is False
    assert d_true["probabilities"]["TRUE"] + d_true["probabilities"]["FALSE"] == pytest.approx(1.0, abs=1e-9)
    assert d_true["explanation"]["available"] is True
    assert d_true["explanation"]["status"] == "included"
    assert len(d_true["explanation"]["positive_contributions"]) <= 5

    r_false = client.post(
        "/api/v1/predict",
        json={
            "statement": false_stmt,
            "include_explanation": False,
            "abstention_threshold": 0.50,
        },
    )
    assert r_false.status_code == 200
    d_false = r_false.json()
    assert d_false["status"] == "classified"
    assert d_false["prediction"] == "FALSE"
    assert d_false["explanation"]["available"] is False
    assert d_false["explanation"]["status"] == "omitted"


def test_predict_abstention_behavior(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/predict",
        json={
            "statement": "The government announced a new economic policy",
            "abstention_threshold": 0.85,
            "include_explanation": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "abstained"
    assert data["prediction"] == "UNCERTAIN"
    assert data["abstained"] is True
    assert "0.8500" in data["abstention_reason"]


def test_invalid_inputs_and_malformed_json_errors(client: TestClient) -> None:
    for bad_payload in (
        {"statement": ""},
        {"statement": "   \t\n  "},
        {"statement": "a" * 10001},
        {},
    ):
        resp = client.post("/api/v1/predict", json=bad_payload)
        assert resp.status_code == 422
        body = resp.json()
        assert "error" in body
        assert body["error"]["code"] == "VALIDATION_ERROR"

    malformed = client.post(
        "/api/v1/predict",
        content="{bad json",
        headers={"Content-Type": "application/json"},
    )
    assert malformed.status_code == 400
    assert malformed.json()["error"]["code"] == "MALFORMED_JSON"


def test_batch_predict_preserves_invalid_items_and_enforces_limits(
    client: TestClient,
) -> None:
    resp = client.post(
        "/api/v1/predict/batch",
        json={
            "statements": [
                "Barack Obama is only the second Democrat in the last 75 years to win Ohio twice with more than 50 percent of the vote.",
                "",
                "   ",
                12345,
                "The new health care law will cut $500 billion from Medicare. That will hurt the quality of our care.",
            ],
            "include_explanation": False,
            "abstention_threshold": 0.50,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_requested"] == 5
    assert data["classified_count"] == 2
    assert data["invalid_count"] == 3
    assert len(data["results"]) == 5
    assert data["results"][0]["result"]["prediction"] == "TRUE"
    assert data["results"][1]["result"]["status"] == "invalid_input"
    assert data["results"][2]["result"]["status"] == "invalid_input"
    assert data["results"][3]["result"]["status"] == "invalid_input"
    assert data["results"][4]["result"]["prediction"] == "FALSE"

    empty_batch = client.post("/api/v1/predict/batch", json={"statements": []})
    assert empty_batch.status_code == 422
    assert empty_batch.json()["error"]["code"] == "VALIDATION_ERROR"

    oversized = client.post(
        "/api/v1/predict/batch",
        json={"statements": ["Test claim"] * 21},
    )
    assert oversized.status_code == 422
    assert oversized.json()["error"]["code"] == "VALIDATION_ERROR"


def test_model_info_endpoint_and_frozen_artifacts(client: TestClient) -> None:
    resp = client.get("/api/v1/model/info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_name"] == "logreg_c0.5_balanced_sub"
    assert data["model_version"] == "1.0.0-logreg-c0.5-balanced"
    assert data["algorithm"] == "LogisticRegression"
    assert data["production_validated"] is False
    assert round(data["validation_metrics"]["selected_logistic_regression"]["metrics"]["macro_f1"], 4) == 0.6225
    assert round(data["frozen_test_metrics"]["accuracy"], 4) == 0.6376
    assert round(data["frozen_test_metrics"]["macro_f1"], 4) == 0.6332
    assert "data/processed" not in json.dumps(data)

    # Confirm frozen model & legacy files remain untouched
    assert sha256_file(PROJECT_ROOT / "models" / "binary_baseline" / "model.joblib") == (
        "A733048A109679D3F615A8C4BF317C5FE41B4D64D2AEA2CA2DDEB41DDF6D60A0"
    )
    assert sha256_file(PROJECT_ROOT / "final_model.sav") == (
        "E4079FB6F6D30497F9664FE88C796E06F93C11EDF20604F22D3996EA0FA34547"
    )
    assert sha256_file(PROJECT_ROOT / "model.pkl") == (
        "030A80FD9394AD57C525E9814212774CCF96E36EDE2EEDB002E0607F6CBF476C"
    )


def test_cors_allowlist_and_production_wildcard_guard(client: TestClient) -> None:
    allowed = client.options(
        "/api/v1/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

    disallowed = client.options(
        "/api/v1/predict",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert disallowed.headers.get("access-control-allow-origin") is None

    with pytest.raises(ValueError, match="Wildcard"):
        BackendSettings(environment="production", cors_origins=["*"])


def test_default_abstention_threshold_060_and_seawater_oov_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.core.config import build_settings_from_env

    monkeypatch.delenv("VERISCOPE_ABSTENTION_THRESHOLD", raising=False)
    env_defaults = build_settings_from_env()
    assert BackendSettings().abstention_threshold == pytest.approx(0.60, abs=1e-9)
    assert env_defaults.abstention_threshold == pytest.approx(0.60, abs=1e-9)

    app = create_app(BackendSettings())
    with TestClient(app) as test_client:
        seawater_resp = test_client.post(
            "/api/v1/predict",
            json={
                "statement": (
                    "Scientists have confirmed that drinking ordinary seawater provides "
                    "more hydration than drinking fresh water."
                ),
                "include_explanation": True,
            },
        )
        assert seawater_resp.status_code == 200
        body = seawater_resp.json()
        assert body["status"] == "abstained"
        assert body["prediction"] == "UNCERTAIN"
        assert body["abstained"] is True
        assert body["confidence"] < 0.60
        assert "0.6000" in body["abstention_reason"]
        vocab_cov = body["explanation"]["vocabulary_coverage"]
        assert vocab_cov["is_low_coverage"] is True
        assert vocab_cov["oov_terms"] == ["seawater", "hydration"]
        assert vocab_cov["meaningful_tokens"] == 9
        assert vocab_cov["in_vocabulary_tokens"] == 7

        # Borderline explicit override to 0.55 preserves user configurability
        override_resp = test_client.post(
            "/api/v1/predict",
            json={
                "statement": (
                    "Scientists have confirmed that drinking ordinary seawater provides "
                    "more hydration than drinking fresh water."
                ),
                "abstention_threshold": 0.55,
            },
        )
        assert override_resp.status_code == 200
        assert override_resp.json()["status"] == "classified"
        assert override_resp.json()["prediction"] == "TRUE"

        # Political-domain statement stays classified under default 0.60
        political_resp = test_client.post(
            "/api/v1/predict",
            json={
                "statement": (
                    "Barack Obama is only the second Democrat in the last 75 years "
                    "to win Ohio twice with more than 50 percent of the vote."
                )
            },
        )
        assert political_resp.status_code == 200
        pol_body = political_resp.json()
        assert pol_body["status"] == "classified"
        assert pol_body["prediction"] == "TRUE"
        assert pol_body["explanation"]["vocabulary_coverage"]["is_low_coverage"] is False
