"""Automated tests for VeriScopePredictor, response schemas, and integration readiness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.reconstruct_datasets import sha256_file
from src.config import InferenceConfig
from src.inference import PredictionResponse, VeriScopePredictor


def test_predictor_loads_model_once_and_runs_repeated_predictions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Verify CWD-independence (works even outside project root)
    monkeypatch.chdir(tmp_path)
    predictor = VeriScopePredictor()
    assert predictor.model_version == "1.0.0-logreg-c0.5-balanced"

    true_stmt = (
        "Barack Obama is only the second Democrat in the last 75 years to win Ohio "
        "twice with more than 50 percent of the vote."
    )
    false_stmt = (
        "The new health care law will cut $500 billion from Medicare. "
        "That will hurt the quality of our care."
    )

    r_true_1 = predictor.predict(true_stmt, abstention_threshold=0.50)
    r_true_2 = predictor.predict(true_stmt, abstention_threshold=0.50)
    r_false = predictor.predict(false_stmt, abstention_threshold=0.50)

    assert r_true_1 == r_true_2
    assert isinstance(r_true_1, PredictionResponse)
    assert r_true_1.status == "classified"
    assert r_true_1.prediction == "TRUE"
    assert r_true_1.abstained is False
    assert r_true_1.error is None

    assert r_false.status == "classified"
    assert r_false.prediction == "FALSE"
    assert r_false.abstained is False

    for resp in (r_true_1, r_false):
        assert resp.probabilities is not None
        assert resp.confidence is not None
        assert resp.probabilities.TRUE + resp.probabilities.FALSE == pytest.approx(1.0, abs=1e-9)
        assert resp.confidence == pytest.approx(
            max(resp.probabilities.TRUE, resp.probabilities.FALSE), abs=1e-9
        )


def test_abstention_thresholds_and_state_distinction() -> None:
    predictor = VeriScopePredictor(InferenceConfig(abstention_threshold=0.55))
    borderline_stmt = "The government announced a new economic policy"

    # With low threshold (0.50), model classifies normally
    res_classified = predictor.predict(borderline_stmt, abstention_threshold=0.50)
    assert res_classified.status == "classified"
    assert res_classified.prediction in {"TRUE", "FALSE"}
    assert res_classified.abstained is False
    assert res_classified.abstention_reason is None

    # With high threshold (0.85), model abstains explicitly
    res_abstained = predictor.predict(borderline_stmt, abstention_threshold=0.85)
    assert res_abstained.status == "abstained"
    assert res_abstained.prediction == "UNCERTAIN"
    assert res_abstained.abstained is True
    assert res_abstained.abstention_reason is not None
    assert "0.8500" in res_abstained.abstention_reason
    assert res_abstained.probabilities is not None
    assert res_abstained.confidence == res_classified.confidence

    with pytest.raises(ValueError):
        predictor.predict(borderline_stmt, abstention_threshold=0.45)


@pytest.mark.parametrize(
    "bad_input,expected_code",
    [
        ("", "EMPTY_INPUT"),
        ("   \t\n  ", "EMPTY_INPUT"),
        (None, "MISSING_INPUT"),
        (float("nan"), "MISSING_INPUT"),
        (12345, "INVALID_TYPE"),
        (["not", "a", "string"], "INVALID_TYPE"),
        ("x" * 10001, "INPUT_TOO_LONG"),
    ],
)
def test_invalid_and_empty_inputs_rejected_not_classified_false(
    bad_input: object, expected_code: str
) -> None:
    predictor = VeriScopePredictor()
    resp = predictor.predict(bad_input)
    assert resp.status == "invalid_input"
    assert resp.prediction is None
    assert resp.probabilities is None
    assert resp.confidence is None
    assert resp.abstained is False
    assert resp.error is not None
    assert resp.error.code == expected_code
    assert resp.explanation.available is False
    assert resp.explanation.status == "unavailable"


def test_explanation_inclusion_omission_and_json_serialization() -> None:
    predictor = VeriScopePredictor()
    stmt = "More than 50 percent of jobs increased since last year."

    with_exp = predictor.predict_dict(stmt, include_explanation=True, top_n_features=4)
    without_exp = predictor.predict_dict(stmt, include_explanation=False)

    assert with_exp["explanation"]["available"] is True
    assert with_exp["explanation"]["status"] == "included"
    assert len(with_exp["explanation"]["positive_contributions"]) <= 4
    assert len(with_exp["explanation"]["negative_contributions"]) <= 4

    assert without_exp["explanation"]["available"] is False
    assert without_exp["explanation"]["status"] == "omitted"
    assert without_exp["explanation"]["positive_contributions"] == []

    # Must be strictly JSON-serializable without internal sklearn objects
    serialized = json.dumps(with_exp)
    roundtrip = PredictionResponse.model_validate_json(serialized)
    assert roundtrip.model_version == predictor.model_version
    assert "does NOT verify factual truth" in roundtrip.disclaimer


def test_frozen_model_and_legacy_files_unchanged() -> None:
    assert sha256_file(PROJECT_ROOT / "models" / "binary_baseline" / "model.joblib") == (
        "A733048A109679D3F615A8C4BF317C5FE41B4D64D2AEA2CA2DDEB41DDF6D60A0"
    )
    assert sha256_file(PROJECT_ROOT / "final_model.sav") == (
        "E4079FB6F6D30497F9664FE88C796E06F93C11EDF20604F22D3996EA0FA34547"
    )
    assert sha256_file(PROJECT_ROOT / "model.pkl") == (
        "030A80FD9394AD57C525E9814212774CCF96E36EDE2EEDB002E0607F6CBF476C"
    )
    meta = json.loads(
        (PROJECT_ROOT / "models" / "binary_baseline" / "metadata.json").read_text(encoding="utf-8")
    )
    assert meta["readiness_status"]["production_validated"] is False
    assert round(meta["test_evaluation"]["accuracy"], 4) == 0.6376
    assert round(meta["test_evaluation"]["macro_f1"], 4) == 0.6332
