# VeriScope AI — ML Foundation Overview (Phase 1 Complete)

## 1. Architecture Overview

The Phase 1 machine learning foundation inside `Fake_News_Detection-master/` preserves all original Slash Mark files untouched while establishing a modular, leak-free, tested Python package under [src/](../src/):

- [src/config.py](../src/config.py): Centralized path resolution (`PROJECT_ROOT`, `DEFAULT_MODEL_DIR`) and `InferenceConfig` (zero CWD dependency, no absolute machine paths).
- [src/preprocessing/text_preprocessor.py](../src/preprocessing/text_preprocessor.py): Deterministic `clean_text()` and stateless `TextPreprocessor` (`NFKC` Unicode normalization, smart punctuation/dash normalization, control character stripping, URL placeholder `<url>`, lowercasing, whitespace collapsing, negation preservation).
- [src/features/tfidf.py](../src/features/tfidf.py): Configurable `TfidfVectorizer` builder (`ngram_range=(1, 2)`, `min_df=2`, `max_df=0.95`, `max_features=25000`, `sublinear_tf=True`, `stop_words=None`).
- [src/models/pipeline.py](../src/models/pipeline.py): Leak-free `sklearn.pipeline.Pipeline`, validation-only experiment selection, joblib serialization, and model loading.
- [src/evaluation/](../src/evaluation/metrics.py): Binary evaluation metrics (`metrics.py`), Phase 1 charts (`visualize.py`), Phase 1.5 error/six-class/confidence/robustness engine (`error_analysis.py`), and Phase 1.5 charts (`visualize_phase1_5.py`).
- [src/explainability/local_explainer.py](../src/explainability/local_explainer.py): Exact additive log-odds `LocalExplainer` ($z = b + \sum_j v_j w_j$) and local XAI charts (`visualize_explanations.py`).
- [src/inference/](../src/inference/predictor.py): Framework-independent `VeriScopePredictor` and Pydantic response contract (`schemas.py`) ready for FastAPI integration.

---

## 2. Data Preparation Process

Detailed in [docs/DATASET_METHODOLOGY.md](DATASET_METHODOLOGY.md) and reproduced by [scripts/reconstruct_datasets.py](../scripts/reconstruct_datasets.py):

- Parsed untouched `liar_dataset/{train,valid,test}.tsv` using `csv.QUOTE_NONE` (recovering rows corrupted by unescaped quotes in the legacy CSVs and avoiding the merge conflict in `valid.csv` and validation contamination in `test.csv`).
- Preserved all 14 official LIAR columns plus `source_row_number` and `binary_label` (`{true, mostly-true, half-true} -> TRUE`, `{barely-true, false, pants-fire} -> FALSE`).
- Kept `validation_clean.csv` (**1,284** rows) and `test_clean.csv` (**1,283** rows) 100% intact; deterministically removed **38** leaking/conflicting/duplicate records from `train_clean.csv` (**10,231** rows), achieving **0** normalized statement overlap across splits.

---

## 3. Training & Evaluation Methodology

Detailed in [docs/MODEL_METHODOLOGY.md](MODEL_METHODOLOGY.md) and serialized in [models/binary_baseline/metadata.json](../models/binary_baseline/metadata.json):

- **Training:** Fitted 18 `Pipeline(TextPreprocessor -> TfidfVectorizer -> Classifier)` configurations (10 `LogisticRegression`, 8 `LinearSVC`) strictly on `train_clean.csv` using `statement` text only.
- **Selection (Validation Only):** Ranked on `validation_clean.csv` by Macro F1-score. Selected **`LogisticRegression` (`logreg_c0.5_balanced_sub`, `C=0.5`, `class_weight="balanced"`)** with Validation Accuracy `0.6231`, Macro F1 `0.6225`, Weighted F1 `0.6231`, ROC-AUC `0.6756` (vs. best `LinearSVC` Accuracy `0.6184`, Macro F1 `0.6175`).
- **Frozen Test Evaluation (Single Run on `test_clean.csv`, n = 1,283):**
  - Accuracy: **`0.6376`** | Macro F1: **`0.6332`** | Weighted F1: **`0.6385`** | ROC-AUC: **`0.6781`**
  - `TRUE` (n = 727): Precision `0.6882`, Recall `0.6589`, F1 `0.6732`
  - `FALSE` (n = 556): Precision `0.5775`, Recall `0.6097`, F1 `0.5932`
  - Confusion Matrix (`[FALSE, TRUE]`): `[[339, 217], [248, 479]]`
- **Model Artifact:** [models/binary_baseline/model.joblib](../models/binary_baseline/model.joblib) (SHA-256: `A733048A109679D3F615A8C4BF317C5FE41B4D64D2AEA2CA2DDEB41DDF6D60A0`).

---

## 4. Error Analysis & Explainability

- **Error & Six-Class Analysis ([docs/ERROR_ANALYSIS.md](ERROR_ANALYSIS.md)):** Binary accuracy on `validation_clean.csv` is ~74–75% on clear extremes (`pants-fire`: `0.7414`, `true`: `0.7515`) and drops near chance on borderline claims (`barely-true`: `0.5359`, `half-true`: `0.5645`).
- **Abstention Policy:** Low-confidence predictions (`< 0.55`, 31.46% of validation) achieve only `50.74%` accuracy. Abstaining below `0.55` raises covered validation accuracy to `67.61%` (Macro F1 `0.6760`).
- **Local XAI ([docs/EXPLAINABILITY.md](EXPLAINABILITY.md)):** `LocalExplainer` computes exact per-feature log-odds contributions ($v_j \cdot w_j$) matching `decision_function` within floating-point precision (`< 1e-10`), distinguishing `TRUE`-pushing, `FALSE`-pushing, and low-influence terms while omitting zero-contribution features.

---

## 5. Production Inference Interface & Response Contract

Implemented in [src/inference/predictor.py](../src/inference/predictor.py) (`VeriScopePredictor`) and [src/inference/schemas.py](../src/inference/schemas.py) (`PredictionResponse`), independent of any web framework:

- Loads `models/binary_baseline/model.joblib` once per instance and shares it with `LocalExplainer`.
- Explicitly rejects `None`, `NaN`, non-strings, empty/whitespace-only strings, and oversized strings (`> 10,000` chars) with `status="invalid_input"` rather than classifying them as `FALSE`.
- Distinguishes four contract states:
  1. **Model classification:** `status="classified"`, `prediction="TRUE" | "FALSE"`, `abstained=False`
  2. **Uncertain prediction / abstention:** `status="abstained"`, `prediction="UNCERTAIN"`, `abstained=True`, `abstention_reason` populated
  3. **Invalid input:** `status="invalid_input"`, `prediction=None`, `probabilities=None`, `error={code, message}`
  4. **Explanation availability:** `explanation.status` in `{"included", "omitted", "unavailable"}`

### Example JSON Response (`VeriScopePredictor.predict_dict(...)`)

```json
{
  "status": "classified",
  "prediction": "FALSE",
  "probabilities": {
    "TRUE": 0.3625,
    "FALSE": 0.6375
  },
  "confidence": 0.6375,
  "abstained": false,
  "abstention_reason": null,
  "explanation": {
    "available": true,
    "status": "included",
    "reason": null,
    "cleaned_statement": "the government announced a new economic policy",
    "intercept": -0.1558,
    "decision_score": -0.5645,
    "active_feature_count": 9,
    "low_influence_feature_count": 7,
    "positive_contributions": [
      {
        "term": "economic",
        "tfidf_weight": 0.3647,
        "coefficient": 0.1018,
        "contribution": 0.0371,
        "direction": "TRUE"
      }
    ],
    "negative_contributions": [
      {
        "term": "government",
        "tfidf_weight": 0.2818,
        "coefficient": -0.8853,
        "contribution": -0.2495,
        "direction": "FALSE"
      }
    ],
    "summary": "...",
    "limitation_notice": "..."
  },
  "model_version": "1.0.0-logreg-c0.5-balanced",
  "disclaimer": "Statistical ML prediction based on linguistic patterns in the 2007-2016 LIAR political-claim dataset. This output does NOT verify factual truth or consult external evidence.",
  "error": null
}
```

---

## 6. Reproducibility Instructions

```powershell
# From inner Fake_News_Detection-master/ directory
.\.venv\Scripts\Activate.ps1

# Runtime-only install (or full pinned lock via requirements.txt / dev via requirements-dev.txt)
pip install -r requirements-runtime.txt

# Verify full test suite
python -m pytest -v

# Run CLI explanation demo
python scripts\explain_statement.py --text "The government announced a new economic policy"
```

---

## 7. Known Limitations & Next Steps

- **Not production-validated:** Trained exclusively on 2007–2016 PolitiFact short political claims; exhibits topic/entity correlations (e.g., `obama`, `wisconsin`, `percent`) and lacks external fact-checking evidence.
- **Upcoming Phases:** Wrap `VeriScopePredictor` in a FastAPI service (Phase 2), add PostgreSQL prediction logging, build the React + TypeScript frontend, and integrate external evidence retrieval/NLI verification so model outputs are paired with verifiable sources.
