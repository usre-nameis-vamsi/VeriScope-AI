# Phase 1.5 Error Analysis, Confidence & Robustness Report

> **Evaluation Scope:** All Phase 1.5 analyses were executed on the frozen Phase 1.4 selected model ([models/binary_baseline/model.joblib](../models/binary_baseline/model.joblib) — `LogisticRegression`, `logreg_c0.5_balanced_sub`) against **validation data (`data/processed/validation_clean.csv`, n = 1,284)** and controlled perturbation probes. Held-out `test_clean.csv` was **not** re-evaluated or used for any exploratory or abstention threshold analysis.

---

## 1. Validation Error Breakdown

- **Validation Accuracy:** `0.6231` (`800` correct, `484` misclassified)
- **Outcome Counts:**
  - **True Negatives (`TN`):** `375` (`29.2%`) — mean confidence `0.6056`, mean word count `16.86`
  - **False Positives (`FP`):** `241` (`18.8%`) — mean confidence `0.5805`, mean word count `17.82`
  - **False Negatives (`FN`):** `243` (`18.9%`) — mean confidence `0.5750`, mean word count `18.28`
  - **True Positives (`TP`):** `425` (`33.1%`) — mean confidence `0.6063`, mean word count `18.73`

### Primary Error Categories Observed
1. **Quantitative Claims Without Ground-Truth Verification (High-Confidence FPs):** Claims containing statistical framing (`percent`, `per capita`, `highest`, `average`, `$120,000`) receive strong positive log-odds even when the cited figure is false (e.g., `8081.json`: *"Rhode Island has the highest percentage of lawyers per capita in the country."* — rated `false`, predicted `TRUE` at `0.7636`).
2. **Partisan / Entity Framing Artifacts (High-Confidence FNs):** Claims mentioning heavily fact-checked political figures or programs (`obama`, `obamacare`, `wisconsin`, `scott walker`) or using `"Says ..."` reporting style are pushed toward `FALSE` even when actually `half-true` or `true` (e.g., `4842.json`: *"Says Wisconsin Gov. Scott Walker slashed pensions and benefits for public employees."* — rated `half-true`, predicted `FALSE` at `0.8018` confidence).
3. **Borderline Truthfulness Ambiguity:** Claims originally rated `barely-true` or `half-true` sit right on the forced binary boundary and account for **218 of 484 (45.0%)** of all validation errors.
4. **Under-Specified Short Claims:** Brief claims lacking context (e.g., `7792.json`: *"Ken Lanci is a lifelong Clevelander"*) carry too few informative n-grams for reliable lexical separation.

---

## 2. Original Six-Class Breakdown (`validation_clean.csv`)

| Original Label | Mapped Binary | Count | Correct | Errors | Accuracy | Error Rate | Mean `P(TRUE)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pants-fire` | `FALSE` | 116 | 86 | 30 | **0.7414** | 0.2586 | 0.4274 |
| `false` | `FALSE` | 263 | 162 | 101 | **0.6160** | 0.3840 | 0.4707 |
| `barely-true` | `FALSE` | 237 | 127 | 110 | **0.5359** | 0.4641 | 0.4829 |
| `half-true` | `TRUE` | 248 | 140 | 108 | **0.5645** | 0.4355 | 0.5167 |
| `mostly-true` | `TRUE` | 251 | 158 | 93 | **0.6295** | 0.3705 | 0.5442 |
| `true` | `TRUE` | 169 | 127 | 42 | **0.7515** | 0.2485 | 0.5693 |

**Interpretation:**
- Binary accuracy follows a clear **U-shaped curve**: ~74–75% on clear falsehoods (`pants-fire`) and clear truths (`true`), dropping to `0.5359` (`barely-true`) and `0.5645` (`half-true`) on mixed/borderline claims.
- Mean `P(TRUE)` rises **monotonically** from `0.4274` (`pants-fire`) to `0.5693` (`true`), showing that the linear model learns a continuous truthfulness ordering even though binary collapsing forces mixed claims into hard `0`/`1` targets.

---

## 3. Confidence, Uncertainty & Validation Abstention Policy

- **Distribution (`max(P(FALSE), P(TRUE))`):** Range `[0.5001, 0.8807]`, mean `0.5953`, median `0.5828`, standard deviation `0.0699`. Correct predictions average `0.6060` vs. `0.5777` for misclassified predictions; validation Expected Calibration Error (ECE) is `0.0386`.
- **Accuracy by Confidence Bin:**
  - `0.50–0.55` (`n=404`, 31.5%): `0.5074` accuracy
  - `0.55–0.60` (`n=370`, 28.8%): `0.5973` accuracy
  - `0.60–0.65` (`n=240`, 18.7%): `0.7000` accuracy
  - `0.65–0.70` (`n=145`, 11.3%): `0.7241` accuracy
  - `0.70–0.80` (`n=116`, 9.0%): `0.8017` accuracy
  - `0.80–1.00` (`n=9`, 0.7%): `0.8889` accuracy
- **High-Confidence Errors:** Predictions with confidence `>= 0.70` (`n=125`, 9.74%) achieve `80.80%` accuracy, yet `24` are wrong (e.g., `0.8018` FN, `0.7636` FP). **Raw `predict_proba` reflects statistical lexical alignment in the LIAR corpus and never guarantees factual truth.**
- **Selective Abstention Tradeoff (Validation Only):**
  - Threshold `0.55` (abstain on `31.46%` of inputs whose accuracy is `50.74%`): covered accuracy rises from `62.31%` to **`67.61%`** (Macro F1 `0.6760`).
  - Threshold `0.60` (`39.72%` coverage): covered accuracy **`73.33%`** (Macro F1 `0.7332`).
  - Threshold `0.70` (`9.74%` coverage): covered accuracy **`80.80%`** (Macro F1 `0.8024`).
  - *Recommended VeriScope UI design:* Return an `"Uncertain / Needs Verification"` band when `confidence < 0.55` (or `0.58`) rather than forcing a binary verdict on near-coin-flip predictions.

---

## 4. Robustness Findings

- **Length Buckets (`validation_clean.csv`):** `<= 7 words` (`n=57`, `70.18%` acc, likely due to short `FALSE` topic claims), `8–15 words` (`n=510`, `60.59%`), `16–25 words` (`n=511`, `62.43%`), `> 25 words` (`n=206`, `64.08%`).
- **Missing / Empty Inputs:** `""`, `None`, `NaN`, and `"   \t\n  "` normalize deterministically to `""` and return `FALSE` (`prob_true = 0.4611`, driven by intercept `-0.1558`) without exceptions.
- **Unicode & Whitespace Invariance:** Across 25 validation perturbation checks, replacing ASCII punctuation/spaces with smart quotes, em-dashes, non-breaking spaces, tabs, and newlines yielded **`0.0` maximum probability difference**.
- **Punctuation Perturbation:** Appending `!!!` or stripping trailing punctuation yielded `0.0` probability difference and `0` label flips because TF-IDF word tokenization ignores trailing punctuation.
- **Negation Sensitivity:** Inserting `"not"` / `"never"` shifted `P(TRUE)` downward (`-0.0123` to `-0.0659`) across all 4 controlled test pairs, confirming negation tokens are retained—though unigram/bigram TF-IDF still lacks syntactic negation-scope understanding.

---

## 5. Explainability Findings & Lexical Bias Risks

- **Top `TRUE`-Weighted Terms:** `than` (`+2.0230`), `percent` (`+1.7335`), `since` (`+1.6515`), `more` (`+1.6263`), `of` (`+1.4376`), `day` (`+1.2809`), `georgia` (`+1.2276`), `and` (`+1.2044`), `average` (`+1.1949`), `countries` (`+1.1785`).
- **Top `FALSE`-Weighted Terms:** `obama` (`-1.3617`), `obamacare` (`-1.3449`), `wisconsin` (`-1.3169`), `will` (`-1.0346`), `to` (`-0.9650`), `rep` (`-0.9490`), `president` (`-0.9148`), `says` (`-0.8980`), `government` (`-0.8853`), `walker` (`-0.8848`), `scott walker` (`-0.8576`).
- **Bias & Causality Warning:** High feature weights reflect **corpus-era topical correlations** (e.g., frequent false claims targeting Barack Obama, Obamacare, or Wisconsin politics in 2007–2016 PolitiFact data; statistical phrasing correlated with true claims). **Feature importance explains why the model produced a score—it does not verify whether a statement is factually true or false.**

---

## 6. Recommended Future Improvements (VeriScope AI Roadmap)

1. **Three-Way / Calibrated Uncertainty Band in API & UI:** Surface an `"Uncertain / Needs Verification"` state when `confidence < 0.55` (or calibrated margin is low), and expose per-token log-odds contributions (`ml/explain.py`) with explicit disclaimer messaging.
2. **Evidence Retrieval & Fact-Checking Module (Phase 5):** Pair lexical classification with external evidence search and claim-evidence stance/NLI verification so numerical claims (`percent`, `debt`, `$X`) are checked against sources rather than trusted on syntax alone.
3. **Ordinal / Six-Class Truthfulness Modeling:** Train an auxiliary 6-class or ordinal model on the preserved `label` column so `half-true` and `barely-true` nuances are not lost.
4. **Domain & Entity Debiasing:** Evaluate entity-masked or temporal-split validation to measure how heavily the classifier relies on specific politicians (`obama`, `walker`) vs. generalizable linguistic cues.
