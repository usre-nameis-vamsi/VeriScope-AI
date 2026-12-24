# Phase 1.4 Model Methodology & Evaluation Report

## 1. Overview & Anti-Leakage Protocol

The Phase 1.4 machine learning engine builds a reproducible, leak-free binary claim classification baseline on the reconstructed LIAR dataset (`data/processed/`):

- **Training Split (`train_clean.csv`):** **10,231** statements (`TRUE`: 5,756 | `FALSE`: 4,475). Used exclusively to fit preprocessing, TF-IDF vocabularies/IDF weights, and classifier parameters.
- **Validation Split (`validation_clean.csv`):** **1,284** statements (`TRUE`: 668 | `FALSE`: 616). Used exclusively to compare TF-IDF configurations, regularization values, and model families.
- **Test Split (`test_clean.csv`):** **1,283** statements (`TRUE`: 727 | `FALSE`: 556). Kept completely isolated during model development and evaluated **exactly once** on the final selected model.
- **Feature Scope:** Only the `statement` text column is used as input; speaker, subject, party affiliation, and historical credit counts are excluded from this baseline.

---

## 2. Deterministic Text Preprocessing

Implemented in [src/preprocessing/text_preprocessor.py](../src/preprocessing/text_preprocessor.py) (`TextPreprocessor`, `clean_text`):

1. **Missing-Value Safety:** Converts `None`, `NaN`, or whitespace-only inputs deterministically to `""`.
2. **Unicode & Punctuation Normalization:** Applies `NFKC` normalization, converts smart quotes/apostrophes (`’` → `'`, `“”` → `"`) and dashes (`—`/`–` → `-`), and replaces non-breaking spaces.
3. **Control Character & URL Cleanup:** Removes ASCII/C1 control characters and replaces HTTP/HTTPS/www URLs with `<url>`.
4. **Negation & Context Preservation:** Lowercases text and collapses whitespace without aggressive stemming or negation-stripping so cues like `not`, `no`, `never`, and `didn't` remain intact.

---

## 3. TF-IDF Feature Extraction

Implemented in [src/features/tfidf.py](../src/features/tfidf.py) (`build_tfidf_vectorizer`, `TFIDFConfig`) inside an `sklearn.pipeline.Pipeline` so the vocabulary and IDF weights are fitted **strictly on training statements**:

$$\text{TF-IDF}(t, d) = \text{tf}_{\text{sub}}(t, d) \times \text{idf}(t)$$

where sublinear term frequency scaling is $\text{tf}_{\text{sub}}(t, d) = 1 + \ln(\text{tf}(t, d))$ for $\text{tf}(t, d) > 0$, smoothed IDF is $\text{idf}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$, and document vectors are L2-normalized.

Tested configurations explored:
- `ngram_range = (1, 2)` (unigrams + bigrams)
- `min_df` ∈ `{2, 3}`, `max_df` ∈ `{0.90, 0.95}`, `max_features` ∈ `{15000, 25000}`
- `sublinear_tf` ∈ `{True, False}`
- `stop_words_mode` ∈ `{"none", "negation_safe", "english"}`

**Empirical finding on validation:** Retaining full unigram + bigram tokens (`stop_words_mode="none"`, `sublinear_tf=True`, `max_features=25000`) outperformed both standard English stopword removal (`macro_f1`: 0.6029 vs. 0.6082 at `C=1.0`, `class_weight=None`) and negation-safe stopword removal (`0.6013`), indicating that function words and phrasing patterns carry subtle predictive signal in short political claims.

---

## 4. Linear Classifiers & Hyperparameter Selection

### A. Logistic Regression
Minimizes L2-regularized logistic (cross-entropy) loss over TF-IDF features and outputs calibrated log-odds probabilities (`predict_proba`).
- Experiments varied `C ∈ {0.25, 0.5, 1.0, 2.0}`, `class_weight ∈ {None, "balanced"}`, and TF-IDF variants (`10` runs).
- **Best Validation Logistic Regression (`logreg_c0.5_balanced_sub`):**
  - `C = 0.5`, `class_weight = "balanced"`, `ngram_range = (1, 2)`, `min_df = 2`, `max_df = 0.95`, `max_features = 25000`, `sublinear_tf = True`, `stop_words = None`
  - **Validation Metrics:** Accuracy = **0.6231**, Macro F1 = **0.6225**, Weighted F1 = **0.6231**, ROC-AUC = **0.6756**

### B. Linear Support Vector Machine (`LinearSVC`)
Maximizes the soft-margin hinge loss hyperplane between `TRUE` and `FALSE` claims.
- Experiments varied `C ∈ {0.1, 0.25, 0.5, 1.0}`, `class_weight ∈ {None, "balanced"}`, and TF-IDF variants (`8` runs).
- **Best Validation LinearSVC (`linsvc_c0.1_balanced_sub`):**
  - `C = 0.1`, `class_weight = "balanced"`, `ngram_range = (1, 2)`, `min_df = 2`, `max_df = 0.95`, `max_features = 25000`, `sublinear_tf = True`, `stop_words = None`
  - **Validation Metrics:** Accuracy = **0.6184**, Macro F1 = **0.6175**, Weighted F1 = **0.6183**, ROC-AUC = **0.6728** (via `decision_function`)

### Selection Rationale
Models were ranked by **Validation Macro F1-score** (with Accuracy and ROC-AUC as tie-breakers) because `train_clean.csv` has mild class imbalance (`56.26% TRUE` vs. `43.74% FALSE`) and unweighted models tended to over-predict `TRUE` (e.g., `logreg_c0.25_none_sub` achieved `TRUE` recall `0.8608` but `FALSE` recall only `0.3555`, yielding Macro F1 `0.5866`). Adding `class_weight="balanced"` substantially improved `FALSE` recall (`0.6088` on validation) and raised Macro F1 to **`0.6225`**. **`LogisticRegression (logreg_c0.5_balanced_sub)`** outperformed the best `LinearSVC` across all validation metrics (Macro F1 `0.6225` vs. `0.6175`, Accuracy `0.6231` vs. `0.6184`, ROC-AUC `0.6756` vs. `0.6728`) and directly provides native probability estimates.

---

## 5. Independent Test Evaluation (Single Run)

Evaluated once on `data/processed/test_clean.csv` (1,283 statements):

| Metric | Score |
|---|---:|
| **Accuracy** | **0.6376** |
| **Precision (`TRUE`)** | **0.6882** |
| **Recall (`TRUE`)** | **0.6589** |
| **F1 (`TRUE`)** | **0.6732** |
| **Precision (`FALSE`)** | **0.5775** |
| **Recall (`FALSE`)** | **0.6097** |
| **F1 (`FALSE`)** | **0.5932** |
| **Macro F1-score** | **0.6332** |
| **Weighted F1-score** | **0.6385** |
| **ROC-AUC** | **0.6781** |

**Confusion Matrix (`[FALSE, TRUE]`):**
- True Negatives (`FALSE` predicted `FALSE`): **339** (61.0% of `FALSE`)
- False Positives (`FALSE` predicted `TRUE`): **217** (39.0% of `FALSE`)
- False Negatives (`TRUE` predicted `FALSE`): **248** (34.1% of `TRUE`)
- True Positives (`TRUE` predicted `TRUE`): **479** (65.9% of `TRUE`)

---

## 6. Class Imbalance & Limitations of Binary LIAR Classification

1. **Class Imbalance Impact:** `train_clean.csv` is skewed `56.26% TRUE` / `43.74% FALSE` (`test_clean.csv` is `56.66% TRUE` / `43.34% FALSE`). Without `class_weight="balanced"`, linear classifiers favor the majority `TRUE` class and suffer weak recall on `FALSE`. Balanced weighting yields symmetric per-class recall (`0.6097` on `FALSE`, `0.6589` on `TRUE`).
2. **Ceiling of Text-Only Short Claims:** LIAR statements are brief 1–2 sentence political claims without external evidence or speaker context. Linguistic surface cues alone cannot verify factual statistics (e.g., budget figures or employment percentages), which naturally limits text-only linear classifiers to the ~62–64% accuracy range.
3. **Binary Collapse Ambiguity:** Mapping `half-true` → `TRUE` and `barely-true` → `FALSE` places nuanced, partially accurate statements on opposite sides of a rigid boundary.
4. **Scope Disclaimer:** Model outputs represent statistical alignment with PolitiFact linguistic patterns in the LIAR corpus and **do not establish factual truth**; external evidence retrieval and explainability modules in later phases of VeriScope AI are designed to address this gap.
