# Phase 1.6 Explainable AI (XAI) Methodology

## 1. Overview

The Phase 1.6 explainability module ([src/explainability/local_explainer.py](../src/explainability/local_explainer.py)) computes **exact, deterministic local explanations** for individual predictions produced by the frozen Phase 1.4 TF-IDF + Logistic Regression pipeline ([models/binary_baseline/model.joblib](../models/binary_baseline/model.joblib)).

Instead of approximating the model with an external surrogate explainer (such as SHAP or LIME), VeriScope AI leverages the exact additive linear structure of Logistic Regression in TF-IDF space—producing zero surrogate approximation error (`reconstruction_error ~ 0`).

---

## 2. Mathematical Basis of Local Contributions

For any input statement $x$:

1. **Deterministic Preprocessing:** $x_{\text{clean}} = \text{TextPreprocessor}(x)$ (NFKC normalization, smart quote/dash standardization, control-character removal, URL replacement, lowercasing, whitespace normalization).
2. **Sparse TF-IDF Vectorization:** $\mathbf{v}(x) = \text{TfidfVectorizer}(x_{\text{clean}}) \in \mathbb{R}^{25000}$ where $v_j \ge 0$ is the L2-normalized sublinear TF-IDF weight of unigram/bigram $j$.
3. **Exact Additive Log-Odds Decomposition:** Let $\mathbf{w} = \text{coef\_} \in \mathbb{R}^{25000}$ and $b = \text{intercept\_} \in \mathbb{R}$. The model's raw decision score $z(x)$ is:

$$z(x) = b + \sum_{j \in \text{nonzero}(\mathbf{v}(x))} c_j, \qquad c_j = v_j \cdot w_j$$

4. **Probability Mapping:**

$$P(\text{TRUE} \mid x) = \sigma(z(x)) = \frac{1}{1 + e^{-z(x)}}, \qquad P(\text{FALSE} \mid x) = 1 - P(\text{TRUE} \mid x)$$

- **$c_j > 0$:** Active feature $j$ pushes the log-odds score toward **`TRUE`**.
- **$c_j < 0$:** Active feature $j$ pushes the log-odds score toward **`FALSE`**.
- **$0 < |c_j| < 0.05$:** Active feature $j$ has minimal/low local influence.
- **$v_j = 0$ or $|c_j| \le 10^{-12}$:** Excluded from influential feature lists (zero-contribution features are never displayed as influential).

---

## 3. Local Explanations vs. Global Feature Importance

- **Global Feature Importance** inspects $\mathbf{w}$ (`classifier.coef_`) across all 25,000 vocabulary terms—showing which terms carry the largest positive or negative weight *if* they appear (e.g., `than`, `percent`, `since`, `obama`, `obamacare`, `wisconsin`).
- **Local Prediction Explanations** compute $c_j = v_j \cdot w_j$ **only for the n-grams actually present in the input statement**, weighted by their statement-specific TF-IDF values $v_j$.
- Thus, a globally high-weight term such as `wisconsin` or `obamacare` has **zero contribution** to a statement that does not contain it, while statement-specific n-grams (e.g., `ohio`, `more than`, `percent of`) determine the actual local prediction.

---

## 4. Example CLI Output

Running:

```powershell
.\.venv\Scripts\python.exe scripts\explain_statement.py --text "The government announced a new economic policy"
```

Produces:

```text
========================================================================
VERISCOPE AI — LOCAL LINGUISTIC EXPLANATION (NOT FACTUAL VERIFICATION)
========================================================================
Input Statement   : The government announced a new economic policy
Cleaned Statement : the government announced a new economic policy
Model             : logreg_c0.5_balanced_sub
Prediction        : FALSE
P(TRUE)           : 0.3625
P(FALSE)          : 0.6375
Confidence        : 0.6375
Decision Score    : -0.564515 (intercept -0.1558 + sum -0.408682, err=0.00e+00)

Top Supporting Features (pushing toward TRUE):
  + economic                 contrib=+0.0371 (tfidf=0.3647, coef=+0.1018)
  + the                      contrib=+0.0234 (tfidf=0.0954, coef=+0.2450)
  + policy                   contrib=+0.0091 (tfidf=0.4034, coef=+0.0225)
  + the government           contrib=+0.0060 (tfidf=0.3877, coef=+0.0155)

Top Opposing Features (pushing toward FALSE):
  - government               contrib=-0.2495 (tfidf=0.2818, coef=-0.8853)
  - a new                    contrib=-0.1638 (tfidf=0.4034, coef=-0.4061)
  - new                      contrib=-0.0340 (tfidf=0.2619, coef=-0.1299)
  - announced                contrib=-0.0312 (tfidf=0.4625, coef=-0.0674)
  - a                        contrib=-0.0057 (tfidf=0.1417, coef=-0.0403)
```

---

## 5. Limitations & Non-Verification Notice

1. **Bag-of-N-Grams Context Blindness:** Unigrams and bigrams capture short local co-occurrences but cannot reason over long-range syntax, clause attribution, sarcasm, or complex negation scope.
2. **Spurious Entity & Stylistic Correlations:** Words like `government`, `obama`, or `percent` reflect statistical patterns in 2007–2016 PolitiFact LIAR claims rather than universal indicators of truth or falsehood.
3. **Out-of-Vocabulary (OOV) & Empty Fallbacks:** Statements with zero vocabulary overlap revert to the model's intercept (`-0.1558`, predicting `FALSE` at `P(TRUE) = 0.4611`).
4. **Explanations Do Not Establish Factual Truth:** A local explanation faithfully describes *why the statistical model produced its output*; it **does not** verify real-world evidence or prove whether a claim is factually true or false.

---

## 6. Running CLI & Tests

- Explain a statement in terminal:
  ```powershell
  .\.venv\Scripts\python.exe scripts\explain_statement.py --text "Your claim here" --top-n 8
  ```
- JSON output mode:
  ```powershell
  .\.venv\Scripts\python.exe scripts\explain_statement.py --text "Your claim here" --json
  ```
- Run the complete automated test suite:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
