# VeriScope AI

**Intelligent Fake News & Misinformation Detection Platform**

VeriScope AI is a full-stack misinformation analysis and evidence verification platform evolved from an introductory LIAR benchmark fake-news classifier into a modular machine-learning, explainable AI (XAI), evidence-retrieval, FastAPI, PostgreSQL, and React + TypeScript application.

> **Responsible AI Notice:** The ML baseline classifier detects statistical linguistic correlations learned from the 2007–2016 PolitiFact LIAR dataset and **does not establish factual truth**. Use the separate Fact-Checking & Evidence engine to inspect external primary and secondary sources.

---

## Key Features

- **Frozen Linguistic Classification Pipeline (`src/`):** Deterministic Unicode text preprocessing, TF-IDF vectorization (unigrams + bigrams, 25,000 features), calibrated Logistic Regression (`C=0.5`, `class_weight="balanced"`), and confidence-based `UNCERTAIN` abstention (`default threshold: 0.55`).
- **Local Explainable AI (`src/explainability/`):** Transparent coefficient × TF-IDF feature-contribution breakdowns showing positive (`TRUE`-pushing) and negative (`FALSE`-pushing) lexical signals plus intercept and numerical decision score identity.
- **Evidence Retrieval & Intelligent Fact-Checking (`backend/app/services/evidence/`):** Claim extraction, claim-aware search retrieval (Tavily, Serper, or explicit `mock` mode), domain normalization, publisher independence tracking, primary- vs. secondary-source document classification, comparative/negation-aware stance analysis, and transparent verdict aggregation.
- **Authenticated User Workspace (`backend/` + `frontend/`):**
  - Argon2id password hashing and HS256 JWT Bearer authentication with DB-backed `token_version` session invalidation on password change.
  - Optional Google OAuth 2.0 / Google Identity Services sign-in without overwriting customized user profiles.
  - Persistent PostgreSQL-backed user profiles, multipart binary avatar storage (`PNG`/`JPEG`/`WEBP`/`GIF` up to 2 MB), analysis history, fact-check report history, user feedback, and support notes.
- **Production-Ready Containerization:** Multi-stage backend (`python:3.12-slim`) and frontend (`node:20-alpine` -> `nginx:1.27-alpine`) Dockerfiles with `/health`, `/ready`, security headers, and both bundled-DB and external-DB Compose workflows.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **ML & NLP** | Python 3.12, scikit-learn 1.10, NumPy, Pandas, SciPy, Joblib, NLTK, Matplotlib, Seaborn |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, PyJWT, `argon2-cffi`, `google-auth`, `python-multipart` |
| **Database & Migrations** | PostgreSQL 16, SQLAlchemy 2.x, Alembic, `psycopg` 3 |
| **Frontend** | React 18, TypeScript, Vite 6, Tailwind CSS 3, React Router 6, Axios, Recharts, Lucide Icons |
| **Testing & Quality** | `pytest` (backend & ML), Vitest + Testing Library (frontend), ESLint, TypeScript `tsc -b` |
| **Deployment** | Docker, Docker Compose, Nginx reverse proxy |

---

## Architecture

```text
Fake_News_Detection-master/
├── src/                        # ML pipeline: preprocessing, TF-IDF, models, evaluation, XAI, predictor
├── models/binary_baseline/     # Frozen Phase 1.4 model artifact (model.joblib) & metadata.json
├── data/
│   ├── processed/              # Cleaned leak-free LIAR splits (train_clean.csv, validation_clean.csv, test_clean.csv)
│   └── reports/                # Dataset audit, duplicate analysis, and error-analysis JSON/CSV reports
├── liar_dataset/               # Original LIAR TSV benchmark files (preserved untouched)
├── backend/
│   ├── alembic/                # Non-destructive PostgreSQL schema migrations (0001 -> 0006)
│   ├── app/
│   │   ├── api/routes/         # Versioned /api/v1 endpoints (auth, users, predict, fact_check, history, support, model, health)
│   │   ├── core/               # Settings, structured logging, security/JWT, centralized exception handlers
│   │   ├── db/                 # SQLAlchemy engine, ORM models, repository layer
│   │   ├── schemas/            # Pydantic request/response contracts
│   │   └── services/           # Inference service, Google OAuth verification, evidence retrieval & analysis
│   ├── tests/                  # FastAPI, DB, ownership, fact-check, profile, and production-readiness tests
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── api/                # Axios API client & asset URL resolution
│   │   ├── components/         # Navbar, Sidebar, ProfileDropdown, UserAvatar, AuthSplitLayout, charts & cards
│   │   ├── context/            # AuthContext session management
│   │   ├── pages/              # Landing, Dashboard, Batch, Fact Check, History, Model Info, Profile, Help, Auth
│   │   └── test/               # Vitest + React Testing Library suites
│   ├── nginx.conf              # Same-origin /api/ reverse proxy & SPA fallback
│   └── Dockerfile
├── docs/                       # Dataset, ML foundation, error analysis, explainability, and deployment docs
├── images/                     # Phase 1, Phase 1.5, and Phase 1.6 ML evaluation & XAI visualizations
├── scripts/                    # Dataset reconstruction, training, error analysis, and CLI explanation scripts
├── tests/                      # Core ML, dataset reconstruction, explainer, and predictor unit tests
├── docker-compose.yml          # Full stack with bundled PostgreSQL container
└── docker-compose.external-db.yml  # Override connecting containerized backend to host PostgreSQL
```

### Frozen ML Model Summary

- **Dataset Source:** LIAR Benchmark Dataset (William Yang Wang, ACL 2017) — `true`/`mostly-true`/`half-true` mapped to `TRUE`; `barely-true`/`false`/`pants-fire` mapped to `FALSE` (`train_clean.csv`: 10,231 rows; `validation_clean.csv`: 1,284 rows; `test_clean.csv`: 1,283 rows).
- **Selected Model (`models/binary_baseline/model.joblib`):** `logreg_c0.5_balanced_sub` (TF-IDF unigrams/bigrams + Logistic Regression).
- **Frozen Model SHA-256:** `A733048A109679D3F615A8C4BF317C5FE41B4D64D2AEA2CA2DDEB41DDF6D60A0`
- **Held-Out Test Metrics (from `models/binary_baseline/metadata.json`, evaluated once):**
  - Accuracy: `0.6376`
  - Macro F1: `0.6332`
  - Weighted F1: `0.6385`
  - ROC-AUC: `0.6781`

Further technical reports live in [docs/DATASET_METHODOLOGY.md](docs/DATASET_METHODOLOGY.md), [docs/ML_FOUNDATION.md](docs/ML_FOUNDATION.md), [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md), [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md), and [docs/PRODUCTION_DEPLOYMENT.md](docs/PRODUCTION_DEPLOYMENT.md).

---

## Local Development Setup

### Prerequisites

- Python **3.12+**
- Node.js **20+** & npm
- PostgreSQL **16+** (running locally with database `veriscope_db` created)

### 1. Python Virtual Environment & Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

*(For runtime/backend-only environments, install `backend/requirements.txt`.)*

### 2. Configure Environment Files

Copy the provided templates and populate local values (never commit `.env` or `backend/.env`):

```powershell
Copy-Item backend\.env.example backend\.env
Copy-Item frontend\.env.example frontend\.env
```

### 3. Run Database Migrations & Start FastAPI Backend

```powershell
cd backend
alembic upgrade head
cd ..
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Start React + Vite Frontend

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. Interactive API docs are available at `http://127.0.0.1:8000/docs` when `VERISCOPE_ENABLE_DOCS=true`.

---

## Docker Setup

### Option A: Full Stack with Bundled PostgreSQL Container

1. Copy `.env.example` to `.env` (and optionally `backend/.env.example` to `backend/.env`) and replace placeholder secrets (`POSTGRES_PASSWORD`, `DATABASE_URL`, `JWT_SECRET_KEY`).
2. Validate and start containers:

```powershell
docker compose config -q
docker compose up -d --build
```

### Option B: Containerized Backend + Frontend Against Existing Host PostgreSQL

1. Set `DATABASE_URL=postgresql+psycopg://YOUR_USER:YOUR_PASSWORD@host.docker.internal:5432/veriscope_db` in `.env` (and `localhost` in `backend/.env` for host Alembic/CLI runs).
2. Run migrations if needed, then start with the external-DB override:

```powershell
docker compose -f docker-compose.yml -f docker-compose.external-db.yml config -q
docker compose -f docker-compose.yml -f docker-compose.external-db.yml up -d --build
```

The frontend is served via Nginx on `http://localhost:8080` (with `/api/` reverse-proxied to `backend:8000`).

---

## Environment Variables (Placeholders Only)

| Variable | Scope | Example Placeholder Value | Purpose |
| --- | --- | --- | --- |
| `ENVIRONMENT` / `VERISCOPE_ENV` | Backend / Compose | `development` or `production` | Enables strict production security checks |
| `LOG_LEVEL` / `VERISCOPE_LOG_LEVEL` | Backend | `INFO` | Logging verbosity |
| `VERISCOPE_ENABLE_DOCS` | Backend | `false` (prod) / `true` (dev) | Toggle `/docs`, `/redoc`, `/openapi.json` |
| `POSTGRES_DB` | Compose Postgres | `veriscope_db` | Bundled PostgreSQL database name |
| `POSTGRES_USER` | Compose Postgres | `veriscope_user` | Bundled PostgreSQL username |
| `POSTGRES_PASSWORD` | Compose Postgres | `REPLACE_WITH_STRONG_PASSWORD` | Bundled PostgreSQL password |
| `DATABASE_URL` | Backend / Alembic | `postgresql+psycopg://USER:PASSWORD@HOST:5432/veriscope_db` | SQLAlchemy PostgreSQL connection string |
| `RUN_MIGRATIONS` | Backend container | `true` | Run `alembic upgrade head` on startup |
| `JWT_SECRET_KEY` | Backend | `REPLACE_WITH_64_CHAR_RANDOM_HEX_SECRET` | HS256 JWT signing secret (`>= 32` chars) |
| `JWT_ALGORITHM` | Backend | `HS256` | JWT signing algorithm |
| `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` | Backend | `60` | Access token lifetime in minutes |
| `EVIDENCE_SEARCH_PROVIDER` | Backend | `auto` / `tavily` / `serper` / `mock` / `disabled` | External web evidence search backend |
| `TAVILY_API_KEY` | Backend | `REPLACE_WITH_TAVILY_API_KEY` | Tavily API credential (backend-only) |
| `SERPER_API_KEY` | Backend | `REPLACE_WITH_SERPER_API_KEY` | Optional Serper API credential (backend-only) |
| `CORS_ALLOWED_ORIGINS` / `VERISCOPE_CORS_ORIGINS` | Backend | `http://localhost:8080,http://127.0.0.1:5173` | Explicit comma-separated CORS allowlist |
| `GOOGLE_CLIENT_ID` | Backend | `REPLACE_WITH_CLIENT_ID.apps.googleusercontent.com` | Google OAuth Web Client ID |
| `GOOGLE_CLIENT_SECRET` | Backend | `REPLACE_WITH_GOOGLE_CLIENT_SECRET` | Optional auth-code flow secret |
| `GOOGLE_REDIRECT_URI` | Backend | `http://localhost:8080/login` | Authorized Google OAuth redirect URI |
| `VITE_API_BASE_URL` | Frontend | `/` (Docker) or `http://127.0.0.1:8000` (Vite) | API base URL used by React Axios client |
| `FRONTEND_PORT` / `BACKEND_PORT` | Compose | `8080` / `8000` | Host port mappings |

---

## API Endpoints

### Health & Model Metadata

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` & `/api/v1/health` | Public | Liveness, model load status, DB health summary |
| `GET` | `/ready` & `/api/v1/ready` | Public | Readiness check (`503` if model or DB unavailable) |
| `GET` | `/api/v1/model/info` | Public | Frozen ML model metadata, TF-IDF config, and frozen evaluation metrics |

### Authentication & User Account Management

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `POST` | `/api/v1/auth/register` | Public | Create local account (Argon2id password hash) and issue JWT |
| `POST` | `/api/v1/auth/login` | Public | Authenticate email + password and issue JWT |
| `GET` | `/api/v1/auth/me` | Bearer JWT | Return authenticated user profile |
| `POST` | `/api/v1/auth/logout` | Bearer JWT | Revoke current JWT ID (`jti`) |
| `GET` | `/api/v1/auth/google/config` | Public | Non-secret Google Sign-In availability & client ID |
| `POST` | `/api/v1/auth/google` | Public | Verify Google ID token / auth code and sign in or link account |
| `GET` | `/api/v1/users/me` | Bearer JWT | Get authenticated user profile |
| `PATCH` | `/api/v1/users/me` | Bearer JWT | Update `full_name`, `display_name`, `phone_number`, `avatar_url` |
| `POST` | `/api/v1/users/me/avatar` | Bearer JWT | Upload PNG/JPEG/WEBP/GIF avatar (<= 2 MB) to PostgreSQL |
| `DELETE` | `/api/v1/users/me/avatar` | Bearer JWT | Delete custom uploaded avatar from PostgreSQL |
| `GET` | `/api/v1/users/{user_id}/avatar` | Public | Stream user's PostgreSQL-stored custom profile image |
| `POST` | `/api/v1/users/me/password` | Bearer JWT | Change/set local password, increment `token_version`, rotate JWT |

### ML Classification, History, Fact-Checking & Support

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `POST` | `/api/v1/predict` | Optional JWT | Classify statement (`TRUE` / `FALSE` / `UNCERTAIN`) + local explanation |
| `POST` | `/api/v1/predict/batch` | Optional JWT | Batch classify up to 20 statements with per-item validation |
| `GET` | `/api/v1/history` | Bearer JWT | Paginated user-owned ML analysis history (`?prediction=TRUE\|FALSE\|UNCERTAIN`) |
| `GET` | `/api/v1/history/{analysis_id}` | Bearer JWT | Retrieve user-owned analysis record |
| `DELETE` | `/api/v1/history/{analysis_id}` | Bearer JWT | Delete user-owned analysis record |
| `POST` | `/api/v1/history/{analysis_id}/feedback` | Bearer JWT | Submit `helpful` / `not_helpful` feedback |
| `POST` | `/api/v1/fact-check/analyze` | Optional JWT | Extract claims, retrieve web evidence, assess stance & verdict |
| `GET` | `/api/v1/fact-check/history` | Bearer JWT | Paginated user-owned fact-check reports |
| `GET` | `/api/v1/fact-check/history/{report_id}` | Bearer JWT | Retrieve full fact-check report |
| `DELETE` | `/api/v1/fact-check/history/{report_id}` | Bearer JWT | Delete user-owned fact-check report |
| `GET` | `/api/v1/support/notes` | Bearer JWT | List user's saved support notes |
| `POST` | `/api/v1/support/notes` | Bearer JWT | Save support note to PostgreSQL |
| `DELETE` | `/api/v1/support/notes/{note_id}` | Bearer JWT | Delete user-owned support note |

---

## Testing Instructions

### Backend & ML Test Suite (`pytest`)

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests backend/tests
```

### Frontend Tests, Linting & Build

```powershell
cd frontend
npm test -- --run
npm run lint
npx tsc -b
npm run build
```

---

## Visualizations & Screenshots

### Generated ML Evaluation & Explainability Plots

- Class distribution & validation/test evaluations: `images/phase1/` (`test_confusion_matrix.png`, `test_roc_curve.png`, `test_prf_comparison.png`, `validation_model_comparison.png`)
- Phase 1.5 Error & Uncertainty Analysis: `images/phase1_5/` (`confidence_distribution.png`, `six_label_error_comparison.png`, `uncertainty_abstention_analysis.png`, `feature_importance.png`)
- Phase 1.6 Local Explanation Waterfalls: `images/phase1_6/` (`true_prediction_explanation.png`, `false_prediction_explanation.png`, `decision_score_waterfall.png`)

### Application UI Screenshots *(Placeholders — capture locally before adding to repo)*

- `docs/screenshots/landing-page.png` — Landing page overview
- `docs/screenshots/detection-workspace.png` — ML Classification & Local Feature Contribution Waterfall
- `docs/screenshots/fact-check-evidence.png` — Claim extraction, Primary vs. Secondary sources & Evidence Verdict
- `docs/screenshots/profile-and-security.png` — Account Profile, Avatar Upload & Password Management

---

## Current Limitations

- **Research ML Baseline Domain:** The frozen linear model was trained exclusively on 2007–2016 U.S. political claims from the LIAR dataset (`test accuracy: 0.6376`, `ROC-AUC: 0.6781`). Out-of-domain scientific, medical, or breaking-news claims rely heavily on the separate Evidence Retrieval module rather than the ML classifier.
- **Fact-Check Coverage:** Automated evidence stance classification operates over retrieved search snippets rather than full multi-document verification and requires external search API connectivity (`TAVILY_API_KEY` or `SERPER_API_KEY`) outside `mock` mode.
- **In-Process Logout Revocation:** While password changes revoke tokens persistently via PostgreSQL `users.token_version`, explicit `POST /api/v1/auth/logout` `jti` revocation currently uses per-process memory (`TokenRevocationStore`), suitable for single-worker deployments (multi-worker deployments should back `jti` revocation with shared storage such as Redis).
- **Frontend Token Storage:** The React SPA stores the Bearer JWT in `localStorage` for reload persistence; production hardening should consider `HttpOnly`, `Secure`, `SameSite` cookie authentication.
