# VeriScope AI — Intelligent Fake News & Misinformation Detection Platform

**Detect Misinformation. Verify with Evidence. Build Trust.**

VeriScope AI is a full-stack misinformation analysis platform that cleanly separates **statistical ML linguistic pattern classification** (a frozen TF-IDF + Logistic Regression baseline trained on the LIAR dataset) from **external evidence-based fact-checking** (claim extraction, claim-aware authoritative retrieval, provenance classification, subject-predicate & numeric reasoning, and citation transparency).

> [!IMPORTANT]
> **Responsible AI Boundary:** The machine-learning classifier analyzes *linguistic style patterns* learned from 2007–2016 LIAR political statements (`1.0.0-logreg-c0.5-balanced`, default abstention threshold `0.60`) and **never verifies factual truth**. Independent factual verification belongs exclusively to the separate Evidence Fact-Checking pipeline and primary-source review.

---

## Key Features

- **ML Detection Workspace (`/dashboard`)**: Single-statement linguistic prediction (`TRUE` / `FALSE` / `UNCERTAIN` below `0.60` confidence), per-feature local TF-IDF × coefficient waterfall explanations, OOV vocabulary coverage warnings, and a direct handoff button to **Verify with Evidence**.
- **Dual-Mode Batch Workspace (`/batch`)**:
  - **Mode A — ML Linguistic Batch**: Fast frozen linear classification across up to 20 statements with configurable abstention threshold.
  - **Mode B — Evidence Verification Batch**: Multi-claim external retrieval with bounded concurrency, SSRF URL validation, safe citation link rendering, and explicit separation of ML vs. evidence results.
- **Evidence Fact-Check Engine (`/fact-check`)**:
  - Conservative sentence/clause claim extraction with omitted-claim coverage tracking (`complete`, `partial_support_incomplete`, `incomplete_coverage`).
  - Claim-aware retrieval via Tavily (with Serper/mock fallbacks), SSRF IP/scheme filtering, response size caps (`2 MB`), single-flight deduplication, and privacy-scoped TTL caching.
  - Provenance-aware classification (`SUPPORTING`, `CONTRADICTING`, `NEUTRAL`, `INSUFFICIENT_INFORMATION`) handling negations, historical vs. current beliefs, comparative polarity, subject-predicate alignment (e.g., rotation vs. revolution), zero-quantity contradictions, and syndicated source independence.
- **PostgreSQL Persistence & User Accounts**:
  - JWT authentication (`HS256`) + Argon2id password hashing + token version revocation + optional Google Identity Services / OAuth login.
  - Isolated per-user ML history (`analysis_history`), feedback (`analysis_feedback`), saved fact-check reports (`fact_check_reports`, `extracted_claims`, `retrieved_evidence`, `evidence_assessments`), PostgreSQL binary avatar uploads, and support notes (`support_notes`).
  - Production default (`PERSIST_ANONYMOUS_PREDICTIONS=false`) prevents unauthenticated traffic from growing database tables.
- **Security Hardening**: Process-local bounded sliding-window rate limiting with `Retry-After` headers, trusted-proxy `X-Forwarded-For` parsing, `TrustedHostMiddleware`, request body size caps (`413`), Nginx CSP/HSTS-ready security headers, and strict XSS-safe URL scheme checks on frontend citation links.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Machine Learning & XAI** | Python 3.12, Scikit-learn (`1.10.0`), NumPy, Pandas, SciPy, Joblib, NLTK |
| **Backend API & Auth** | FastAPI (`0.168.3`), Starlette, Uvicorn, Pydantic (`2.14.4`), PyJWT (`2.15.1`), Argon2-cffi (`25.1.0`), Google Auth |
| **Database & Migrations** | PostgreSQL 16, SQLAlchemy (`2.1.10`), Alembic (`1.20.1`, revisions `0001`–`0008`), `psycopg[binary]` (`3.3.10`) |
| **Evidence Retrieval** | Tavily Search API (server-side), custom SSRF guard, bounded in-memory TTL cache |
| **Frontend SPA** | React (`18.3.1`), TypeScript (`~5.6.2`), Vite (`6.0.5`), Tailwind CSS, React Router, Axios, Recharts, Lucide Icons |
| **Containerization & Proxy** | Docker, Docker Compose, Nginx `1.27-alpine` |
| **Testing & CI** | Pytest (`9.2.0`), Vitest (`2.1.8`), React Testing Library, ESLint, GitHub Actions CI & Security workflows |

---

## Architecture Overview

```mermaid
flowchart LR
    U[Browser / Client] -->|HTTPS / Port 8080| NGX[Nginx 1.27 Reverse Proxy + React SPA]
    NGX -->|Static Assets & CSP Headers| UI[Route-Lazy React + TS Frontend]
    NGX -->|/api/v1/*| API[FastAPI Backend :8000]
    API --> MW[Security Headers, TrustedHost & Rate Limiters]
    MW --> ML[Frozen TF-IDF + LogReg Pipeline + Local XAI]
    MW --> EV[Evidence Engine: Claim Extractor, Retriever, Analyzer]
    EV -->|SSRF-Guarded HTTPS| TAV[Tavily Search API]
    API -->|SQLAlchemy + Alembic| PG[(PostgreSQL 16 / veriscope_db)]
```

Detailed system diagrams, frozen ML evaluation summary, request lifecycles, and caching/rate-limiting trade-offs live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Frozen ML Baseline Summary

| Attribute | Value |
| --- | --- |
| **Artifact Path** | `models/binary_baseline/model.joblib` |
| **Model Version** | `1.0.0-logreg-c0.5-balanced` |
| **Default Abstention Threshold** | `0.60` (`predict_proba` below `0.60` returns `UNCERTAIN`) |
| **Training Dataset** | LIAR benchmark (`train_clean.csv` / `validation_clean.csv` / `test_clean.csv`) |
| **Held-Out Test Metrics** | Accuracy `0.6376` · Macro F1 `0.6332` · Weighted F1 `0.6385` · ROC-AUC `0.6781` |
| **Verification Checksum (SHA-256)** | `A733048A109679D3F615A8C4BF317C5FE41B4D64D2AEA2CA2DDEB41DDF6D60A0` |

> Original Slash Mark baseline files (`DataPrep.py`, `FeatureSelection.py`, `classifier.py`, `prediction.py`, `front.py`, `final-fnd.ipynb`, `liar_dataset/`, `train.csv`, `test.csv`, `valid.csv`) are preserved intact in the repository. See [docs/ML_FOUNDATION.md](docs/ML_FOUNDATION.md), [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md), and [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md).

---

## Local Development Setup

### Prerequisites

- **Python 3.12+**
- **Node.js 20+** and npm
- **PostgreSQL 16+** (with an existing `veriscope_db` database for local host runs)

### 1. Create Python Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt -r backend/requirements.txt
```

### 2. Configure Environment Files (Never Commit `.env` Files)

```powershell
Copy-Item backend\.env.example backend\.env
Copy-Item frontend\.env.example frontend\.env
```

Fill in `DATABASE_URL`, a 32+ character `JWT_SECRET_KEY`, and optionally `TAVILY_API_KEY` and `GOOGLE_CLIENT_ID`.

### 3. Apply Alembic Migrations & Start FastAPI

```powershell
alembic -c backend/alembic.ini upgrade head
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Start Frontend Development Server

```powershell
cd frontend
npm ci
npm run dev
```

Visit `http://127.0.0.1:5173`. Swagger UI is available at `http://127.0.0.1:8000/docs` when `VERISCOPE_ENABLE_DOCS=true`.

---

## Docker Setup

### Option A: Bundled PostgreSQL Stack

```powershell
Copy-Item .env.example .env
# Edit .env and replace all placeholder secrets
docker compose config --quiet
docker compose up -d --build --wait
```

### Option B: External Host PostgreSQL (`veriscope_db`)

```powershell
docker compose -f docker-compose.yml -f docker-compose.external-db.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.external-db.yml up -d --build --wait
```

### Option C: Strict Production Overlay

```powershell
docker compose -f docker-compose.yml -f docker-compose.prod.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build --wait
```

The containerized application serves the React SPA + Nginx reverse proxy at `http://localhost:8080`. Full operational details, least-privilege DB role setup, backups, and TLS proxy instructions are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## Environment Variables (Placeholders Only)

| Variable | Scope | Placeholder Example | Purpose |
| --- | --- | --- | --- |
| `ENVIRONMENT` / `VERISCOPE_ENV` | Backend | `development` or `production` | Activates strict production startup guards |
| `VERISCOPE_ENABLE_DOCS` | Backend | `false` (prod) / `true` (dev) | Controls `/docs`, `/redoc`, `/openapi.json` |
| `PERSIST_ANONYMOUS_PREDICTIONS` | Backend | `false` (prod) / `true` (dev) | Prevents anonymous DB growth in production |
| `DATABASE_URL` | Backend / Alembic | `postgresql+psycopg://USER:PASSWORD@HOST:5432/veriscope_db` | PostgreSQL connection URI |
| `RUN_MIGRATIONS` | Backend Docker | `true` | Runs `alembic upgrade head` on container start |
| `JWT_SECRET_KEY` | Backend | `REPLACE_WITH_64_HEX_CHARACTER_SECRET` | HS256 JWT signing key (`>= 32` chars) |
| `CORS_ALLOWED_ORIGINS` | Backend | `http://localhost:8080,http://127.0.0.1:5173` | Explicit origin allowlist |
| `TRUSTED_HOSTS` | Backend | `localhost,127.0.0.1,backend` | `TrustedHostMiddleware` allowlist |
| `TRUSTED_PROXY_IPS` | Backend | `172.16.0.0/12,127.0.0.1` | Reverse proxies trusted for `X-Forwarded-For` |
| `EVIDENCE_SEARCH_PROVIDER` | Backend | `auto` / `tavily` / `mock` / `disabled` | External evidence retrieval mode |
| `TAVILY_API_KEY` | Backend | `REPLACE_WITH_TAVILY_API_KEY` | Server-side Tavily credential |
| `GOOGLE_CLIENT_ID` | Backend | `REPLACE_WITH_CLIENT_ID.apps.googleusercontent.com` | Google Sign-In OAuth client ID |
| `GOOGLE_CLIENT_SECRET` | Backend | `REPLACE_WITH_GOOGLE_CLIENT_SECRET` | Auth-code exchange secret (never in frontend) |
| `GOOGLE_REDIRECT_URI` | Backend | `http://localhost:8080/login` | Validated redirect URI for auth-code exchange |
| `VITE_API_BASE_URL` | Frontend build | `/` (Docker) or `http://127.0.0.1:8000` (Vite) | API base URL |

See [.env.example](.env.example), [.env.production.example](.env.production.example), and [backend/.env.example](backend/.env.example) for rate-limit, concurrency, and cache tuning flags.

---

## API Overview

Full request/response contracts, authentication semantics, and rate-limit headers are documented in [docs/API.md](docs/API.md). Core route groups:

- **Health & Model**: `GET /api/v1/health`, `GET /api/v1/ready`, `GET /api/v1/model/info`
- **Authentication & Profile**: `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `POST /api/v1/auth/google`, `GET /api/v1/auth/google/config`, `GET /api/v1/auth/me`, `POST /api/v1/auth/logout`, `GET|PATCH /api/v1/users/me`, `POST|DELETE /api/v1/users/me/avatar`, `GET /api/v1/users/{user_id}/avatar`, `POST /api/v1/users/me/password`
- **ML & History**: `POST /api/v1/predict`, `POST /api/v1/predict/batch`, `GET /api/v1/history`, `GET|DELETE /api/v1/history/{analysis_id}`, `POST /api/v1/history/{analysis_id}/feedback`
- **Fact-Check & Support**: `POST /api/v1/fact-check/analyze`, `POST /api/v1/fact-check/batch`, `GET /api/v1/fact-check/history`, `GET|DELETE /api/v1/fact-check/history/{report_id}`, `GET|POST /api/v1/support/notes`, `DELETE /api/v1/support/notes/{note_id}`

---

## Testing & Quality Checks

### Backend & ML (`pytest`)

```powershell
.\.venv\Scripts\python.exe -m pytest tests backend/tests -v
```

### Frontend (`vitest`, ESLint, TypeScript, Vite)

```powershell
cd frontend
npx vitest run --no-file-parallelism
npm run lint
npx tsc -b
npm run build
```

---

## Limitations & Security Policy

- **Domain Boundary**: The ML model was trained on historical LIAR political statements and exhibits domain shift on medical, scientific, and breaking-news topics; OOV coverage notices highlight unfamiliar phrasing.
- **Process-Local Cache & Rate Limiting**: `BoundedRetrievalCache`, `BoundedRateLimiter`, and `TokenRevocationStore` are single-process in-memory stores with LRU bounds, designed so single-instance production deployments never require Redis. Multi-worker deployments require external shared state (e.g., Redis) for cross-worker consistency.
- **Security Threat Model & Disclosure**: See [SECURITY.md](SECURITY.md) for security controls, SSRF/XSS/JWT design choices, and vulnerability reporting instructions.
- **Release History**: See [CHANGELOG.md](CHANGELOG.md).

---

## License

This repository preserves the existing MIT License in [LICENSE](LICENSE) (`Copyright (c) 2018 Nishit Patel`).
