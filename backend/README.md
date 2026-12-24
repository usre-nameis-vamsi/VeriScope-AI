# VeriScope AI Backend

FastAPI REST backend exposing the frozen Phase 1.4 TF-IDF + Logistic Regression baseline (`models/binary_baseline/model.joblib`) and Phase 1.6 local explainability engine (`src/explainability/local_explainer.py`), backed by PostgreSQL persistence (`veriscope_db`) via SQLAlchemy 2.x, psycopg 3, Alembic, Argon2 password hashing, and JWT Bearer authentication.

## API Endpoints

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | Public | Service status, model loading status, database connectivity status |
| `POST` | `/api/v1/auth/register` | Public | Register a new account (normalized email, Argon2 hash) and issue Bearer JWT |
| `POST` | `/api/v1/auth/login` | Public | Authenticate credentials and receive Bearer JWT |
| `GET` | `/api/v1/auth/me` | Bearer JWT | Return current authenticated user |
| `POST` | `/api/v1/auth/logout` | Bearer JWT | Revoke active JWT `jti` in server-side revocation store |
| `GET` | `/api/v1/users/me` | Bearer JWT | Get authenticated user profile |
| `PATCH` | `/api/v1/users/me` | Bearer JWT | Update authenticated user's `full_name` (email/password immutable here) |
| `POST` | `/api/v1/predict` | Optional JWT | Classify & explain statement; assigns `user_id` if authenticated or `NULL` if anonymous |
| `POST` | `/api/v1/predict/batch` | Optional JWT | Batch classification (up to 20 items) with independent per-item ownership persistence |
| `GET` | `/api/v1/model/info` | Public | Frozen model metadata, TF-IDF config, validation & frozen test metrics |
| `GET` | `/api/v1/history` | Bearer JWT | Paginated user-owned analysis history (`created_at` DESC, optional `prediction` filter) |
| `GET` | `/api/v1/history/{analysis_id}` | Bearer JWT | Full details for a user-owned record (`404` if missing or not owned) |
| `DELETE` | `/api/v1/history/{analysis_id}` | Bearer JWT | Delete user-owned record and cascade-delete its feedback (`404` if not owned) |
| `POST` | `/api/v1/history/{analysis_id}/feedback` | Bearer JWT | Submit `helpful`/`not_helpful` feedback on user-owned record (`404` if not owned) |

Interactive docs when running:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### Testing Authenticated Endpoints in Swagger
1. Call `POST /api/v1/auth/register` or `POST /api/v1/auth/login` in Swagger UI and copy the returned `access_token`.
2. Click **Authorize** at the top-right of `/docs`, paste the `access_token` into the HTTP Bearer dialog, and confirm.
3. Subsequent `/api/v1/auth/me`, `/api/v1/users/me`, `/api/v1/predict`, and `/api/v1/history*` calls include `Authorization: Bearer <token>`.

## Authentication Architecture & Anonymous-History Policy

- **Password Hashing:** Uses `argon2-cffi` (`PasswordHasher`, Argon2id). Plaintext passwords are never stored, and `hashed_password` is never serialized in API responses.
- **Email Normalization:** All emails are trimmed and lowercased prior to lookup and storage (`ix_users_email` unique index).
- **Login Enumeration Mitigation:** Missing accounts execute dummy Argon2 verification work and return the same generic `401 Invalid email or password.` message as wrong-password attempts.
- **JWT Tokens & Logout:** Uses PyJWT (`HS256` default) with `sub`, `type="access"`, `jti`, `iat`, and `exp`. `POST /api/v1/auth/logout` revokes the token's `jti` in the in-memory `TokenRevocationStore` (for multi-worker production deployments, replace with Redis or short-lived access + refresh rotation).
- **Frontend Token Storage Trade-off:** The development React client stores the Bearer JWT in `localStorage` to restore sessions across page reloads. Because `localStorage` is accessible to same-origin scripts (vulnerable to XSS), production deployments should evaluate `HttpOnly`, `Secure`, `SameSite` cookie flows.
- **User Ownership & Anonymous Policy:**
  - `analysis_history.user_id` is a nullable UUID FK (`ON DELETE SET NULL`) referencing `users.id`.
  - Pre-existing anonymous records and unauthenticated `/predict` calls store `user_id = NULL` and are **never** reassigned to new users.
  - All `/api/v1/history*` routes require authentication and filter strictly by `AnalysisHistory.user_id == current_user.id`. Cross-user or ownerless record lookups return `404 Not Found` to avoid leaking record existence.

## Database Setup & Non-Destructive Migrations

1. Back up `veriscope_db` before applying schema migrations (e.g., via `pg_dump` or pgAdmin 4 Backup).
2. Copy `backend\.env.example` to `backend\.env` (never commit `.env` files) and configure `DATABASE_URL` and a secure `JWT_SECRET_KEY`:

```powershell
Copy-Item backend\.env.example backend\.env
```

Example placeholder variables in `backend/.env`:

```env
DATABASE_URL=postgresql+psycopg://YOUR_POSTGRES_USERNAME:YOUR_POSTGRES_PASSWORD@localhost:5432/veriscope_db
JWT_SECRET_KEY=REPLACE_WITH_SECURE_RANDOM_HEX_SECRET
JWT_ALGORITHM=HS256
JWT_ACCESS_TOKEN_EXPIRE_MINUTES=60
```

3. Inspect current migration status and apply Phase 5 migration (`0002_add_users_and_auth`, stored in `backend/alembic/versions/0002_add_users_and_history_user_id.py`) from inside `backend/`:

```powershell
Set-Location backend
..\.venv\Scripts\python.exe -m alembic current
..\.venv\Scripts\python.exe -m alembic upgrade head
Set-Location ..
```

`0002_add_users_and_auth` creates the `users` table and adds nullable `user_id` + index `ix_analysis_history_user_id` to `analysis_history` without dropping tables or altering existing records.

`0003_add_fact_check_tables` adds the Phase 6 normalized investigation tables (`fact_check_reports`, `extracted_claims`, `retrieved_evidence`, `evidence_assessments`) with UUID primary keys, cascade cleanup on report deletion, and `user_id` ownership indexes.

## Phase 6 Evidence Retrieval & Fact-Checking Architecture

- **Claim Extraction (`backend/app/services/evidence/claim_extractor.py`):** Validates length (`1–10,000` chars), splits sentences while preserving abbreviations/decimals, strips non-essential introductory prefixes while retaining `original_text` verbatim, and generates concise search queries (`<= 160` chars).
- **Configurable Search Providers (`backend/app/services/evidence/search_provider.py`):**
  - `EVIDENCE_SEARCH_PROVIDER`: `auto` (default), `mock`, `tavily` (`TAVILY_API_KEY`), `serper` (`SERPER_API_KEY`), `wikipedia`, or `disabled`.
  - In `auto` mode without API keys, falls back to `MockSearchProvider` (`is_mock=True`), which returns explicitly `[MOCK FIXTURE]`-labelled entries and never claims live external research.
  - Enforces SSRF validation (blocks `localhost`, private/loopback/link-local IPs, non-HTTP(S) schemes, embedded credentials, and internal DNS targets) plus timeouts and `429` handling.
- **Normalization, Source Credibility & Independence (`evidence_normalizer.py`, `source_credibility.py`, `evidence_analyzer.py`):**
  - Strips HTML/control chars, removes tracking params (`utm_*`, `fbclid`, `gclid`), deduplicates canonical URLs, and normalizes publisher domains (preserving multi-part suffixes such as `isro.gov.in` and `bbc.co.uk`).
  - Annotates transparent document-aware provenance (`official_primary_record`, `original_research_or_dataset`, `secondary_academic_literature`, `recognized_secondary_reporting`, `general_web`), keeping academic review/publisher domains such as `springer.com` and unverified `.edu` commentary as `secondary` unless original-study/dataset cues apply.
  - Classifies sources as `SUPPORTING`, `CONTRADICTING`, `NEUTRAL`, or `INSUFFICIENT_INFORMATION` using sentence-level focus matching, explicit agreement/disagreement phrases, benign negation idiom filtering, question/hypothetical separation, numeric/date consistency, and directional antonyms.
- **Fact-Check Endpoints & Ownership Policy:**
  - `POST /api/v1/fact-check/analyze` (optional JWT; sliding-window rate limit via `EVIDENCE_RATE_LIMIT_PER_MINUTE=30`): saves reports for authenticated users and returns unpersisted reports (`persisted=false`) for anonymous callers. Separates `ml_linguistic_assessment` from external evidence verdicts.
  - `GET /api/v1/fact-check/history`, `GET /api/v1/fact-check/history/{report_id}`, `DELETE /api/v1/fact-check/history/{report_id}` (Bearer JWT required; strict `user_id` scoping returning `404` on inaccessible/cross-user IDs).

## Running Backend & Tests

Start FastAPI from the inner project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Run the complete Python test suite (uses isolated temporary SQLite databases and never modifies your PostgreSQL database):

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests backend/tests
```

## Responsible AI & Known Limitations

- Predictions reflect statistical n-gram patterns from the PolitiFact LIAR dataset and do **not** verify factual truth.
- Automated snippet comparison evaluates lexical, numeric, and polarity consistency on search excerpts rather than full primary-source documents.
- Without `TAVILY_API_KEY` or `SERPER_API_KEY` configured, `auto` mode uses simulated `mock` fixtures clearly tagged `is_mock: true`.
- Email/password reset workflows, email verification, multi-worker Redis token/rate-limit stores, and role-based authorization are deferred to future iterations.
