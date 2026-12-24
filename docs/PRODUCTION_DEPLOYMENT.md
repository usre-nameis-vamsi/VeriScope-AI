# VeriScope AI — Production Deployment & Operations Guide

> **Tagline:** *Detect Misinformation. Verify with Evidence. Build Trust.*

This guide documents how to configure, containerize, migrate, monitor, and operate **VeriScope AI** safely in production without modifying or losing existing data in `veriscope_db` or altering the frozen Phase 1.4 ML baseline (`models/binary_baseline/model.joblib`).

---

## 1. Production Architecture

```text
Browser / Client
   │  HTTPS (terminated at edge proxy / load balancer)
   ▼
frontend (Nginx 1.27 Alpine — port 80 / host 8080)
   ├── Static React + TypeScript SPA (`/`, `/dashboard`, `/batch`, `/fact-check`, `/history`, `/model`, `/login`, `/register`, `/profile`)
   └── Reverse Proxy `/api/*` ──► backend (Python 3.12 Slim + Uvicorn — internal port 8000)
                                    ├── Frozen Phase 1.4 TF-IDF + Logistic Regression (`models/binary_baseline/model.joblib`)
                                    ├── Phase 1.6 Local XAI (`src/explainability/local_explainer.py`)
                                    ├── Phase 6.2 Evidence Engine (Tavily / Serper / Mock fallback, server-side only)
                                    └── PostgreSQL 16 (`veriscope_db` via SQLAlchemy + Alembic, internal network only)
```

---

## 2. Prerequisites

- **Containerized deployment:** Docker Engine 24+ (or Docker Desktop) with Docker Compose v2 (`docker compose version`).
- **Host / bare-metal deployment:** Python 3.12.10, Node.js 20+, PostgreSQL 15/16+, and a reverse proxy (Nginx / Caddy / cloud ALB) terminating TLS.

---

## 3. Environment Variables Reference

Templates are provided at the repository root:

- [`.env.example`](../.env.example) — Docker Compose local/staging template.
- [`.env.production.example`](../.env.production.example) — Strict production template.
- [`backend/.env.example`](../backend/.env.example) — Host backend local dev template.
- [`frontend/.env.example`](../frontend/.env.example) — Host Vite dev template.

| Variable | Required in Prod | Description |
|---|---|---|
| `ENVIRONMENT` / `VERISCOPE_ENV` | Yes (`production`) | Enables strict startup validation (CORS, JWT secret strength, DB URL). |
| `DATABASE_URL` | Yes | SQLAlchemy URL (`postgresql+psycopg://USER:PASS@HOST:5432/veriscope_db`). |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | Bundled Compose | Credentials used by the `postgres` container in `docker-compose.yml`. |
| `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, `DB_POOL_RECYCLE`, `DB_CONNECT_TIMEOUT` | Optional | SQLAlchemy pool tuning (`5`, `10`, `1800`, `5` seconds). |
| `RUN_MIGRATIONS` | Optional (`true`) | Runs non-destructive `alembic upgrade head` in `backend/docker-entrypoint.sh` before starting Uvicorn. |
| `JWT_SECRET_KEY` | Yes (>= 32 chars) | Cryptographically random secret; placeholders & short keys fail startup in production. |
| `JWT_ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES` | Optional | Default `HS256`, `60` minutes. |
| `EVIDENCE_SEARCH_PROVIDER` | Recommended (`tavily`) | `auto`, `mock`, `tavily`, `serper`, `wikipedia`, or `disabled`. |
| `TAVILY_API_KEY` | For live Tavily | Kept strictly on the backend; never expose via `VITE_*` variables. |
| `CORS_ALLOWED_ORIGINS` / `VERISCOPE_CORS_ORIGINS` | Yes | Explicit comma-separated `http(s)://` origins. Wildcard `*` is rejected in production. |
| `VITE_API_BASE_URL` | Build-time (`/` in Docker) | `/` routes frontend API calls through same-origin Nginx `/api/` reverse proxy. |
| `VERISCOPE_ENABLE_DOCS` | Optional (`false` in prod) | Controls `/docs`, `/redoc`, and `/openapi.json` exposure. |
| `LOG_LEVEL` / `VERISCOPE_LOG_LEVEL` | Optional (`INFO`) | Structured single-line JSON logging with automatic token/password redaction. |

Generate a production JWT secret cleanly:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

---

## 4. Bundled Docker Compose Deployment

1. Copy `.env.production.example` to `.env` and fill real credentials (`POSTGRES_PASSWORD`, `DATABASE_URL`, `JWT_SECRET_KEY`, `TAVILY_API_KEY`, `CORS_ALLOWED_ORIGINS`):

   ```bash
   cp .env.production.example .env
   ```

2. Inspect the resolved Compose configuration (fails immediately if required secrets are missing):

   ```bash
   docker compose config
   ```

3. Build and start the stack:

   ```bash
   docker compose build
   docker compose up -d
   ```

4. Verify readiness and liveness:

   ```bash
   curl -fsS http://127.0.0.1:8000/health
   curl -fsS http://127.0.0.1:8000/ready
   curl -fsS http://127.0.0.1:8080/nginx-health
   ```

---

## 5. Connecting to an Existing External PostgreSQL (`veriscope_db`)

If `veriscope_db` already runs outside Docker (for example on Windows PostgreSQL managed via pgAdmin 4 with existing `users`, `analysis_history`, and `fact_check_reports` rows):

1. **Do NOT create or reset a second database.** Back up your existing database first:

   ```bash
   pg_dump -h localhost -U YOUR_PG_USER -d veriscope_db -Fc -f veriscope_backup_$(date +%F).dump
   ```

2. Set `DATABASE_URL` in `.env` using `host.docker.internal` instead of `localhost`:

   ```env
   DATABASE_URL=postgresql+psycopg://YOUR_PG_USER:YOUR_PG_PASSWORD@host.docker.internal:5432/veriscope_db
   ```

3. Ensure PostgreSQL `pg_hba.conf` and `postgresql.conf` permit connections from the Docker bridge subnet (only on private/local interfaces, never `0.0.0.0` publicly without SSL/firewall rules).

4. Start **only** `backend` and `frontend` using [`docker-compose.external-db.yml`](../docker-compose.external-db.yml):

   ```bash
   docker compose -f docker-compose.yml -f docker-compose.external-db.yml up -d --build
   ```

5. Migrations (`alembic upgrade head`) are non-destructive and forward-only; existing rows remain intact.

---

## 6. Health vs. Readiness Monitoring

| Endpoint | Purpose | HTTP Status Behavior |
|---|---|---|
| `GET /health` & `GET /api/v1/health` | **Liveness** probe | `200 OK` while the FastAPI process is alive (`status: healthy \| degraded`). Never exposes paths or secrets. |
| `GET /ready` & `GET /api/v1/ready` | **Readiness** probe | `200 OK` when the frozen ML model is loaded and PostgreSQL passes `SELECT 1` (`not_ready` -> `503 Service Unavailable` when model or required DB fails). Reports safe evidence provider name & mode (`live \| mock \| disabled`). |
| `GET /nginx-health` | **Frontend container** probe | `200 OK` (`ok`) from Nginx. |

---

## 7. Database Backup & Restore

- **Backup (Docker Postgres):**
  ```bash
  docker exec veriscope_postgres pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc > veriscope_backup.dump
  ```
- **Restore (into a clean target DB only):**
  ```bash
  docker exec -i veriscope_postgres pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --no-owner < veriscope_backup.dump
  ```
- Never run `alembic downgrade` against a live production database without taking a verified `pg_dump` backup first.

---

## 8. Security Hardening & Known Production Trade-offs

- **Startup Guards:** In `production`, FastAPI refuses wildcard `*` CORS origins, invalid CORS schemes, placeholder/missing `DATABASE_URL`, and missing/short/placeholder `JWT_SECRET_KEY`.
- **Headers & Redaction:** Both Nginx and FastAPI attach `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy`. API responses include `Cache-Control: no-store`. Structured logs mask `Bearer` tokens, `tvly-*` keys, and database URL passwords.
- **Database Isolation:** `postgres` in `docker-compose.yml` publishes **no** public host ports by default and is reachable only inside `veriscope_net`.
- **Token Storage Trade-off:** Currently the React client stores JWT access tokens in `localStorage` (`frontend/src/context/AuthContext.tsx`). While simple for SPA + bearer APIs, `localStorage` is readable by injected scripts if an XSS vulnerability occurs. Recommended next-stage upgrade for internet-facing deployments: issue **HttpOnly, Secure, SameSite=Lax** cookies on the same origin behind HTTPS/Nginx with CSRF protection.
- **Single-Worker vs. Multi-Worker Scaling:** `backend/docker-entrypoint.sh` defaults to `--workers 1` because `TokenRevocationStore` and `SlidingWindowRateLimiter` are currently in-process. Before increasing `UVICORN_WORKERS > 1` or scaling horizontally across containers, back token revocation and rate limiting with shared **Redis**.
- **External Content Safety:** Retrieved web evidence snippets come from untrusted third-party pages; never render raw HTML from external evidence sources and treat ML/evidence outputs strictly as analytical support, not verified factual truth.

---

## 9. Troubleshooting & Rollback

- **503 on `/ready`:** Check `docker compose logs backend` for `Database unreachable` (credentials, `host.docker.internal` firewall, or DB still starting).
- **CORS errors in browser:** Ensure `CORS_ALLOWED_ORIGINS` matches the exact scheme + host + port users open (or keep `VITE_API_BASE_URL=/` behind Nginx same-origin proxying).
- **Rollback:** Pin the previous image tag, restore the pre-deploy `pg_dump` if schema changed, and restart with `docker compose up -d`.
