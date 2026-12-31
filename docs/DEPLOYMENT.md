# VeriScope AI — Production Deployment Runbook

This runbook supplements [PRODUCTION_DEPLOYMENT.md](PRODUCTION_DEPLOYMENT.md) with Phase 8.8 security hardening, PostgreSQL role isolation, TLS proxy guidance, backup/restore verification, and operational trade-offs.

---

## 1. Security-Hardened Production Compose Overlay

Use `docker-compose.prod.yml` alongside `docker-compose.yml` when deploying publicly:

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build --wait
```

What `docker-compose.prod.yml` enforces:

- Sets `ENVIRONMENT=production`, `VERISCOPE_ENV=production`, `VERISCOPE_ENABLE_DOCS=false`, and `PERSIST_ANONYMOUS_PREDICTIONS=false`.
- Clears any host port binding on the `backend` container (`ports: !reset []`) so Uvicorn is reachable only internally through Nginx (`/api/*`).
- Fails Compose evaluation immediately if `TAVILY_API_KEY`, `CORS_ALLOWED_ORIGINS`, or `TRUSTED_HOSTS` are omitted.
- Mounts `backend/.env` when present without allowing empty Google OAuth Compose variables to overwrite configured values.

---

## 2. TLS, HSTS & Trusted Proxy Configuration

Terminate HTTPS/TLS at your edge reverse proxy (e.g., Caddy, Nginx edge gateway, Cloudflare, or AWS ALB) in front of the `frontend` Nginx container (`port 80`):

1. Configure your TLS edge proxy to send:
   - `Strict-Transport-Security: max-age=31536000; includeSubDomains` (set ONLY on HTTPS edge responses, never over plain HTTP).
   - `X-Forwarded-For` and `X-Forwarded-Proto: https`.
2. In `.env` / `backend/.env`, set:
   - `TRUSTED_PROXY_IPS=<docker-bridge-or-edge-proxy-cidr>` (for example `172.16.0.0/12,127.0.0.1`) so `resolve_client_ip` parses `X-Forwarded-For` **only** when requests arrive from trusted proxies and ignores spoofed client headers otherwise.
   - `TRUSTED_HOSTS=your-domain.example,frontend,backend,localhost` (never leave `*` in public production).
   - `CORS_ALLOWED_ORIGINS=https://your-domain.example`.
3. Update `frontend/nginx.conf` `Content-Security-Policy` if deploying on custom OAuth or asset domains; currently it permits `'self'` and Google Identity Services (`https://accounts.google.com/gsi/...`) and blocks `<object>`/`<embed>` and inline scripts.

---

## 3. Least-Privilege PostgreSQL Setup & Maintenance

Instead of connecting the web backend as a PostgreSQL superuser (`postgres`), create a dedicated schema/application role on your database server:

```sql
-- Run once as PostgreSQL admin before production cutover
CREATE ROLE veriscope_app WITH LOGIN PASSWORD 'REPLACE_WITH_STRONG_DB_PASSWORD';
GRANT CONNECT ON DATABASE veriscope_db TO veriscope_app;
GRANT USAGE, CREATE ON SCHEMA public TO veriscope_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO veriscope_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO veriscope_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO veriscope_app;
```

### Backup & Restore Procedure (`pg_dump` / `pg_restore`)

```bash
# Compressed custom-format backup (host PostgreSQL)
pg_dump -U postgres -h localhost -Fc -f veriscope_db_$(date +%Y%m%d).dump veriscope_db

# Restore verification into an isolated staging database (never overwrite production blindly)
createdb -U postgres veriscope_db_restore_test
pg_restore -U postgres -d veriscope_db_restore_test --no-owner veriscope_db_YYYYMMDD.dump
```

### Optional 30-Day Retention Cleanup for Legacy Unowned Rows

New anonymous `/predict` traffic does not persist rows when `PERSIST_ANONYMOUS_PREDICTIONS=false`. To inspect or prune old unowned (`user_id IS NULL`) rows older than 30 days after backing up:

```sql
-- Preview count first
SELECT COUNT(*) FROM analysis_history
WHERE user_id IS NULL AND created_at < NOW() - INTERVAL '30 days';

-- Delete unowned ML rows (> 30 days old)
DELETE FROM analysis_history
WHERE user_id IS NULL AND created_at < NOW() - INTERVAL '30 days';
```

*(Authenticated user rows where `user_id IS NOT NULL` are untouched.)*

---

## 4. Single-Instance, Managed DB & Avatar Persistence

- **Single-Instance vs. Multi-Worker Caveats**:
  - `backend/Dockerfile` runs a single Uvicorn process (`uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`).
  - Process-local protections (`BoundedRetrievalCache`, `BoundedRateLimiter`, `TokenRevocationStore`) require **no Redis** in single-instance deployments.
  - If scaling horizontally behind a load balancer (`replicas > 1`), replace per-process stores with a shared Redis backend so rate limits, cache entries, and logout `jti` revocations remain consistent across workers.

- **Avatar Persistence & Fresh Managed PostgreSQL Initialization**:
  - Uploaded profile images (`POST /api/v1/users/me/avatar`, max `2 MB` PNG/JPEG/WEBP/GIF) are persisted directly inside PostgreSQL `users.avatar_data` (`BYTEA`) — no shared local filesystem volume or S3 bucket is required.
  - On a fresh managed PostgreSQL database (with TLS enabled via `?sslmode=require` in `DATABASE_URL`), running `alembic -c backend/alembic.ini upgrade head` initializes all tables (`users`, `analysis_history`, `analysis_feedback`, `fact_check_reports`, `extracted_claims`, `retrieved_evidence`, `evidence_assessments`, `support_notes`) without importing local development user or history records.

---

## 5. Frozen Model Checksum Verification

Before deploying, confirm the serialized baseline classifier matches the approved checksum:

```powershell
Get-FileHash models\binary_baseline\model.joblib -Algorithm SHA256
# Expected: A733048A109679D3F615A8C4BF317C5FE41B4D64D2AEA2CA2DDEB41DDF6D60A0
```
