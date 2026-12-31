# Changelog

All notable engineering releases of **VeriScope AI** are documented in this file.

> **Versioning Note:** The application version (`v1.0.0`) tracks the full-stack platform release. The frozen LIAR research classifier retains its model identifier (`1.0.0-logreg-c0.5-balanced`, default threshold `0.60`, SHA-256 `A733048A109679D3F615A8C4BF317C5FE41B4D64D2AEA2CA2DDEB41DDF6D60A0`) across all platform releases.

---

## [1.0.0] — Unreleased / Phase 8.8 Release Preparation

### Added
- **Phase 8.8 Reliability & Security Hardening**:
  - Zero-quantity / debt-elimination reasoning in `EvidenceAnalyzer` respecting geographic scope, fiscal metric category, projections, and historical years (`< 2020`).
  - Privacy-scoped `BoundedRetrievalCache` (`p8.8-v2`) isolating authenticated requests (`user:<uuid>`), untrusted/arbitrary queries (`req:<uuid>` / `batch:<uuid>`), and skipping failed/quota-limited responses.
  - Process-local bounded sliding-window rate limiter (`backend/app/core/rate_limit.py`) covering `login`, `register`, `ml_single`, `ml_batch`, `fc_single`, `fc_batch`, and `general` buckets with `Retry-After` headers and trusted-proxy `X-Forwarded-For` handling.
  - Global Tavily concurrency semaphore & minute request budget cap (`evidence_provider_max_concurrent`, `evidence_provider_minute_budget`) plus `2 MB` upstream HTTP response size cap.
  - Request body size limit (`413`), optional `TrustedHostMiddleware`, and strict `redirect_uri` validation in Google OAuth code flow.
  - Production `PERSIST_ANONYMOUS_PREDICTIONS=false` default to prevent unauthenticated traffic from growing PostgreSQL tables.
  - Frontend XSS URL scheme guard (`isSafeHttpUrl`) on external citations in `BatchPage` and `HistoryPage`, `SUPPORTED · PARTIAL COVERAGE` status clarity in `FactCheckPage`, and clear `429` `Retry-After` feedback in Axios client.
  - Production Nginx CSP, `server_tokens off`, `125s` `/api/` read timeout, and `docker-compose.prod.yml` overlay.
- **Phase 9.0 Security Clearance**:
  - Migrated frontend dependencies to `react-router-dom@^7.18.8`, `vitest@^4.1.12`, `vite@^6.4.6`, and `jsdom@^28.1.0` (`0` npm production and dev audit advisories).
  - Enforced streaming/chunked payload limits (`_MaxRequestBodyMiddleware`) even when `Content-Length` is omitted, and wired retry-aware outbound provider quota counting (`outbound_budget_scope`).
  - Hardened container Dockerfiles (`apt-get upgrade` in `backend/Dockerfile`, `apk del curl` in `frontend/Dockerfile`).
- **CI/CD & Documentation**:
  - `.github/workflows/ci.yml`, `.github/workflows/security.yml`, and `.github/dependabot.yml`.
  - Updated `README.md` alongside `docs/ARCHITECTURE.md`, `docs/API.md`, `docs/DEPLOYMENT.md`, `SECURITY.md`, and `CHANGELOG.md`.

### Known Planned Upgrades
- Multi-worker Redis adapter for rate limiting and JWT `jti` revocation when scaling beyond single-instance deployment.

---

## Completed Foundation Phases (Prior Checkpoints)

- **Phases 8.5 – 8.7**: Claim-coverage tracking (`0007_phase85_history_and_coverage`), evidence-based batch verification, semantic rotation/revolution & unit-binding fixes, database query optimization indexes (`0008_phase86_performance_indexes`), single-flight TTL retrieval cache, route-based React lazy loading, and in-flight request cancellation.
- **Phases 8.1 – 8.4.1**: Subject-predicate relation alignment, primary-source intelligence & syndication deduplication, adversarial evidence reliability (historical vs. current framing, compound splitting, comparative polarity), and compatibility hardening.
- **Phases 6 – 7.4**: External evidence retrieval & fact-checking engine (Tavily + SSRF guard), profile avatar upload (`0005`–`0006`), Google OAuth (`0004`), and UI shell refinement.
- **Phases 1 – 5**: Dataset reconstruction, frozen TF-IDF + Logistic Regression model (`0.60` abstention threshold), local XAI explanations, FastAPI API, React + TypeScript SPA, PostgreSQL + Alembic persistence, and JWT + Argon2id user accounts.
