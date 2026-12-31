# VeriScope AI — System Architecture

## 1. High-Level Design Principles

1. **Strict Separation of ML Pattern Analysis and External Evidence Fact-Checking**:
   - The ML subsystem (`src/` + `models/binary_baseline/model.joblib`) predicts stylistic alignment with LIAR dataset labels (`TRUE` / `FALSE` / `UNCERTAIN`) and explains local TF-IDF linear contributions. It never claims factual proof.
   - The Evidence Engine (`backend/app/services/evidence/`) independently extracts verifiable factual assertions, retrieves web sources server-side, evaluates provenance/credibility, and assesses claim stance against retrieved excerpts.
2. **Frozen ML Artifact Integrity**:
   - Model artifact `models/binary_baseline/model.joblib` (`1.0.0-logreg-c0.5-balanced`, default threshold `0.60`, SHA-256 `A733048A109679D3F615A8C4BF317C5FE41B4D64D2AEA2CA2DDEB41DDF6D60A0`) is loaded once at FastAPI startup (`InferenceService` in `backend/app/main.py`) and reused thread-safely across requests.
3. **Zero-Redis Single-Instance Reliability**:
   - Retrieval caching (`BoundedRetrievalCache`), per-identity rate limiting (`BoundedRateLimiter`), and access-token `jti` revocation (`TokenRevocationStore`) use bounded, thread-safe in-memory data structures (`OrderedDict` LRU caps) so single-instance deployments operate without external cache dependencies.

---

## 2. Component Diagram

```mermaid
flowchart TB
    subgraph ClientTier[Client & Edge]
        Browser[Browser / SPA User]
        Nginx[Nginx 1.27 Alpine :8080\nCSP + Security Headers + /api Proxy]
    end

    subgraph AppTier[FastAPI Application :8000]
        Middleware[TrustedHost + Body Size Cap 2.5MB +\nBoundedRateLimiter + Security Headers]
        AuthRoutes[/api/v1/auth & /users\nArgon2id + HS256 JWT + Google OAuth]
        MLRoutes[/api/v1/predict & /history\nVeriScopePredictor + LocalExplainer]
        FCRoutes[/api/v1/fact-check\nClaimExtractor + Retriever + Analyzer]
    end

    subgraph CoreLibs[Shared ML & Persistence]
        FrozenModel[(model.joblib\nTF-IDF + LogisticRegression)]
        RepoLayer[SQLAlchemy Repositories + Alembic 0001..0008]
        Cache[(BoundedRetrievalCache\nPrivacy-Scoped LRU TTL)]
    end

    subgraph External[External & Data Stores]
        PG[(PostgreSQL 16 veriscope_db)]
        Tavily[Tavily Search API\nSSRF & 2MB Cap Guarded]
    end

    Browser --> Nginx
    Nginx --> Middleware
    Middleware --> AuthRoutes & MLRoutes & FCRoutes
    MLRoutes --> FrozenModel
    FCRoutes --> Cache --> Tavily
    AuthRoutes & MLRoutes & FCRoutes --> RepoLayer --> PG
```

---

## 3. Repository Directory Structure

```text
Fake_News_Detection-master/
├── src/                        # Frozen ML pipeline, preprocessing, evaluation, XAI, inference package
├── models/binary_baseline/     # Frozen serialized model.joblib + evaluation metrics JSON
├── data/processed/             # Clean reconstructed LIAR splits (train_clean, validation_clean, test_clean)
├── tests/                      # Phase 1.3 – 1.7 ML, XAI, and inference tests
├── backend/
│   ├── alembic/versions/       # Schema migrations 0001_initial_schema through 0008_phase86_performance_indexes
│   ├── app/api/routes/         # Auth, users, predict, history, fact_check, support, health, model_info
│   ├── app/core/               # Config, logging/redaction, exceptions, rate_limit, security
│   ├── app/db/                 # SQLAlchemy engine, ORM models, repositories
│   ├── app/schemas/            # Strict Pydantic request/response contracts
│   ├── app/services/           # InferenceService, Google OAuth, Fact-Check & Evidence pipeline
│   └── tests/                  # Backend API, DB, ownership, security, and evidence tests
├── frontend/
│   ├── src/api/                # Axios client with Bearer injection & 429 Retry-After formatting
│   ├── src/context/            # AuthContext session management
│   ├── src/pages/              # Lazy-loaded routes (Landing, Dashboard, Batch, FactCheck, History, Model, Auth, Profile)
│   └── nginx.conf              # Static SPA serving, gzip, CSP, security headers, 125s `/api/` proxy
├── docs/                       # Methodology, architecture, API, and deployment guides
└── .github/workflows/          # Automated CI and security workflows
```

---

## 4. Database Schema Overview (`veriscope_db`)

| Table | Purpose | Key Ownership & Indexing |
| --- | --- | --- |
| `users` | Registered local and Google OAuth user accounts | Unique normalized `email`, `google_sub`, `token_version`, optional bytea `avatar_data` |
| `analysis_history` | Persisted ML predictions & local XAI snapshots | Nullable `user_id` FK (`CASCADE`), composite index `(user_id, created_at DESC)`, `batch_id` |
| `analysis_feedback` | User quality ratings (`helpful` / `not_helpful`) | FK `analysis_id` -> `analysis_history.id` (`ON DELETE CASCADE`) |
| `fact_check_reports` | Top-level evidence investigation reports & verdicts | Nullable `user_id` FK (`CASCADE`), `coverage_metadata` JSONB, `batch_id` |
| `extracted_claims` | Decomposed factual claims & per-claim verdicts | FK `report_id` (`ON DELETE CASCADE`) |
| `retrieved_evidence` | Normalized & SSRF-validated source records | FK `claim_id` (`ON DELETE CASCADE`), credibility & syndication metadata |
| `evidence_assessments` | Per-source stance (`SUPPORTING`/`CONTRADICTING`/etc.) & rationale | FK `claim_id` & `evidence_id` (`ON DELETE CASCADE`) |
| `support_notes` | User-scoped help/support notes | FK `user_id` (`ON DELETE CASCADE`) |

All schema evolution uses forward-only Alembic migrations (`0001_initial_schema` -> `0008_phase86_performance_indexes`).

---

## 5. Evidence Engine & Privacy Architecture

- **Claim Extraction**: `HeuristicClaimExtractor` segments submitted text conservatively, strips filler prefixes, filters non-factual prompts, enforces per-request claim caps (`max_claims=8`), and tracks coverage metadata (`AnalysisCoverageSchema`).
- **Privacy-Scoped Retrieval Cache**: `BoundedRetrievalCache` keys entries by retrieval version (`p8.8-v2`), provider, query, domain filter, time-sensitivity flag, and `cache_scope`:
  - Authenticated users are strictly isolated via `user:<uuid>`.
  - Arbitrary/sensitive queries outside clean public topics receive ephemeral `req:<uuid>` or `batch:<uuid>` scopes so sensitive user text is never shared across callers.
  - Failed, timed-out, or rate-limited provider responses are never cached.
- **Evidence Stance Pipeline**: `EvidenceAnalyzer` evaluates provenance framing (author assertions vs. quoted claims, historical beliefs, or hypotheticals), comparative direction, subject-predicate & rotation/revolution alignment, bound quantities, zero-quantity contradiction rules, event-role dates, and publisher independence (distinguishing syndicated wire copies from distinct independent reporting).

---

## 6. Deployment & Scaling Trade-offs

- **Single-Instance Default**: Memory-bounded rate limiting (`max_tracked_keys=4096`), single-flight cache (`max_entries=256`), and in-memory `jti` revocation assume 1 Uvicorn worker process (configured in `backend/Dockerfile`) unless backed by Redis in multi-replica clusters.
- **Reverse Proxy Alignment**: Nginx proxies `/api/` with `proxy_read_timeout 125s` and `client_max_body_size 3m`, matching backend batch evidence latencies and FastAPI's `max_request_body_bytes` (`2,621,440` bytes).
