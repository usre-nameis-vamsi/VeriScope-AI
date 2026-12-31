# VeriScope AI — REST API Reference

Base URL: `/api/v1` (or root `/health` and `/ready` aliases for orchestrator probes).
Interactive OpenAPI documentation is available at `/docs` and `/redoc` only when `VERISCOPE_ENABLE_DOCS=true` (disabled in `production` by default).

---

## Authentication & Standard Conventions

- **Auth Scheme**: `Authorization: Bearer <jwt_access_token>` (`HS256`, default expiry `60` minutes).
- **Standard Error Envelope**:

```json
{
  "error": {
    "code": "HTTP_429",
    "message": "Rate limit exceeded for 'login' (10 requests per 300s). Retry in 42s.",
    "details": { "bucket": "login", "retry_after_seconds": 42 }
  }
}
```

- **Rate Limits & Headers**: When any rate limit bucket triggers, the API returns HTTP `429 Too Many Requests` with an integer `Retry-After` response header. Oversized request bodies (`> 2.5 MiB` default) return HTTP `413 Payload Too Large`.
- **Ownership Rules**: History (`ML` and `Fact-Check`), feedback, profile, and support endpoints filter strictly by `current_user.id`. Accessing another user's record returns `404 Not Found`.

---

## 1. Health & Model Metadata

| Method | Endpoint | Auth | Response | Notes |
| --- | --- | --- | --- | --- |
| `GET` | `/health` & `/api/v1/health` | Public | `HealthResponse` (`200`) | Reports `model_loaded`, `model_version`, `database_connected` |
| `GET` | `/ready` & `/api/v1/ready` | Public | `200` / `503` | Fails `503` if frozen ML model fails to load or DB connectivity fails |
| `GET` | `/api/v1/model/info` | Public | `ModelInfoResponse` (`200`) | Frozen model config (`0.60` default threshold), dataset split counts, validation & held-out test metrics |

---

## 2. Authentication & User Profile

| Method | Endpoint | Auth | Rate Bucket | Description |
| --- | --- | --- | --- | --- |
| `POST` | `/api/v1/auth/register` | Public | `register` (`5/15m`) | Create local user (Argon2id hash, normalized email), return JWT (`201`) |
| `POST` | `/api/v1/auth/login` | Public | `login` (`10/5m`) | Verify email & password, issue JWT (`200`) |
| `GET` | `/api/v1/auth/google/config` | Public | `general` | Returns non-secret `{ enabled, client_id, auth_code_enabled, ... }` |
| `POST` | `/api/v1/auth/google` | Public | `login` (`10/5m`) | Verify Google ID token or exchange auth `code` (strict `redirect_uri` match) |
| `GET` | `/api/v1/auth/me` | Required | `general` | Current authenticated user profile (`200`) |
| `POST` | `/api/v1/auth/logout` | Required | `general` | Revokes current token `jti` in server revocation store |
| `GET` | `/api/v1/users/me` | Required | `general` | Fetch current user profile |
| `PATCH` | `/api/v1/users/me` | Required | `general` | Update `full_name`, `display_name`, `phone_number`, `avatar_url` |
| `POST` | `/api/v1/users/me/avatar` | Required | `general` | Multipart image upload (`PNG`/`JPEG`/`WEBP`/`GIF`, `<= 2 MB`, signature checked) |
| `DELETE` | `/api/v1/users/me/avatar` | Required | `general` | Remove custom stored avatar binary from PostgreSQL |
| `GET` | `/api/v1/users/{user_id}/avatar` | Public | `general` | Stream user's custom avatar (`X-Content-Type-Options: nosniff`) |
| `POST` | `/api/v1/users/me/password` | Required | `general` | Verify current password (if local), set Argon2id hash, increment `token_version`, return fresh JWT |

---

## 3. ML Predictions & History

### `POST /api/v1/predict` (Optional JWT, `ml_single` bucket: `60/min`)

- **Body**: `{ "statement": string, "include_explanation"?: bool, "abstention_threshold"?: float | null, "top_n_features"?: int }`
- **Behavior**: Classifies with frozen pipeline `1.0.0-logreg-c0.5-balanced` (default threshold `0.60`). Persists to `analysis_history` for authenticated users; anonymous persistence follows `PERSIST_ANONYMOUS_PREDICTIONS` (`false` in production).

### `POST /api/v1/predict/batch` (Optional JWT, `ml_batch` bucket: `10/min`)

- **Body**: `{ "statements": unknown[], "include_explanation"?: bool, "abstention_threshold"?: float | null, "top_n_features"?: int }` (up to `20` items).

### ML History Endpoints (Required JWT)

| Method | Endpoint | Query / Body | Description |
| --- | --- | --- | --- |
| `GET` | `/api/v1/history` | `page`, `page_size`, `prediction`, `analysis_type` (`<=32`), `search` (`<=200`), `date_from`, `date_to` | Paginated user-owned ML predictions |
| `GET` | `/api/v1/history/{analysis_id}` | UUID path | Full saved ML record + local explanation + feedback items |
| `DELETE` | `/api/v1/history/{analysis_id}` | UUID path | Delete owned record & cascade feedback |
| `POST` | `/api/v1/history/{analysis_id}/feedback` | `{ "feedback_type": "helpful" \| "not_helpful", "comment"?: string }` | Attach feedback (`201`) |

---

## 4. Evidence-Based Fact-Checking & Support

### `POST /api/v1/fact-check/analyze` (Optional JWT, `fc_single` bucket: `10/min`)

- **Body**: `{ "text": string, "include_ml_comparison"?: bool, "max_claims"?: int }` (`max_claims` up to `8`)
- **Response (`FactCheckReportResponse`)**: `overall_verdict` (`SUPPORTED` | `CONTRADICTED` | `MIXED_EVIDENCE` | `INSUFFICIENT_EVIDENCE`), `completeness_status`, `coverage`, per-claim assessments with primary/secondary split, `disagreement_summary`, `temporal_assessment`, `component_assessments`, citations, and separate `ml_linguistic_assessment`.

### `POST /api/v1/fact-check/batch` (Optional JWT, `fc_batch` bucket: `3/min`)

- **Body**: `{ "items": unknown[], "include_ml_comparison"?: bool, "max_claims_per_item"?: int }` (up to `20` items).

### Fact-Check History & Support Notes (Required JWT)

| Method | Endpoint | Query / Body | Description |
| --- | --- | --- | --- |
| `GET` | `/api/v1/fact-check/history` | `page`, `page_size`, `verdict`, `analysis_type`, `search`, `date_from`, `date_to` | Paginated user-owned fact-check reports |
| `GET` | `/api/v1/fact-check/history/{report_id}` | UUID path | Full persisted report (sets `component_analysis_status: "unavailable_persisted_snapshot"` when saved compound snapshots omit per-component records) |
| `DELETE` | `/api/v1/fact-check/history/{report_id}` | UUID path | Cascade-delete owned report |
| `GET` | `/api/v1/support/notes` | — | List authenticated user's support notes |
| `POST` | `/api/v1/support/notes` | `{ "topic": string, "message": string }` | Create support note (`201`) |
| `DELETE` | `/api/v1/support/notes/{note_id}` | UUID path | Delete owned support note |
