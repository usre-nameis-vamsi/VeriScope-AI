# Security Policy & Threat Model — VeriScope AI

## 1. Threat Model & Trust Boundaries

VeriScope AI processes untrusted user text, optional OAuth credentials, and third-party web search results. Security controls enforce strict trust boundaries across five surfaces:

| Surface | Primary Risks | Implemented Mitigations |
| --- | --- | --- |
| **Untrusted External URLs & Search Providers** | Server-Side Request Forgery (SSRF), internal metadata access, oversized responses | `validate_external_url` blocks `localhost`, private/loopback/link-local/reserved IPs (`169.254.169.254`, `10.0.0.0/8`, `127.0.0.0/8`), userinfo URLs, and non-`http(s)` schemes; Tavily HTTP client enforces `2 MB` max body size (`search_provider.py`). |
| **Frontend Rendering & Citations** | Reflected/stored XSS via untrusted article titles, snippets, or `javascript:`/`data:` URLs | React text escaping everywhere (no `dangerouslySetInnerHTML`), `isSafeHttpUrl()` scheme gate in `FactCheckPage`, `BatchPage`, and `HistoryPage`, plus Nginx `Content-Security-Policy` disabling inline `<script>` execution and `object-src 'none'`. |
| **Authentication & Account Security** | Weak password storage, token theft/reuse after password reset, OAuth open redirects, cross-user data leaks | Argon2id hashing (`argon2-cffi`), JWT `HS256` with `>= 32`-char non-placeholder enforcement in production, persistent `token_version` invalidation on password change, in-memory `jti` revocation on logout, strict `redirect_uri` validation in Google OAuth code flow, strict `user_id` scoping returning `404` on unauthorized access. |
| **API Availability & Cost Protection** | Brute-force login/register, expensive Tavily batch amplification, memory exhaustion, large payload DoS (including chunked requests) | Bounded LRU sliding-window rate limits per endpoint bucket (`login`, `register`, `ml_single`, `ml_batch`, `fc_single`, `fc_batch`, `general`) with `Retry-After` headers, trusted-proxy-only `X-Forwarded-For` parsing, ASGI streaming & `Content-Length` `413` body limit (`2.5 MiB` FastAPI / `3m` Nginx), global Tavily semaphore & retry-aware minute quota. |
| **Privacy & Secrets Hygiene** | Secret leakage in logs/OpenAPI/repos, cross-user evidence cache snooping, anonymous DB flooding | Structured logger redacts tokens/passwords/API keys; OpenAPI docs disabled when `VERISCOPE_ENABLE_DOCS=false`; retrieval cache scopes keys per `user:<uuid>` or ephemeral request UUID; `PERSIST_ANONYMOUS_PREDICTIONS=false` in production; `TrustedHostMiddleware` validates `Host`. |

---

## 2. Known Security Limitations & Production Trade-offs

1. **Frontend Bearer Token Storage (`localStorage`)**: Access tokens are stored in `localStorage` for SPA session persistence across refreshes. This requires strict XSS hygiene (enforced by CSP and safe link checks); high-security deployments should migrate to `HttpOnly`, `Secure`, `SameSite=Lax` session cookies.
2. **Process-Local Revocation & Rate Limiting**: Single-process in-memory stores work out-of-the-box without Redis, but `POST /api/v1/auth/logout` `jti` revocation and rate-limit counters do not automatically replicate across multiple backend containers/workers without Redis.
3. **Upstream Unfixed Base-Image CVEs**: `backend` Debian `perl` (`CVE-2026-151128`, `CVE-2026-151129`, `CVE-2026-148636`) and dev `.venv` `pillow` (`CVE-2026-137940`) currently have no upstream patch; neither is invoked by the FastAPI production runtime.
4. **Secret Rotation Before Public Deployment**: Any `JWT_SECRET_KEY`, database passwords, `TAVILY_API_KEY`, or `GOOGLE_CLIENT_SECRET` used during local development on workstations must be rotated freshly before publishing to a live production host.

---

## 3. Reporting a Vulnerability

If you discover a security vulnerability in VeriScope AI, please report it privately through GitHub Security Advisories (**Security -> Advisories -> Report a vulnerability**) once the repository is hosted on GitHub.

Please include:

- A clear description of the vulnerability and affected endpoint or component.
- Steps to reproduce (without exploiting live third-party services or accessing other users' data).
- Suggested remediation or impact assessment if known.

Do not open public issues containing unpatched exploit payloads, secrets, or personal data.
