"""Environment-driven configuration for VeriScope AI FastAPI backend."""

from __future__ import annotations

import logging
import os
import secrets
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Ensure inner project root (containing `src/`) is importable regardless of launch CWD.
BACKEND_DIR: Path = Path(__file__).resolve().parents[2]
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load backend/.env if present without overriding explicit process env vars.
load_dotenv(BACKEND_DIR / ".env", override=False)

from src.config import DEFAULT_MODEL_DIR


def _parse_origins(raw: str) -> list[str]:
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return origins or ["http://localhost:5173", "http://127.0.0.1:5173"]


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    return default


def _first_env(*names: str, default: str = "") -> str:
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip():
            return val.strip()
    return default


_WEAK_SECRET_MARKERS = (
    "replace_with",
    "changeme",
    "your-secret",
    "secret-key",
    "default-secret",
    "insecure",
)


@dataclass(frozen=True)
class BackendSettings:
    """Validated runtime settings loaded from environment variables."""

    app_name: str = "VeriScope AI API"
    app_tagline: str = "Intelligent Fake News & Misinformation Detection Platform"
    app_version: str = "1.0.0"
    environment: str = "development"
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"
    cors_origins: list[str] = field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )
    model_dir: Path = DEFAULT_MODEL_DIR
    enable_docs: bool = True
    abstention_threshold: float = 0.60
    max_statement_length: int = 10000
    max_batch_size: int = 20
    default_top_n_features: int = 8
    database_url: str | None = None
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_pool_recycle: int = 1800
    db_connect_timeout: int = 5
    jwt_secret_key: str = field(
        default_factory=lambda: secrets.token_urlsafe(32),
        repr=False,
    )
    jwt_secret_configured: bool = False
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 60
    evidence_search_provider: str = "auto"
    tavily_api_key: str | None = field(default=None, repr=False)
    serper_api_key: str | None = field(default=None, repr=False)
    evidence_request_timeout_seconds: float = 8.0
    evidence_max_results_per_claim: int = 5
    evidence_max_claims: int = 10
    evidence_max_input_length: int = 10000
    evidence_rate_limit_per_minute: int = 30
    evidence_batch_max_concurrency: int = 3
    evidence_claim_max_concurrency: int = 3
    evidence_cache_enabled: bool = True
    evidence_cache_ttl_seconds: float = 300.0
    evidence_cache_time_sensitive_ttl_seconds: float = 60.0
    evidence_cache_max_entries: int = 256
    evidence_provider_max_concurrent: int = 4
    evidence_provider_minute_budget: int = 60
    persist_anonymous_predictions: bool | None = None
    trusted_hosts: list[str] = field(default_factory=lambda: ["*"])
    trusted_proxy_ips: list[str] = field(
        default_factory=lambda: [
            "127.0.0.1/32",
            "::1/128",
            "172.16.0.0/12",
            "10.0.0.0/8",
            "192.168.0.0/16",
        ]
    )
    max_request_body_bytes: int = 2_621_440
    rate_limit_enabled: bool = True
    rate_limit_login_max: int = 10
    rate_limit_register_max: int = 5
    rate_limit_ml_single_max: int = 60
    rate_limit_ml_batch_max: int = 10
    rate_limit_fact_check_single_max: int = 10
    rate_limit_fact_check_batch_max: int = 3
    rate_limit_general_max: int = 120
    rate_limit_max_tracked_keys: int = 4096
    google_client_id: str | None = None
    google_client_secret: str | None = field(default=None, repr=False)
    google_redirect_uri: str | None = None

    def __post_init__(self) -> None:
        if self.environment.lower() == "production":
            if "*" in self.cors_origins:
                raise ValueError(
                    "Wildcard '*' CORS origin is disallowed when VERISCOPE_ENV=production."
                )
            for origin in self.cors_origins:
                if not origin.startswith(("http://", "https://")) or any(ch.isspace() for ch in origin):
                    raise ValueError(
                        f"Invalid CORS origin {origin!r} in production; explicit http(s) origins are required."
                    )
            secret_lower = self.jwt_secret_key.lower()
            if (
                not self.jwt_secret_configured
                or len(self.jwt_secret_key) < 32
                or any(marker in secret_lower for marker in _WEAK_SECRET_MARKERS)
            ):
                raise ValueError(
                    "JWT_SECRET_KEY (>= 32 chars, non-placeholder) must be explicitly configured in production."
                )
            if (
                not self.database_url
                or "USERNAME:PASSWORD" in self.database_url
                or "REPLACE_WITH" in self.database_url
            ):
                raise ValueError(
                    "DATABASE_URL must be explicitly configured with real credentials in production."
                )
        elif not self.jwt_secret_configured:
            logging.getLogger("veriscope.config").warning(
                "JWT_SECRET_KEY is not set; using an ephemeral per-process secret for development."
            )
        if not (0.5 <= self.abstention_threshold <= 1.0):
            raise ValueError("VERISCOPE_ABSTENTION_THRESHOLD must be between 0.5 and 1.0.")
        if self.max_batch_size < 1 or self.max_batch_size > 100:
            raise ValueError("VERISCOPE_MAX_BATCH_SIZE must be between 1 and 100.")
        if self.max_statement_length < 1:
            raise ValueError("VERISCOPE_MAX_STATEMENT_LENGTH must be >= 1.")
        if self.jwt_access_token_expire_minutes < 1 or self.jwt_access_token_expire_minutes > 10080:
            raise ValueError("JWT_ACCESS_TOKEN_EXPIRE_MINUTES must be between 1 and 10080.")
        if self.jwt_algorithm not in {"HS256", "HS384", "HS512"}:
            raise ValueError("JWT_ALGORITHM must be one of HS256, HS384, HS512.")
        if self.evidence_search_provider.lower() not in {
            "auto",
            "mock",
            "tavily",
            "serper",
            "wikipedia",
            "disabled",
        }:
            raise ValueError(
                "EVIDENCE_SEARCH_PROVIDER must be one of auto, mock, tavily, serper, wikipedia, disabled."
            )
        if not (1.0 <= self.evidence_request_timeout_seconds <= 30.0):
            raise ValueError("EVIDENCE_REQUEST_TIMEOUT_SECONDS must be between 1.0 and 30.0.")
        if not (1 <= self.evidence_max_results_per_claim <= 10):
            raise ValueError("EVIDENCE_MAX_RESULTS_PER_CLAIM must be between 1 and 10.")
        if not (1 <= self.evidence_max_claims <= 20):
            raise ValueError("EVIDENCE_MAX_CLAIMS must be between 1 and 20.")
        if not (1 <= self.db_connect_timeout <= 60):
            raise ValueError("DB_CONNECT_TIMEOUT must be between 1 and 60 seconds.")
        if self.evidence_rate_limit_per_minute < 1:
            raise ValueError("EVIDENCE_RATE_LIMIT_PER_MINUTE must be >= 1.")
        if self.evidence_claim_max_concurrency < 1 or self.evidence_claim_max_concurrency > 8:
            raise ValueError("EVIDENCE_CLAIM_MAX_CONCURRENCY must be between 1 and 8.")
        if self.evidence_cache_ttl_seconds < 0:
            raise ValueError("EVIDENCE_CACHE_TTL_SECONDS must be >= 0.")
        if self.evidence_cache_time_sensitive_ttl_seconds < 0:
            raise ValueError("EVIDENCE_CACHE_TIME_SENSITIVE_TTL_SECONDS must be >= 0.")
        if self.evidence_cache_max_entries < 0:
            raise ValueError("EVIDENCE_CACHE_MAX_ENTRIES must be >= 0.")
        if self.evidence_provider_max_concurrent < 1 or self.evidence_provider_max_concurrent > 32:
            raise ValueError("EVIDENCE_PROVIDER_MAX_CONCURRENT must be between 1 and 32.")
        if self.evidence_provider_minute_budget < 1:
            raise ValueError("EVIDENCE_PROVIDER_MINUTE_BUDGET must be >= 1.")
        if self.max_request_body_bytes < 1024:
            raise ValueError("MAX_REQUEST_BODY_BYTES must be >= 1024.")
        if self.persist_anonymous_predictions is None:
            resolved_anon_persist = self.environment.lower() != "production"
            object.__setattr__(self, "persist_anonymous_predictions", resolved_anon_persist)


def build_settings_from_env() -> BackendSettings:
    """Construct BackendSettings from environment variables."""
    env = _first_env("VERISCOPE_ENV", "ENVIRONMENT", default="development")
    raw_origins = _first_env(
        "VERISCOPE_CORS_ORIGINS",
        "CORS_ALLOWED_ORIGINS",
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    )
    model_dir_raw = _first_env("VERISCOPE_MODEL_DIR")
    model_dir = Path(model_dir_raw) if model_dir_raw else DEFAULT_MODEL_DIR
    db_url_raw = os.environ.get("DATABASE_URL", "").strip()
    jwt_secret_raw = os.environ.get("JWT_SECRET_KEY", "").strip()
    jwt_secret_configured = bool(jwt_secret_raw)

    return BackendSettings(
        environment=env,
        log_level=_first_env("VERISCOPE_LOG_LEVEL", "LOG_LEVEL", default="INFO").upper(),
        cors_origins=_parse_origins(raw_origins),
        model_dir=model_dir,
        enable_docs=_parse_bool(os.environ.get("VERISCOPE_ENABLE_DOCS"), default=True),
        abstention_threshold=float(
            os.environ.get("VERISCOPE_ABSTENTION_THRESHOLD", "0.60")
        ),
        max_statement_length=int(
            os.environ.get("VERISCOPE_MAX_STATEMENT_LENGTH", "10000")
        ),
        max_batch_size=int(os.environ.get("VERISCOPE_MAX_BATCH_SIZE", "20")),
        default_top_n_features=int(
            os.environ.get("VERISCOPE_DEFAULT_TOP_N_FEATURES", "8")
        ),
        database_url=db_url_raw or None,
        db_pool_size=int(os.environ.get("DB_POOL_SIZE", "5")),
        db_max_overflow=int(os.environ.get("DB_MAX_OVERFLOW", "10")),
        db_pool_recycle=int(os.environ.get("DB_POOL_RECYCLE", "1800")),
        db_connect_timeout=int(os.environ.get("DB_CONNECT_TIMEOUT", "5")),
        jwt_secret_key=jwt_secret_raw if jwt_secret_configured else secrets.token_urlsafe(32),
        jwt_secret_configured=jwt_secret_configured,
        jwt_algorithm=os.environ.get("JWT_ALGORITHM", "HS256").strip().upper() or "HS256",
        jwt_access_token_expire_minutes=int(
            _first_env("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "ACCESS_TOKEN_EXPIRE_MINUTES", default="60")
        ),
        evidence_search_provider=(
            os.environ.get("EVIDENCE_SEARCH_PROVIDER", "auto").strip().lower() or "auto"
        ),
        tavily_api_key=os.environ.get("TAVILY_API_KEY", "").strip() or None,
        serper_api_key=os.environ.get("SERPER_API_KEY", "").strip() or None,
        evidence_request_timeout_seconds=float(
            os.environ.get("EVIDENCE_REQUEST_TIMEOUT_SECONDS", "8.0")
        ),
        evidence_max_results_per_claim=int(
            os.environ.get("EVIDENCE_MAX_RESULTS_PER_CLAIM", "5")
        ),
        evidence_max_claims=int(os.environ.get("EVIDENCE_MAX_CLAIMS", "10")),
        evidence_max_input_length=int(
            os.environ.get("EVIDENCE_MAX_INPUT_LENGTH", "10000")
        ),
        evidence_rate_limit_per_minute=int(
            os.environ.get("EVIDENCE_RATE_LIMIT_PER_MINUTE", "30")
        ),
        evidence_batch_max_concurrency=int(
            os.environ.get("EVIDENCE_BATCH_MAX_CONCURRENCY", "3")
        ),
        evidence_claim_max_concurrency=int(
            os.environ.get("EVIDENCE_CLAIM_MAX_CONCURRENCY", "3")
        ),
        evidence_cache_enabled=_parse_bool(
            os.environ.get("EVIDENCE_CACHE_ENABLED"), default=True
        ),
        evidence_cache_ttl_seconds=float(
            os.environ.get("EVIDENCE_CACHE_TTL_SECONDS", "300.0")
        ),
        evidence_cache_time_sensitive_ttl_seconds=float(
            os.environ.get("EVIDENCE_CACHE_TIME_SENSITIVE_TTL_SECONDS", "60.0")
        ),
        evidence_cache_max_entries=int(
            os.environ.get("EVIDENCE_CACHE_MAX_ENTRIES", "256")
        ),
        evidence_provider_max_concurrent=int(
            os.environ.get("EVIDENCE_PROVIDER_MAX_CONCURRENT", "4")
        ),
        evidence_provider_minute_budget=int(
            os.environ.get("EVIDENCE_PROVIDER_MINUTE_BUDGET", "60")
        ),
        persist_anonymous_predictions=(
            _parse_bool(os.environ.get("PERSIST_ANONYMOUS_PREDICTIONS"), default=(env.lower() != "production"))
        ),
        trusted_hosts=[
            h.strip()
            for h in os.environ.get("TRUSTED_HOSTS", "*").split(",")
            if h.strip()
        ] or ["*"],
        trusted_proxy_ips=[
            p.strip()
            for p in os.environ.get(
                "TRUSTED_PROXY_IPS",
                "127.0.0.1/32,::1/128,172.16.0.0/12,10.0.0.0/8,192.168.0.0/16",
            ).split(",")
            if p.strip()
        ],
        max_request_body_bytes=int(
            os.environ.get("MAX_REQUEST_BODY_BYTES", "2621440")
        ),
        rate_limit_enabled=_parse_bool(
            os.environ.get("RATE_LIMIT_ENABLED"), default=True
        ),
        rate_limit_login_max=int(os.environ.get("RATE_LIMIT_LOGIN_MAX", "10")),
        rate_limit_register_max=int(os.environ.get("RATE_LIMIT_REGISTER_MAX", "5")),
        rate_limit_ml_single_max=int(os.environ.get("RATE_LIMIT_ML_SINGLE_MAX", "60")),
        rate_limit_ml_batch_max=int(os.environ.get("RATE_LIMIT_ML_BATCH_MAX", "10")),
        rate_limit_fact_check_single_max=int(
            os.environ.get("RATE_LIMIT_FACT_CHECK_SINGLE_MAX", "10")
        ),
        rate_limit_fact_check_batch_max=int(
            os.environ.get("RATE_LIMIT_FACT_CHECK_BATCH_MAX", "3")
        ),
        rate_limit_general_max=int(os.environ.get("RATE_LIMIT_GENERAL_MAX", "120")),
        rate_limit_max_tracked_keys=int(
            os.environ.get("RATE_LIMIT_MAX_TRACKED_KEYS", "4096")
        ),
        google_client_id=os.environ.get("GOOGLE_CLIENT_ID", "").strip() or None,
        google_client_secret=os.environ.get("GOOGLE_CLIENT_SECRET", "").strip() or None,
        google_redirect_uri=os.environ.get("GOOGLE_REDIRECT_URI", "").strip() or None,
    )


@lru_cache(maxsize=1)
def get_settings() -> BackendSettings:
    """Return cached BackendSettings instance."""
    return build_settings_from_env()
