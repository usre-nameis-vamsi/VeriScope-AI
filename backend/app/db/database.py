"""SQLAlchemy engine, connection pooling, and FastAPI session dependency."""

from __future__ import annotations

import logging
from collections.abc import Generator
from typing import Any

from fastapi import HTTPException, Request, status
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger("veriscope.db")


def redact_database_url(database_url: str) -> str:
    """Return a safe display string with any password masked."""
    try:
        parsed = make_url(database_url)
        return parsed.render_as_string(hide_password=True)
    except Exception:
        return "<invalid-database-url>"


class DatabaseManager:
    """Manages SQLAlchemy Engine and SessionLocal lifecycle without hardcoded credentials."""

    def __init__(
        self,
        database_url: str | None,
        pool_size: int = 5,
        max_overflow: int = 10,
        pool_recycle: int = 1800,
        connect_timeout: int = 5,
    ) -> None:
        self.database_url = database_url.strip() if database_url else None
        self.connect_timeout = connect_timeout
        self.engine: Engine | None = None
        self.session_factory: sessionmaker[Session] | None = None

        if self.database_url:
            engine_kwargs: dict[str, Any] = {
                "pool_pre_ping": True,
                "future": True,
            }
            if not self.database_url.startswith("sqlite"):
                engine_kwargs.update(
                    {
                        "pool_size": pool_size,
                        "max_overflow": max_overflow,
                        "pool_recycle": pool_recycle,
                    }
                )
            if self.database_url.startswith("postgresql"):
                engine_kwargs["connect_args"] = {"connect_timeout": connect_timeout}
            self.engine = create_engine(self.database_url, **engine_kwargs)
            self.session_factory = sessionmaker(
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
                bind=self.engine,
            )

    @property
    def is_configured(self) -> bool:
        return self.engine is not None and self.session_factory is not None

    def check_connection(self) -> tuple[bool, str | None]:
        """Run a lightweight SELECT 1 probe; returns (ok, sanitized_error)."""
        if not self.is_configured or self.engine is None:
            return False, "DATABASE_URL is not configured."
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True, None
        except SQLAlchemyError as exc:
            logger.warning(
                "Database connectivity check failed (%s): %s",
                redact_database_url(self.database_url or ""),
                exc.__class__.__name__,
            )
            return False, f"Database connection failed ({exc.__class__.__name__})."

    def get_session(self) -> Session:
        """Create a new SQLAlchemy Session or raise 503 if DB is unavailable."""
        if not self.is_configured or self.session_factory is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database is not configured (missing DATABASE_URL).",
            )
        return self.session_factory()

    def dispose(self) -> None:
        if self.engine is not None:
            self.engine.dispose()


def check_database_health(db_manager: DatabaseManager | None) -> tuple[bool, str | None]:
    """Safe wrapper for health checks when db_manager may be None."""
    if db_manager is None:
        return False, "Database manager is not initialized."
    return db_manager.check_connection()


def get_db(request: Request) -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session."""
    db_manager: DatabaseManager | None = getattr(request.app.state, "db_manager", None)
    if db_manager is None or not db_manager.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection is not configured.",
        )

    session = db_manager.get_session()
    try:
        yield session
    except HTTPException:
        session.rollback()
        raise
    except SQLAlchemyError as exc:
        session.rollback()
        logger.warning("Database operation failed: %s", exc.__class__.__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is currently unavailable.",
        ) from exc
    finally:
        session.close()
