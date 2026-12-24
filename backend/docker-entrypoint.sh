#!/bin/sh
set -eu

if [ "${RUN_MIGRATIONS:-true}" = "true" ] && [ -n "${DATABASE_URL:-}" ]; then
  echo "[veriscope] Running Alembic migrations (upgrade head)..."
  (cd /app/backend && alembic upgrade head)
fi

echo "[veriscope] Starting Uvicorn production server..."
exec uvicorn backend.app.main:app \
  --host 0.0.0.0 \
  --port "${PORT:-8000}" \
  --workers "${UVICORN_WORKERS:-1}"
