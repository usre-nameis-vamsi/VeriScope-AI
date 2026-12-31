# syntax=docker/dockerfile:1.7
FROM python:3.15-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VERISCOPE_MODEL_DIR=/app/models/binary_baseline

WORKDIR /app

# Patch base OS packages and create a dedicated unprivileged runtime user
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system veriscope \
    && useradd --system --gid veriscope --create-home veriscope

# Install runtime ML and backend dependencies first for layer caching
COPY requirements-runtime.txt /app/requirements-runtime.txt
COPY backend/requirements.txt /app/backend/requirements.txt
RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy only required runtime code, Alembic migrations, and the frozen Phase 1.4 model
COPY src /app/src
COPY models/binary_baseline /app/models/binary_baseline
COPY backend/app /app/backend/app
COPY backend/alembic /app/backend/alembic
COPY backend/alembic.ini /app/backend/alembic.ini
COPY backend/docker-entrypoint.sh /app/backend/docker-entrypoint.sh

RUN sed -i 's/\r$//' /app/backend/docker-entrypoint.sh \
    && chmod +x /app/backend/docker-entrypoint.sh \
    && chown -R veriscope:veriscope /app

USER veriscope

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import sys, urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4); sys.exit(0 if resp.status == 200 else 1)"

ENTRYPOINT ["/app/backend/docker-entrypoint.sh"]
