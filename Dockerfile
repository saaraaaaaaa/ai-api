
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# Copy dependency metadata first for better Docker layer caching.
COPY pyproject.toml uv.lock README.md ./

# Copy application source.
COPY src ./src

# Install production dependencies and the application.
RUN uv sync --frozen --no-dev

# Include Alembic configuration and migrations.
COPY alembic.ini ./
COPY migrations ./migrations

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn ai_api:app --host 0.0.0.0 --port 8000"]
