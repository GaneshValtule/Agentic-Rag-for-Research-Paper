FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.20 /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1 \
    DATA_DIR=/data

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml ./
RUN uv pip install -r pyproject.toml

COPY src ./src
COPY data/testset ./data/testset
RUN uv pip install --no-deps . \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /data /app/results \
    && chown -R app:app /data /app

USER app
EXPOSE 8000
VOLUME ["/data"]

CMD ["python", "-m", "paperqa.ingest", "--help"]
