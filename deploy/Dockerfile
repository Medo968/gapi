FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Create non-root runtime user
RUN groupadd --system gapi && useradd --system --gid gapi --home-dir /app gapi

# Install project dependencies (including PostgreSQL driver + ASGI server)
COPY pyproject.toml ./
COPY gapi ./gapi
COPY config ./config
RUN pip install --upgrade pip \
    && pip install . "psycopg[binary]" uvicorn[standard]

RUN chown -R gapi:gapi /app
USER gapi

EXPOSE 8000

CMD ["python", "-m", "gapi.api", "--log-level", "INFO"]
