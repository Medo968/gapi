# Oracle Cloud Container Setup (PostgreSQL 17 + PgBouncer + Multi-Worker)

This setup runs `GAPISP` on **Oracle Cloud Ampere A1 (`VM.Standard.A1.Flex`)** with:
- **PostgreSQL 17** (tuned for high-burst exam writes)
- **PgBouncer** (transaction pooling so API replicas & `--multi-worker` containers share 50 real DB connections)
- **Stateless FastAPI** (`api`)
- **Horizontally scalable graders** (`worker` with `--multi-worker`)
- **Webhook dispatcher** (`webhooks`)

## 1. Create `deploy/.env.docker`

```env
POSTGRES_DB=gapisp
POSTGRES_USER=gapisp
POSTGRES_PASSWORD=CHANGE_ME_STRONG_DB_PASSWORD

GAPI_ADMIN_TOKEN=CHANGE_ME_ADMIN_TOKEN
GAPI_SECRET_KEY=CHANGE_ME_32BYTE_ENCRYPTION_SECRET
GAPI_METRICS_TOKEN=CHANGE_ME_METRICS_TOKEN
GAPI_RESULT_LINK_SECRET=CHANGE_ME_RESULT_LINK_SECRET
GAPI_TENANT_AUTH=true

# Default provider: openrouter | deepseek_direct | google_ai_studio | wafer | coreweave | relace | ollama | mock
GAPI_PROVIDER=openrouter
GAPI_PROVIDER_ONLY=wafer
GAPI_MODEL=deepseek/deepseek-v4.1-flash-1214

# Optional: set here or store encrypted via /admin dashboard
OPENROUTER_API_KEY=
DEEPSEEK_API_KEY=
GOOGLE_AI_STUDIO_API_KEY=

GAPI_MULTI_WORKER=1
GAPI_BATCH_SIZE=20
GAPI_LLM_CONCURRENCY=16
GAPI_WORKER_FETCH=500
GAPI_FLUSH_EVERY=500
GAPI_INTERVAL_S=5
GAPI_CLAIM_TTL_S=600
GAPI_BREAKER_FAILS=5
GAPI_OUTAGE_BACKOFF_MAX_S=300
```

## 2. Start & Scale

```bash
# Start full stack (Postgres 17, PgBouncer, API, 2 Workers, Webhooks)
docker compose -f deploy/docker-compose.yml --env-file deploy/.env.docker up -d --build

# Scale grading workers up during a 200K exam burst
docker compose -f deploy/docker-compose.yml --env-file deploy/.env.docker up -d --scale worker=6

# Check logs
docker compose -f deploy/docker-compose.yml logs -f api worker
```

## 3. Production Notes
- Put an **OCI Flexible Load Balancer** with TLS/HTTPS in front of port `8000` (do not expose Postgres `5432` or PgBouncer `6432` publicly).
- For **DeepSeek Direct off-peak bursts**, set `GAPI_PROVIDER=deepseek_direct` and `GAPI_MODEL=deepseek-flash` (or set it per exam from `/admin`).
- For **Google AI Studio (Gemini / Gemma / future TTS & STT)**, save your key in `/admin` (`google_ai_studio_api_key`) or via `GOOGLE_AI_STUDIO_API_KEY`.
