# Deployment - 2-server layout

Assumes Linux + systemd + Postgres 14+. No Docker.

## Layout

- **Server 1** - API + wal_uploader
- **Server 2** - worker (hourly timer) + analytics (on-demand)
- Both share the same Postgres (`GAPI_STORE_PATH`)

## Postgres connections (H6b)

The API uses one Postgres connection per request thread: up to about 40
connections per API process (the default FastAPI/Starlette threadpool),
opened lazily and all closed on shutdown. The worker keeps a single
connection (shared with its cache store). Postgres `max_connections` must
cover every API process plus the worker (e.g. 2 API processes -> about
2*40 + 1 connections, with headroom for admin and monitoring).

## Install (both servers, adapted)

    sudo useradd -r -s /usr/sbin/nologin gapi
    sudo mkdir -p /opt/gapi /etc/gapi /var/lib/gapi/wal /var/lib/gapi/wal-storage
    sudo chown -R gapi:gapi /opt/gapi /var/lib/gapi
    sudo -u gapi python3.11 -m venv /opt/gapi/.venv
    sudo -u gapi /opt/gapi/.venv/bin/pip install /opt/gapi
    sudo cp deploy/*.service deploy/*.timer /etc/systemd/system/
    sudo cp deploy/api.env.example /etc/gapi/api.env       # server 1
    sudo cp deploy/worker.env.example /etc/gapi/worker.env # server 2
    sudo chmod 0600 /etc/gapi/api.env /etc/gapi/worker.env
    sudo nano /etc/gapi/api.env      # fill REPLACE_ME
    sudo nano /etc/gapi/worker.env   # fill REPLACE_ME
    sudo systemctl daemon-reload

    # server 1
    sudo systemctl enable --now gapi-api.service
    sudo systemctl enable --now gapi-wal-uploader.timer

    # server 2
    sudo systemctl enable --now gapi-worker.timer

## Health / metrics

- GET /healthz  -> 200 {"status":"ok"} - LB liveness (no auth)
- GET /readyz   -> 200 {"status":"ready"} or 503 if store ping fails
- GET /metrics  -> Prometheus text (no auth)

## Overlap protection

gapi-worker.service runs under `flock -n /run/lock/gapi-worker.lock` - if the
previous hour is still running when the timer fires, the new pass is skipped.

## Failure handling

- psycopg.OperationalError mid-batch -> reconnect + retry once (P2-23)
- reconnect fails or retry also raises -> worker exits 4 (STORAGE FATAL)
- LLM 401/402/404 -> worker exits 3 (FATAL)
- Provider 5xx / transport -> per-batch retry; exhausted -> review/llm_error

## Before going live

- [ ] Live smoke `smoke_t7.py --provider openrouter` (free) then `--go`
- [ ] Pricing in pricing.py matches the live response (currently provisional)
- [ ] data_collection: "deny" accepted by ModelRun
- [ ] Postgres password is long/random, not 1411
- [ ] GAPI_REQUIRE_AUTH=true + strong GAPI_API_TOKEN
- [ ] Load balancer rate limit in front of the API
- [ ] PgBouncer in front of Postgres (100K HTTP conns -> PgBouncer -> few hundred PG conns)
- [ ] Postgres daily base backup to Object Storage; GAPI_STORAGE_ROOT backed up off-box
