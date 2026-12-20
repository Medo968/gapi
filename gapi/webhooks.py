"""H10: webhook delivery worker (python -m gapi.webhooks [--once]).

Delivers due webhook_outbox events. A webhook only says "new grades are
available"; the tenant then pulls them via GET /v1/grades. No student data
travels in a webhook. Signed exactly like H4 via tenant_auth.sign. Run a
single instance (see deploy/README.md).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import httpx

from .config import ConfigError, Settings
from .netguard import WebhookURLError, check_webhook_url
from .observability import configure_logging
from .store import open_store
from .tenant_auth import sign

logger = logging.getLogger("gapi.webhooks")

# Retry delays after failed attempts 1..7; the 8th failed attempt marks dead.
RETRY_DELAYS_S = (60, 300, 1800, 7200, 21600, 21600, 21600, 21600)
MAX_ATTEMPTS = 8
MAX_RESPONSE_BYTES = 1024


def deliver_event(store, event, *, client, now):
    tenant = store.get_tenant(event["tenant_id"])
    url = store.get_tenant_webhook(event["tenant_id"]) if tenant is not None else None
    if tenant is None or not url:
        store.webhook_mark_failed(event["id"], event["attempts"], None, "tenant has no webhook", True)
        return
    try:
        check_webhook_url(url)
    except WebhookURLError as exc:
        store.webhook_mark_failed(event["id"], event["attempts"], None, str(exc), True)
        return
    body = event["payload"].encode("utf-8")
    p = urlparse(url)
    ts = str(int(now.timestamp()))
    sig = sign(tenant.secret, ts, "POST", p.path, p.query, body)
    headers = {
        "Content-Type": "application/json",
        "X-Gapi-Key": tenant.key_id,
        "X-Gapi-Timestamp": ts,
        "X-Gapi-Signature": sig,
    }
    attempts = event["attempts"] + 1
    try:
        with client.stream("POST", url, content=body, headers=headers,
                           follow_redirects=False, timeout=10.0) as resp:
            status = resp.status_code
            read = 0
            for chunk in resp.iter_bytes():
                read += len(chunk)
                if read >= MAX_RESPONSE_BYTES:
                    break
        ok = 200 <= status < 300
        err = None if ok else f"HTTP {status}"
    except httpx.HTTPError as exc:
        ok = False
        err = type(exc).__name__
    if ok:
        store.webhook_mark_delivered(event["id"], now.isoformat())
        return
    if attempts >= MAX_ATTEMPTS:
        store.webhook_mark_failed(event["id"], attempts, None, err or "delivery failed", True)
        return
    delay = RETRY_DELAYS_S[attempts - 1]
    next_at = (now + timedelta(seconds=delay)).isoformat()
    store.webhook_mark_failed(event["id"], attempts, next_at, err or "delivery failed", False)


def run_once(store, *, client, now):
    due = store.webhook_due(now.isoformat())
    for event in due:
        deliver_event(store, event, client=client, now=now)
    return len(due)


def main(argv=None, env=None):
    parser = argparse.ArgumentParser(prog="gapi.webhooks", description="GAPI webhook delivery")
    parser.add_argument("--once", action="store_true", help="deliver due events once then exit")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    configure_logging(level=getattr(logging, args.log_level.upper(), logging.INFO))
    try:
        settings = Settings.from_env(env)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    store = open_store(settings.store_path)
    try:
        with httpx.Client() as client:
            while True:
                now = datetime.now(timezone.utc)
                run_once(store, client=client, now=now)
                if args.once:
                    return 0
                time.sleep(settings.webhook_interval_s)
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())