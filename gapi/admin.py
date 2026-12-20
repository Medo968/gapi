"""H4 - tenant admin CLI (python -m gapi.admin). Reads GAPI_STORE_PATH.

Secrets are printed exactly once (create/rotate) and never by tenant-list.
The store keeps the raw secret because HMAC needs it; encrypting secrets at
rest is a separate decision for Medo.
"""
from __future__ import annotations

import argparse
import secrets
import sys

from .config import ConfigError, Settings
from .store import open_store
from .tenants import valid_tenant_id
from .netguard import WebhookURLError, check_webhook_url


def _new_key_id() -> str:
    return "gk_" + secrets.token_bytes(8).hex()


def _new_secret() -> str:
    return secrets.token_bytes(32).hex()


def main(argv=None, env=None) -> int:
    parser = argparse.ArgumentParser(prog="gapi.admin", description="GAPI tenant admin")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("tenant-create")
    p_create.add_argument("--id", required=True)
    p_create.add_argument("--name", required=True)
    sub.add_parser("tenant-list")
    p_rot = sub.add_parser("tenant-rotate")
    p_rot.add_argument("--id", required=True)
    p_pause = sub.add_parser("tenant-pause")
    p_pause.add_argument("--id", required=True)
    p_resume = sub.add_parser("tenant-resume")
    p_resume.add_argument("--id", required=True)
    p_lim = sub.add_parser("tenant-limits")
    p_lim.add_argument("--id", required=True)
    p_lim.add_argument("--rate", type=float, default=None)
    p_lim.add_argument("--burst", type=int, default=None)
    p_lim.add_argument("--daily-answers", type=int, default=None)
    p_lim.add_argument("--daily-chars", type=int, default=None)
    p_wh = sub.add_parser("tenant-set-webhook")
    p_wh.add_argument("--id", required=True)
    p_wh.add_argument("--url", required=True)

    args = parser.parse_args(argv)

    try:
        settings = Settings.from_env(env)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    store = open_store(settings.store_path)
    try:
        if args.cmd == "tenant-create":
            if not valid_tenant_id(args.id):
                print(f"ERROR: invalid tenant id {args.id!r}", file=sys.stderr)
                return 2
            if store.get_tenant(args.id) is not None:
                print(f"ERROR: tenant already exists: {args.id}", file=sys.stderr)
                return 2
            key_id, secret = _new_key_id(), _new_secret()
            store.create_tenant(args.id, args.name, key_id, secret)
            print(f"tenant_id: {args.id}")
            print(f"key_id: {key_id}")
            print(f"secret: {secret}")
            print("Store the secret now; it is shown only once.")
            return 0
        if args.cmd == "tenant-list":
            for t in store.list_tenants():
                print(f"{t.tenant_id}\t{t.name}\t{t.key_id}\tpaused={t.paused}")
            return 0
        if args.cmd == "tenant-rotate":
            if store.get_tenant(args.id) is None:
                print(f"ERROR: unknown tenant: {args.id}", file=sys.stderr)
                return 2
            secret = _new_secret()
            store.rotate_tenant_secret(args.id, secret)
            print(f"tenant_id: {args.id}")
            print(f"secret: {secret}")
            print("The old secret is now invalid. Store the new secret; shown only once.")
            return 0
        if args.cmd in ("tenant-pause", "tenant-resume"):
            try:
                store.set_tenant_paused(args.id, args.cmd == "tenant-pause")
            except KeyError:
                print(f"ERROR: unknown tenant: {args.id}", file=sys.stderr)
                return 2
            print(f"{'paused' if args.cmd == 'tenant-pause' else 'resumed'}: {args.id}")
            return 0
        if args.cmd == "tenant-limits":
            kwargs = {}
            if args.rate is not None:
                kwargs["rate_per_s"] = args.rate
            if args.burst is not None:
                kwargs["burst"] = args.burst
            if args.daily_answers is not None:
                kwargs["daily_answer_limit"] = args.daily_answers
            if args.daily_chars is not None:
                kwargs["daily_char_limit"] = args.daily_chars
            try:
                store.set_tenant_limits(args.id, **kwargs)
            except KeyError:
                print(f"ERROR: unknown tenant: {args.id}", file=sys.stderr)
                return 2
            except ValueError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2
            print(f"limits set: {args.id}")
            return 0
        if args.cmd == "tenant-set-webhook":
            if store.get_tenant(args.id) is None:
                print(f"ERROR: unknown tenant: {args.id}", file=sys.stderr)
                return 2
            try:
                check_webhook_url(args.url)
            except WebhookURLError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2
            store.set_tenant_webhook(args.id, args.url)
            print(f"webhook set: {args.id}")
            return 0
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())