"""Phase 2 task 21 - WAL uploader entry point (python -m gapi.wal_uploader).

Reads Settings, opens FileStorage(settings.storage_root), and runs
wal.upload_loop over settings.wal_root. --once runs one pass and exits
(cron / systemd-timer friendly); default loops forever at --interval seconds.

Missing or invalid settings -> exit 2. LLM is never touched ? this is pure
file I/O; no provider check happens here.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from .config import ConfigError, Settings
from .observability import configure_logging
from .storage import FileStorage
from .wal import current_bucket, upload_loop


def main(argv=None, env=None) -> int:
    parser = argparse.ArgumentParser(
        prog="gapi.wal_uploader",
        description="GAPI WAL uploader (uploads closed-hour WAL files to storage)",
    )
    parser.add_argument("--once", action="store_true",
                        help="run one pass then exit (cron / systemd timer friendly)")
    parser.add_argument("--interval", type=float, default=60.0,
                        help="seconds between passes when looping (default 60)")
    parser.add_argument("--log-level", default="INFO",
                        help="logging level name (default INFO)")
    args = parser.parse_args(argv)

    level = getattr(logging, args.log_level.upper(), logging.INFO)
    configure_logging(level=level)

    try:
        settings = Settings.from_env(env)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if settings.wal_root is None:
        print("ERROR: GAPI_WAL_ROOT is not set; nothing to upload", file=sys.stderr)
        return 2
    if settings.storage_root is None:
        print("ERROR: GAPI_STORAGE_ROOT is not set; no upload destination",
              file=sys.stderr)
        return 2

    backend = FileStorage(settings.storage_root)
    upload_loop(
        settings.wal_root, backend,
        interval_s=args.interval,
        now_bucket_fn=current_bucket,
        sleep=time.sleep,
        iterations=1 if args.once else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
