"""Phase 2 task 11 - observability: structured logging + metrics.

JsonFormatter      logging.Formatter -> one JSON object per line
Metrics            counter registry with inc() / snapshot()
metrics_text()     Prometheus exposition format
configure_logging  replace root handlers with JSON to stderr

The API accepts metrics=Metrics() in create_app() and exposes GET /metrics
(always open, like /healthz and /readyz).
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    """One JSON object per log record, on one line."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> None:
    """Replace the root logger's handlers with a single JSON-to-stderr one.

    Called once at entry point startup (python -m gapi.api / gapi.worker).
    Not called at import time, so tests' caplog continues to work.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level)


class Metrics:
    """Thread-safe counter registry. Counters only increase."""

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}
        self._lock = threading.Lock()

    def inc(self, name: str, amount: int = 1) -> None:
        if amount < 0:
            raise ValueError(f"metrics can only increase, got {amount}")
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + amount

    def snapshot(self) -> dict[str, int]:
        """Return a copy so callers cannot mutate internal state."""
        with self._lock:
            return dict(self._counters)


def metrics_text(metrics: Metrics) -> str:
    """Prometheus text exposition format. Empty metrics -> empty string."""
    snapshot = metrics.snapshot()
    if not snapshot:
        return ""
    lines: list[str] = []
    for name in sorted(snapshot):
        lines.append(f"# TYPE {name} counter")
        lines.append(f"{name} {snapshot[name]}")
    return "\n".join(lines) + "\n"
