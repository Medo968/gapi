"""Phase 2 task 11 - observability: structured logging + metrics.

gapi/observability.py:
  JsonFormatter       logging.Formatter -> one JSON object per line
  Metrics             counter registry with inc() / snapshot()
  metrics_text()      Prometheus exposition format
  configure_logging() replace root handlers with JSON to stderr

API wiring:
  create_app(..., metrics=Metrics()) exposes GET /metrics
  submit increments metrics["submissions_received"] per submission in the batch
  /metrics is always open (like /healthz, /readyz) even when api_token is set

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.observability import JsonFormatter, Metrics, metrics_text
from gapi.store import InMemorySubmissionStore

pytestmark = pytest.mark.synthetic


def _payload(sid, qid="Q1", answer="a", student="STU"):
    return {
        "submission_id": sid,
        "student_id": student,
        "question_id": qid,
        "answer": answer,
    }


# ---- JsonFormatter ----

def test_json_formatter_outputs_parseable_line():
    fmt = JsonFormatter()
    record = logging.LogRecord(
        name="gapi.test", level=logging.INFO, pathname=__file__, lineno=1,
        msg="hello", args=(), exc_info=None,
    )
    line = fmt.format(record)
    parsed = json.loads(line)
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "gapi.test"
    assert parsed["msg"] == "hello"
    assert "ts" in parsed


def test_json_formatter_formats_args():
    fmt = JsonFormatter()
    record = logging.LogRecord(
        name="gapi.test", level=logging.INFO, pathname=__file__, lineno=1,
        msg="count=%d name=%s", args=(3, "abc"), exc_info=None,
    )
    parsed = json.loads(fmt.format(record))
    assert parsed["msg"] == "count=3 name=abc"


def test_json_formatter_includes_exception():
    fmt = JsonFormatter()
    try:
        1 / 0
    except ZeroDivisionError:
        import sys
        exc_info = sys.exc_info()
    record = logging.LogRecord(
        name="gapi.test", level=logging.ERROR, pathname=__file__, lineno=1,
        msg="boom", args=(), exc_info=exc_info,
    )
    parsed = json.loads(fmt.format(record))
    assert "ZeroDivisionError" in parsed.get("exc", "")


# ---- Metrics ----

def test_metrics_empty_snapshot():
    assert Metrics().snapshot() == {}


def test_metrics_inc_default_by_one():
    m = Metrics()
    m.inc("foo")
    m.inc("foo")
    assert m.snapshot() == {"foo": 2}


def test_metrics_inc_custom_amount():
    m = Metrics()
    m.inc("foo", 5)
    m.inc("foo", 3)
    assert m.snapshot() == {"foo": 8}


def test_metrics_inc_negative_rejected():
    m = Metrics()
    with pytest.raises(ValueError, match="increase"):
        m.inc("foo", -1)


def test_metrics_snapshot_is_a_copy():
    m = Metrics()
    m.inc("foo")
    snap = m.snapshot()
    snap["foo"] = 999
    assert m.snapshot()["foo"] == 1


# ---- metrics_text ----

def test_metrics_text_empty():
    assert metrics_text(Metrics()) == ""


def test_metrics_text_prometheus_format():
    m = Metrics()
    m.inc("submissions_received", 7)
    m.inc("batches_graded", 2)
    text = metrics_text(m)
    lines = text.strip().splitlines()
    assert "# TYPE submissions_received counter" in lines
    assert "submissions_received 7" in lines
    assert "# TYPE batches_graded counter" in lines
    assert "batches_graded 2" in lines


# ---- API wiring ----

def test_api_metrics_endpoint_exists_when_provided():
    store = InMemorySubmissionStore()
    metrics = Metrics()
    client = TestClient(create_app(store, metrics=metrics))
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "text/plain" in r.headers["content-type"]


def test_api_metrics_endpoint_404_when_not_provided():
    store = InMemorySubmissionStore()
    client = TestClient(create_app(store))
    r = client.get("/metrics")
    assert r.status_code == 404


def test_api_increments_submissions_received():
    store = InMemorySubmissionStore()
    metrics = Metrics()
    client = TestClient(create_app(store, metrics=metrics))
    client.post("/v1/submissions", json={
        "submissions": [_payload("S1"), _payload("S2"), _payload("S3")],
    })
    assert metrics.snapshot().get("submissions_received") == 3


def test_api_metrics_endpoint_reflects_counters():
    store = InMemorySubmissionStore()
    metrics = Metrics()
    client = TestClient(create_app(store, metrics=metrics))
    client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    text = client.get("/metrics").text
    assert "submissions_received 1" in text


def test_api_metrics_always_open_even_with_auth():
    store = InMemorySubmissionStore()
    metrics = Metrics()
    client = TestClient(create_app(store, metrics=metrics, api_token="secret"))
    # /metrics must work without the bearer token
    r = client.get("/metrics")
    assert r.status_code == 200
