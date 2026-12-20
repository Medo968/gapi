"""H11: synthetic load test for the GAPI ingest -> grade -> pull path.

SYNTHETIC: plumbing and relative behaviour only, not production capacity.

Starts the real FastAPI app on 127.0.0.1 (random port) in a thread, two tenants,
a SQLite store in a temp dir (or --store <postgres url>), and a MockClient wrapped
with configurable latency. Client threads post signed batches and record the ack
time per id; a poller reads GET /v1/grades from its cursor every second and records
the first time each id is seen; the worker grades in-process. --crash-at-call K makes
the K-th LLM call raise a non-LLM exception inside the worker run; the harness catches
it and calls run_once again.

Note: SQLite graded_at has one-second resolution, so a crash-regrade within the same
second can sort before an advancing cursor. The poller therefore re-scans from the
start once it catches up, so no regraded row is missed.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from gapi.api import create_app
from gapi.llm import LLMError, MockClient
from gapi.rubric import load_questions
from gapi.store import open_store
from gapi.tenant_auth import sign
from gapi.worker import run_once

SYNTHETIC_BANNER = "SYNTHETIC: plumbing and relative behaviour only, not production capacity"


class LatencyClient:
    """MockClient behind configurable latency/jitter/429, with a one-shot crash."""

    def __init__(self, inner, latency_ms, jitter_ms, rate_429, crash_at_call, seed):
        self._inner = inner
        self._latency_ms = latency_ms
        self._jitter_ms = jitter_ms
        self._rate_429 = rate_429
        self._crash_at_call = crash_at_call
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self.calls = 0
        self.inflight = 0
        self.max_inflight = 0
        self.crashed = False

    def complete(self, prompt):
        with self._lock:
            self.calls += 1
            n = self.calls
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            crash = bool(self._crash_at_call) and n == self._crash_at_call and not self.crashed
            if crash:
                self.crashed = True
            r429 = self._rate_429 > 0 and self._rng.random() < self._rate_429
            delay = max(0.0, self._latency_ms + self._rng.uniform(-self._jitter_ms, self._jitter_ms))
        try:
            if crash:
                raise RuntimeError("loadtest: simulated worker crash")
            time.sleep(delay / 1000.0)
            if r429:
                raise LLMError("HTTP 429", status=429, attempts=1)
            return self._inner.complete(prompt)
        finally:
            with self._lock:
                self.inflight -= 1


class _LockedStore:
    """Serialize all store calls: the API threadpool, worker and poller share one
    SQLite connection in-process, which sqlite3 does not allow concurrently."""

    def __init__(self, inner):
        self._inner = inner
        self._lock = threading.RLock()

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if callable(attr):
            def locked(*a, **kw):
                with self._lock:
                    return attr(*a, **kw)
            return locked
        return attr


def _pct(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[k]


def run_loadtest(*, students=50, answers_per_student=6, unique_ratio=1.0, questions="samples",
                 latency_ms=10, jitter_ms=0, rate_429=0.0, concurrency=4, batch_size=20,
                 client_threads=4, crash_at_call=0, store_url=None, seed=0,
                 poll_interval=0.2, max_wait=60.0):
    rng = random.Random(seed)
    tmpdir = None
    if store_url:
        store = open_store(store_url)
    else:
        tmpdir = tempfile.mkdtemp(prefix="gapi_loadtest_")
        store = open_store(str(Path(tmpdir) / "load.db"))
    store = _LockedStore(store)
    secrets = {}
    for tid in ("load_a", "load_b"):
        secret = f"{tid}_secret_" + "x" * 40
        store.create_tenant(tid, tid, f"key_{tid}", secret)
        secrets[tid] = secret
    questions_map = load_questions(Path(questions))
    qids = sorted(questions_map)
    client = LatencyClient(MockClient(mode="full"), latency_ms, jitter_ms, rate_429, crash_at_call, seed)
    app = create_app(store, tenant_auth=True, known_question_ids=set(qids))
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("loadtest: API server did not start")
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    base = f"http://127.0.0.1:{port}"

    total = students * answers_per_student
    n_unique = max(1, int(total * unique_ratio))
    by_tenant = {"load_a": [], "load_b": []}
    for i in range(total):
        tid = "load_a" if i % 2 == 0 else "load_b"
        qid = qids[i % len(qids)]
        student = f"stu{i % students}"
        answer = f"synthetic answer {i % n_unique}"
        by_tenant[tid].append((f"s{i}", qid, student, answer))
    batches = []
    for tid, subs in by_tenant.items():
        for i in range(0, len(subs), batch_size):
            batches.append((tid, subs[i:i + batch_size]))

    ack_time = {}
    duplicates = [0]
    ack_lock = threading.Lock()
    bq = queue.Queue()
    for b in batches:
        bq.put(b)

    def client_worker():
        with httpx.Client(base_url=base, timeout=30) as hc:
            while True:
                try:
                    tid, subs = bq.get_nowait()
                except queue.Empty:
                    return
                payload = {"submissions": [
                    {"submission_id": cid, "student_id": stu, "question_id": qid, "answer": ans}
                    for (cid, qid, stu, ans) in subs]}
                body = json.dumps(payload).encode("utf-8")
                ts = str(int(time.time()))
                sig = sign(secrets[tid], ts, "POST", "/v1/submissions", "", body)
                headers = {"X-Gapi-Key": f"key_{tid}", "X-Gapi-Timestamp": ts,
                           "X-Gapi-Signature": sig, "Content-Type": "application/json"}
                r = hc.post("/v1/submissions", content=body, headers=headers)
                ack = time.time()
                if r.status_code == 202:
                    b = r.json()
                    with ack_lock:
                        for cid in b.get("accepted", []):
                            ack_time[f"{tid}/{cid}"] = ack
                        duplicates[0] += len(b.get("duplicates", []))

    first_seen = {}
    seen_lock = threading.Lock()
    stop_poll = threading.Event()

    def poller():
        cursors = {"load_a": "", "load_b": ""}
        with httpx.Client(base_url=base, timeout=30) as hc:
            while not stop_poll.is_set():
                for tid in ("load_a", "load_b"):
                    while not stop_poll.is_set():
                        ts = str(int(time.time()))
                        query = "limit=5000" + (f"&cursor={cursors[tid]}" if cursors[tid] else "")
                        sig = sign(secrets[tid], ts, "GET", "/v1/grades", query, b"")
                        headers = {"X-Gapi-Key": f"key_{tid}", "X-Gapi-Timestamp": ts,
                                   "X-Gapi-Signature": sig}
                        r = hc.get("/v1/grades?" + query, headers=headers)
                        if r.status_code != 200:
                            break
                        b = r.json()
                        now = time.time()
                        with seen_lock:
                            for g in b["grades"]:
                                first_seen.setdefault(f"{tid}/{g['submission_id']}", now)
                        cursors[tid] = b["next"]
                        if not b["has_more"]:
                            cursors[tid] = ""  # caught up: re-scan next pass (same-second regrades)
                            break
                stop_poll.wait(poll_interval)

    stop_worker = threading.Event()

    def worker_loop():
        while not stop_worker.is_set():
            try:
                stats = run_once(store, questions_map, lambda q: client,
                                 model="mock", provider="mock",
                                 batch_size=batch_size, concurrency=concurrency)
                if stats.graded == 0:
                    stop_worker.wait(0.05)
            except RuntimeError:
                pass  # crash-at-call: harness catches and calls run_once again

    pt = threading.Thread(target=poller, daemon=True)
    pt.start()
    wt = threading.Thread(target=worker_loop, daemon=True)
    wt.start()
    ingest_start = time.time()
    cts = [threading.Thread(target=client_worker) for _ in range(client_threads)]
    for t in cts:
        t.start()
    for t in cts:
        t.join()
    ingest_end = time.time()
    deadline = time.time() + max_wait
    while time.time() < deadline:
        with ack_lock:
            acked = set(ack_time)
        with seen_lock:
            seen = set(first_seen)
        if acked and acked <= seen:
            break
        time.sleep(0.05)
    stop_worker.set()
    stop_poll.set()
    server.should_exit = True
    server_thread.join(timeout=5)
    wt.join(timeout=5)
    pt.join(timeout=5)
    with ack_lock:
        acked = dict(ack_time)
    with seen_lock:
        seen = dict(first_seen)
    lost = [nid for nid in acked if nid not in seen]
    latencies = [seen[nid] - acked[nid] for nid in acked if nid in seen]
    grading_span = (max(seen.values()) - min(seen.values())) if seen else 0.0
    report = {
        "answers_acked": len(acked),
        "answers_seen_graded": sum(1 for nid in acked if nid in seen),
        "lost": len(lost),
        "duplicates": duplicates[0],
        "p50_s": round(_pct(latencies, 50), 4),
        "p95_s": round(_pct(latencies, 95), 4),
        "max_s": round(max(latencies), 4) if latencies else 0.0,
        "ingest_answers_per_s": round(len(acked) / max(1e-9, ingest_end - ingest_start), 2),
        "grading_answers_per_s": round(len(seen) / max(1e-9, grading_span), 2) if seen else 0.0,
        "llm_calls": client.calls,
        "effective_concurrency": client.max_inflight,
    }
    store.close()
    return report


def extrapolation(args, report):
    total = args.students * args.answers_per_student
    unique = max(1, int(total * args.unique_ratio))
    calls = math.ceil(unique / args.batch_size)
    seconds = 3 * 3600
    needed = math.ceil(calls * args.llm_latency_ms / 1000.0 / seconds)
    lines = [
        "EXTRAPOLATION (not measured):",
        f"  unique answers = {total} * {args.unique_ratio} = {unique}",
        f"  calls ~= ceil({unique} / {args.batch_size}) = {calls}",
        f"  concurrency to finish in 3h at {args.llm_latency_ms}ms = "
        f"ceil({calls} * {args.llm_latency_ms} / 1000 / {seconds}) = {needed}",
    ]
    return chr(10).join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="evals.loadtest", description="SYNTHETIC GAPI load test")
    p.add_argument("--students", type=int, default=50)
    p.add_argument("--answers-per-student", type=int, default=6)
    p.add_argument("--unique-ratio", type=float, default=1.0)
    p.add_argument("--questions", default="samples")
    p.add_argument("--llm-latency-ms", type=float, default=10)
    p.add_argument("--llm-jitter-ms", type=float, default=0)
    p.add_argument("--llm-429-rate", type=float, default=0.0)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--client-threads", type=int, default=4)
    p.add_argument("--crash-at-call", type=int, default=0)
    p.add_argument("--store", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    report = run_loadtest(
        students=args.students, answers_per_student=args.answers_per_student,
        unique_ratio=args.unique_ratio, questions=args.questions,
        latency_ms=args.llm_latency_ms, jitter_ms=args.llm_jitter_ms,
        rate_429=args.llm_429_rate, concurrency=args.concurrency,
        batch_size=args.batch_size, client_threads=args.client_threads,
        crash_at_call=args.crash_at_call, store_url=args.store, seed=args.seed)
    print(SYNTHETIC_BANNER)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for k, v in report.items():
            print(f"{k}: {v}")
    print(extrapolation(args, report))
    return 0 if report["lost"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())