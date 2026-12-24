"""H7 - concurrent LLM dispatch, LLMGate, and single-thread result handling.

SYNTHETIC plumbing evidence only: fake clocks, a client that sleeps 50 ms,
MockTransport for OpenRouterClient. No network, no spend, no accuracy claims.
"""

from __future__ import annotations

import re
import threading
import time

import httpx
import pytest

from gapi.budget import Budget, BudgetExceeded
from gapi.cache import InMemoryCache
from gapi.config import ConfigError, Settings
from gapi.llm import LLMError, LLMFatalError, LLMReply, MockClient, OpenRouterClient, TokenUsage
from gapi.llm_gate import LLMGate
from gapi.pipeline import Pipeline, PipelineConfig
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore
from gapi.worker import run_once

pytestmark = pytest.mark.synthetic

_INDEX_LINE = re.compile(r"^(\d+)\|<ans_[a-z0-9_]+>", re.MULTILINE)


def _subs(n, qid="Q1", prefix="s"):
    return [
        Submission(submission_id=f"{prefix}{i}", student_id="STU",
                   question_id=qid, answer=f"unique answer number {i}")
        for i in range(n)
    ]


class _SlowClient:
    """MockClient(full) behind a real sleep; tracks in-flight concurrency."""

    def __init__(self, delay=0.05):
        self._mock = MockClient(mode="full")
        self.delay = delay
        self.inflight = 0
        self.max_inflight = 0
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, prompt):
        with self._lock:
            self.inflight += 1
            self.calls += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            time.sleep(self.delay)
            return self._mock.complete(prompt)
        finally:
            with self._lock:
                self.inflight -= 1


def _run(q, subs, client, concurrency, on_grade=None, budget=None, cache=None, shuffle_seed=None):
    pipe = Pipeline(
        q, client, model="mock", provider="mock", cache=cache,
        config=PipelineConfig(batch_size=20, concurrency=concurrency, shuffle_seed=shuffle_seed),
        budget=budget,
    )
    return pipe.grade(subs, on_grade=on_grade)


def test_h7_forty_batches_concurrency_8_beats_half_serial(make_question):
    q = make_question("text", question_id="Q1")
    subs = _subs(800)  # 40 batches of 20
    serial_client = _SlowClient(0.05)
    t0 = time.perf_counter()
    serial = _run(q, subs, serial_client, concurrency=1)
    serial_s = time.perf_counter() - t0
    conc_client = _SlowClient(0.05)
    t0 = time.perf_counter()
    conc = _run(q, subs, conc_client, concurrency=8)
    conc_s = time.perf_counter() - t0
    assert conc_s < serial_s / 2, (serial_s, conc_s)
    assert conc_client.max_inflight <= 8
    assert conc_client.max_inflight >= 2, "no real concurrency happened"
    assert [g.model_dump() for g in conc] == [g.model_dump() for g in serial]


def test_h7_results_equal_serial_in_input_order(make_question):
    q = make_question("text", question_id="Q1")
    # 100 unique + 10 duplicate answers (different ids) + 5 forced zeros
    subs = _subs(100) + _subs(10, prefix="dup")
    subs += [Submission(submission_id=f"empty{i}", student_id="STU",
                        question_id="Q1", answer="") for i in range(5)]
    serial_cb, conc_cb = [], []
    serial = _run(q, subs, MockClient(mode="full"), 1, on_grade=serial_cb.append)
    conc = _run(q, subs, MockClient(mode="full"), 4, on_grade=conc_cb.append)
    assert [g.model_dump() for g in conc] == [g.model_dump() for g in serial]
    key = lambda g: (g.submission_id, g.score, g.status)
    assert sorted(map(key, conc_cb)) == sorted(map(key, serial_cb))


class _BisectClient:
    def __init__(self):
        self._mock = MockClient(mode="full")

    def complete(self, prompt):
        if len(_INDEX_LINE.findall(prompt)) > 10:
            raise LLMError("HTTP 400: too big", status=400, attempts=1)
        return self._mock.complete(prompt)


def test_h7_bisection_through_pool_equals_serial(make_question):
    q = make_question("text", question_id="Q1")
    subs = _subs(40)
    serial = _run(q, subs, _BisectClient(), 1)
    conc = _run(q, subs, _BisectClient(), 4)
    assert [g.model_dump() for g in conc] == [g.model_dump() for g in serial]


class _RetryClient:
    def __init__(self):
        self._mock = MockClient(mode="full")

    def complete(self, prompt):
        reply = self._mock.complete(prompt)
        if len(_INDEX_LINE.findall(prompt)) == 20:
            lines = reply.text.splitlines()
            return LLMReply(text="\n".join(lines[:-1]), model="mock",
                            provider="mock", usage=TokenUsage())
        return reply


def test_h7_parser_retry_through_pool_equals_serial(make_question):
    q = make_question("text", question_id="Q1")
    subs = _subs(40)
    serial = _run(q, subs, _RetryClient(), 1, shuffle_seed=42)
    conc = _run(q, subs, _RetryClient(), 4, shuffle_seed=42)
    assert [g.model_dump() for g in conc] == [g.model_dump() for g in serial]
    assert any("retried" in g.flags for g in conc)


class _FatalAtClient:
    def __init__(self, k):
        self.k = k
        self.calls = 0
        self._lock = threading.Lock()
        self._mock = MockClient(mode="full")

    def complete(self, prompt):
        with self._lock:
            self.calls += 1
            n = self.calls
        if n == self.k:
            time.sleep(0.05)
            raise LLMFatalError("HTTP 401: bad key", status=401, attempts=1)
        time.sleep(0.01 if n < self.k else 0.05)
        return self._mock.complete(prompt)


def test_h7_fatal_stops_submissions_and_propagates(make_question):
    q = make_question("text", question_id="Q1")
    subs = _subs(800)
    client = _FatalAtClient(k=3)
    emitted = []
    with pytest.raises(LLMFatalError):
        _run(q, subs, client, 4, on_grade=emitted.append)
    assert client.calls <= 3 + 4, "submitted more than k + concurrency batches"
    assert len(emitted) < 800
    assert len(emitted) % 20 == 0, "only fully finished chunks may be emitted"
    assert len(emitted) >= 40, "chunks finished before the fatal must stay saved"


class _TokensClient:
    def __init__(self):
        self._mock = MockClient(mode="full")
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        r = self._mock.complete(prompt)
        return LLMReply(text=r.text, model="mock", provider="mock",
                        usage=TokenUsage(total_tokens=100))


def test_h7_budget_exceeded_stops_and_propagates(make_question):
    q = make_question("text", question_id="Q1")
    client = _TokensClient()
    with pytest.raises(BudgetExceeded):
        _run(q, _subs(800), client, 4, budget=Budget(cap=1))
    assert client.calls <= 8, "bounded waste: at most ~concurrency batches"


class _FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            return self.now

    def sleep(self, dt):
        with self._lock:
            self.sleeps.append(dt)
            self.now += dt


def test_h7_gate_rps_sliding_window():
    clock = _FakeClock()
    gate = LLMGate(max_rps=2, max_tpm=0, clock=clock, sleep=clock.sleep)
    gate.acquire(10)
    gate.acquire(10)
    assert clock.sleeps == []
    gate.acquire(10)
    assert len(clock.sleeps) == 1
    assert clock.sleeps[0] == pytest.approx(1.0)
    assert clock.now == pytest.approx(1.0)


def test_h7_gate_tpm_window_and_adjust():
    clock = _FakeClock()
    gate = LLMGate(max_rps=0, max_tpm=100, clock=clock, sleep=clock.sleep)
    gate.acquire(80)
    gate.adjust(-50)
    gate.acquire(60)
    assert clock.sleeps == []
    gate.acquire(20)
    assert clock.now == pytest.approx(60.0)


def test_h7_gate_unlimited_never_sleeps():
    clock = _FakeClock()
    gate = LLMGate(0, 0, clock=clock, sleep=clock.sleep)
    for _ in range(100):
        gate.acquire(10_000)
    assert clock.sleeps == []


def test_h7_gate_penalize_pauses_every_thread():
    clock = _FakeClock()
    gate = LLMGate(0, 0, clock=clock, sleep=clock.sleep)
    gate.penalize(5.0)
    returned_at = []

    def worker():
        gate.acquire(10)
        returned_at.append(clock())

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert len(returned_at) == 4
    assert all(t >= 5.0 for t in returned_at), "a thread ignored the shared pause"


class _GateSpy:
    def __init__(self):
        self.acquired = []
        self.adjusted = []
        self.penalties = []

    def acquire(self, est):
        self.acquired.append(est)

    def adjust(self, delta):
        self.adjusted.append(delta)

    def penalize(self, seconds):
        self.penalties.append(seconds)


def _ok_json():
    return {
        "choices": [{"message": {"content": "1|R1"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "model": "m", "provider": "p",
    }


def test_h7_openrouter_calls_gate_acquire_and_adjust():
    spy = _GateSpy()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=_ok_json()))
    client = OpenRouterClient(
        api_key="test-key", model="m", provider_only=("p",),
        transport=transport, gate=spy, sleep=lambda s: None,
    )
    try:
        client.complete("x" * 300)
    finally:
        client.close()
    assert spy.acquired == [100]
    assert spy.adjusted == [15 - 100]


def test_h7_openrouter_penalizes_gate_on_429_with_retry_after():
    spy = _GateSpy()
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "7"}, json={})
        return httpx.Response(200, json=_ok_json())

    client = OpenRouterClient(
        api_key="test-key", model="m", provider_only=("p",),
        transport=httpx.MockTransport(handler), gate=spy, sleep=lambda s: None,
    )
    try:
        client.complete("prompt text")
    finally:
        client.close()
    assert len(spy.acquired) == 2, "acquire before every attempt"
    assert len(spy.penalties) == 1
    assert spy.penalties[0] >= 7.0, "must honour Retry-After"


class _SpyStore(InMemorySubmissionStore):
    def __init__(self):
        super().__init__()
        self.save_idents = []

    def save_grade(self, grade):
        self.save_idents.append(threading.get_ident())
        return super().save_grade(grade)

    def save_grades(self, grades):
        for g in grades:
            self.save_idents.append(threading.get_ident())
        return super().save_grades(grades)


class _SpyCache(InMemoryCache):
    def __init__(self):
        super().__init__()
        self.put_idents = []

    def put(self, *a, **kw):
        self.put_idents.append(threading.get_ident())
        return super().put(*a, **kw)


def test_h7_db_and_cache_only_used_from_calling_thread(make_question):
    q = make_question("text", question_id="Q1")
    store = _SpyStore()
    for s in _subs(60):
        store.enqueue(s)
    cache = _SpyCache()
    main_ident = threading.get_ident()
    stats = run_once(
        store, {"Q1": q}, lambda _q: _SlowClient(0.01),
        model="mock", provider="mock", batch_size=20,
        cache=cache, concurrency=4,
    )
    assert stats.graded == 60
    assert store.save_idents and all(i == main_ident for i in store.save_idents)
    assert cache.put_idents and all(i == main_ident for i in cache.put_idents)


def test_h7_pipeline_config_concurrency_validation():
    assert PipelineConfig().concurrency == 1
    assert PipelineConfig(concurrency=64).concurrency == 64
    with pytest.raises(ValueError):
        PipelineConfig(concurrency=0)
    with pytest.raises(ValueError):
        PipelineConfig(concurrency=65)


def test_h7_settings_llm_defaults_and_validation():
    s = Settings.from_env({})
    assert s.llm_concurrency == 4
    assert s.llm_max_rps == 0
    assert s.llm_max_tpm == 0
    s = Settings.from_env({"GAPI_LLM_CONCURRENCY": "8", "GAPI_LLM_MAX_RPS": "2.5",
                           "GAPI_LLM_MAX_TPM": "100000"})
    assert s.llm_concurrency == 8
    assert s.llm_max_rps == 2.5
    assert s.llm_max_tpm == 100000
    for bad in ("0", "65", "abc"):
        with pytest.raises(ConfigError):
            Settings.from_env({"GAPI_LLM_CONCURRENCY": bad})
    with pytest.raises(ConfigError):
        Settings.from_env({"GAPI_LLM_MAX_RPS": "-1"})
    with pytest.raises(ConfigError):
        Settings.from_env({"GAPI_LLM_MAX_TPM": "-5"})


def test_h7_worker_main_builds_client_and_gate_once(tmp_path, monkeypatch, make_question):
    import gapi.worker as worker_mod

    qdir = tmp_path / "qs"
    qdir.mkdir()
    q = make_question("text", question_id="Q1")
    (qdir / "Q1.json").write_text(q.model_dump_json(), encoding="utf-8")

    built = []
    real_build = worker_mod.build_client

    def spy_build(settings, gate=None):
        built.append(gate)
        return real_build(settings, gate=gate)

    captured = {}
    monkeypatch.setattr(worker_mod, "build_client", spy_build)
    monkeypatch.setattr(worker_mod, "configure_logging", lambda **kw: None)
    monkeypatch.setattr(worker_mod, "loop",
                        lambda *a, **kw: captured.update(kw, factory=a[2]))
    rc = worker_mod.main(
        argv=["--once", "--questions", str(qdir)],
        env={"GAPI_STORE_PATH": str(tmp_path / "db"), "GAPI_PROVIDER": "mock"},
    )
    assert rc == 0
    assert len(built) == 1, "client must be built once, not per question"
    assert isinstance(built[0], LLMGate)
    assert captured["concurrency"] == 4
    assert captured["factory"](q) is captured["factory"](q), "same client reused"