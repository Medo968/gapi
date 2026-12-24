"""Task 7 -- provider failover, per-exam-box resolution, pin to Together.
SYNTHETIC only (rule 9). Fake clients / MockTransport; no network.
"""
from __future__ import annotations
import re
import httpx
import pytest
import gapi.llm as llm
import gapi.worker as worker_mod
from gapi.cache import InMemoryCache
from gapi.config import Settings
from gapi.exam_box import ExamBoxConfig
from gapi.llm import (DEFAULT_PROVIDER_SLUG, LLMError, LLMReply, MockClient,
                      OllamaClient, OpenRouterClient, TokenUsage, build_client)
from gapi.normalize import normalize
from gapi.pipeline import Pipeline
from gapi.registration import load_questions_from_store
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore

pytestmark = pytest.mark.synthetic


def _or_settings(**extra):
    env = {"GAPI_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "sk-test"}
    env.update(extra)
    return Settings.from_env(env)


def test_build_client_together_pin():
    c = build_client(_or_settings(), provider="together")
    assert isinstance(c, OpenRouterClient) and c.provider_only == ("together",)


def test_build_client_fireworks_pin():
    c = build_client(_or_settings(), provider="fireworks")
    assert isinstance(c, OpenRouterClient) and c.provider_only == ("fireworks",)


def test_build_client_default_uses_settings_and_together_pin():
    assert DEFAULT_PROVIDER_SLUG == "together"
    s = _or_settings()
    assert s.provider_only == "together"
    c = build_client(s)
    assert isinstance(c, OpenRouterClient) and c.provider_only == ("together",)


def test_build_client_mock_and_ollama():
    assert isinstance(build_client(Settings.from_env({"GAPI_PROVIDER": "mock"})), MockClient)
    c = build_client(Settings.from_env({"GAPI_PROVIDER": "ollama", "GAPI_MODEL": "test:latest"}))
    assert isinstance(c, OllamaClient)


def test_build_client_explicit_openrouter_is_pinless():
    c = build_client(_or_settings(), provider="openrouter")
    assert isinstance(c, OpenRouterClient) and c.provider_only is None


def test_openrouter_reply_provider_falls_back_to_pin(monkeypatch):
    real = httpx.Client
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "1|-"}}], "usage": {}})
    def factory(*a, **k):
        k["transport"] = httpx.MockTransport(handler)
        return real(*a, **k)
    monkeypatch.setattr(llm.httpx, "Client", factory)
    c = OpenRouterClient(api_key="sk-test", model="m", provider_only=("fireworks",))
    assert c.complete("1|\u27e6x\u27e7").provider == "fireworks"


def test_model_slug_fallback_effective():
    a = ExamBoxConfig(exam_id="E", model_slug="m1")
    assert a.model_slug_fallback is None and a.effective_fallback_model() == "m1"
    b = ExamBoxConfig(exam_id="E", model_slug="m1", model_slug_fallback="m2")
    assert b.effective_fallback_model() == "m2"


def test_question_tenant_id_default_and_set(make_question):
    assert make_question("text").tenant_id == "default"
    assert make_question("text", tenant_id="t-x").tenant_id == "t-x"


def test_load_questions_from_store_sets_tenant(make_question):
    store = InMemorySubmissionStore()
    store.save_question("t-a", make_question("text", question_id="QA"))
    store.save_question("t-b", make_question("text", question_id="QB"))
    qs = load_questions_from_store(store)
    assert qs["QA"].tenant_id == "t-a" and qs["QB"].tenant_id == "t-b"


class _FakeClient:
    def __init__(self, provider, model, fail):
        self.provider, self.model, self.fail = provider, model, fail
        self.calls = 0
    def complete(self, prompt):
        self.calls += 1
        if self.fail:
            raise LLMError("synthetic outage", status=503)
        idxs = re.findall(r"^(\d+)\|", prompt, re.M)
        items = ",".join(re.findall(r"^- (R\d+)", prompt, re.M)) or "-"
        text = "\n".join(f"{i}|{items}" for i in idxs)
        return LLMReply(text=text, model=self.model, provider=self.provider, usage=TokenUsage())


@pytest.fixture
def fake_build(monkeypatch):
    built, failing = [], {"together"}
    def _build(settings, *, provider=None, model=None, gate=None):
        slug = provider if provider is not None else settings.provider
        c = _FakeClient(slug, model or settings.model, slug in failing)
        built.append(c)
        return c
    monkeypatch.setattr(worker_mod, "build_client", _build)
    return built, failing


def _eb(exam_id, **kw):
    base = dict(exam_id=exam_id, tenant_id="t-a", provider_primary="together",
                provider_fallback="fireworks", model_slug="m1", model_slug_fallback="m2",
                consecutive_errors_before_failover=3, batch_size=20)
    base.update(kw)
    return ExamBoxConfig(**base)


def _setup(make_question, store, eb, n):
    q = make_question("text", question_id="Q1").model_copy(update={"tenant_id": eb.tenant_id})
    store.upsert_exam_box(eb)
    for i in range(n):
        store.enqueue(Submission(submission_id=f"S{i:03d}", student_id="STU",
                                 question_id="Q1", answer=f"synthetic answer {i}"))
    return q


def _run(store, q):
    return worker_mod.run_once(store, {"Q1": q}, lambda _q: MockClient(mode="full"),
                               model="mock", provider="mock", batch_size=20,
                               breaker_fails=5, concurrency=1,
                               settings=Settings.from_env({"GAPI_PROVIDER": "mock"}))


def test_failover_cascade_records_fallback_provider(make_question, fake_build):
    built, failing = fake_build
    store = InMemorySubmissionStore()
    q = _setup(make_question, store, _eb(make_question("text", question_id="Q1").exam_id), 60)
    stats = _run(store, q)
    assert stats.outage is False
    assert [c for c in built if c.provider == "fireworks"], "fallback must be built"
    grades = [store.get_grade(f"S{i:03d}") for i in range(40, 60)]
    assert all(g is not None and g.provider == "fireworks" and g.status == "auto" for g in grades)


def test_failover_double_failure_outage(make_question, fake_build):
    built, failing = fake_build
    failing.add("fireworks")
    store = InMemorySubmissionStore()
    q = _setup(make_question, store, _eb(make_question("text", question_id="Q1").exam_id), 60)
    assert _run(store, q).outage is True


def test_failover_threshold(make_question, fake_build):
    built, failing = fake_build
    eb = _eb(make_question("text", question_id="Q1").exam_id)
    store = InMemorySubmissionStore()
    q = _setup(make_question, store, eb, 20)
    stats = _run(store, q)
    assert not [c for c in built if c.provider == "fireworks"], "2 errors < threshold 3"
    assert [c for c in built if c.provider == "together"][0].calls == 2
    assert stats.outage is True
    built.clear()
    store2 = InMemorySubmissionStore()
    q2 = _setup(make_question, store2, eb, 60)
    stats2 = _run(store2, q2)
    assert [c for c in built if c.provider == "fireworks"], "3rd error must fail over"
    assert [c for c in built if c.provider == "together"][0].calls == 3
    assert stats2.outage is False


def test_failover_cache_isolation(make_question):
    q = make_question("text", question_id="Q1")
    eb = _eb(q.exam_id)
    cache = InMemoryCache()
    _, hf = normalize("synthetic answer", q)
    primary = Pipeline(q, MockClient(mode="full"), model="m1", provider="together", cache=cache, exam_box=eb)
    fallback = Pipeline(q, MockClient(mode="full"), model="m2", provider="fireworks", cache=cache, exam_box=eb)
    assert primary._key(hf) != fallback._key(hf)
