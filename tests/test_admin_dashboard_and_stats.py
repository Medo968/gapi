from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.exam_box import ExamBoxConfig
from gapi.llm import TokenUsage
from gapi.store import InMemorySubmissionStore, SqliteStore, apply_migrations


def _make_client(store):
    app = create_app(store, tenant_auth=False, admin_token="secret-admin")
    return TestClient(app)


def test_dashboard_html_served():
    store = InMemorySubmissionStore()
    client = _make_client(store)
    res = client.get("/admin/dashboard")
    assert res.status_code == 200
    assert "GAPISP Dashboard" in res.text
    assert "/admin/llm-settings" in res.text
    assert "/admin/token-stats" in res.text


def test_llm_settings_get_and_update():
    store = InMemorySubmissionStore()
    client = _make_client(store)
    headers = {"X-Admin-Token": "secret-admin"}

    r = client.get("/admin/llm-settings", headers=headers)
    assert r.status_code == 200
    data = r.json()
    assert data["provider"] == "openrouter"
    assert "preset_providers" in data

    r2 = client.put(
        "/admin/llm-settings",
        headers=headers,
        json={
            "provider": "ollama",
            "model": "qwen2.5:7b",
            "parser_provider": "openrouter",
            "parser_model": "openai/gpt-4o-mini",
            "api_key": "sk-or-v1-1234567890abcdef",
        },
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["provider"] == "ollama"
    assert body2["model"] == "qwen2.5:7b"
    assert body2["parser_provider"] == "openrouter"
    assert body2["parser_model"] == "openai/gpt-4o-mini"
    assert body2["has_api_key"] is True
    assert "1234567890" not in (body2["api_key_masked"] or "")

    r3 = client.get("/admin/llm-settings", headers=headers)
    assert r3.status_code == 200
    assert r3.json()["provider"] == "ollama"
    assert r3.json()["model"] == "qwen2.5:7b"
    assert r3.json()["parser_provider"] == "openrouter"
    assert r3.json()["has_api_key"] is True

    audit = store.list_audit_entries(action="llm_settings.update")
    assert len(audit) == 1
    assert audit[0]["after"]["provider"] == "ollama"
    assert audit[0]["after"]["parser_model"] == "openai/gpt-4o-mini"


def test_token_stats_breakdown_in_memory():
    store = InMemorySubmissionStore()
    store.upsert_exam_box(
        ExamBoxConfig(
            tenant_id="t1",
            exam_id="math-101",
            provider_primary="together",
            model_slug="deepseek/deepseek-v4.1-flash-1214",
            daily_token_budget=10000,
        )
    )
    store.add_exam_token_usage(
        "t1", "math-101", "2026-12-25", 1200,
        prompt_tokens=1000,
        cached_prompt_tokens=400,
        completion_tokens=200,
        reasoning_tokens=0,
    )
    store.add_exam_token_usage(
        "t1", "math-101", "2026-12-24", 600,
        prompt_tokens=500,
        cached_prompt_tokens=200,
        completion_tokens=100,
        reasoning_tokens=0,
    )
    client = _make_client(store)
    headers = {"X-Admin-Token": "secret-admin"}

    r = client.get("/admin/token-stats", headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["totals"]["tokens_used"] == 1800
    assert body["totals"]["prompt_tokens"] == 1500
    assert body["totals"]["cached_prompt_tokens"] == 600
    assert body["totals"]["fresh_input_tokens"] == 900
    assert body["totals"]["completion_tokens"] == 300
    assert body["totals"]["cache_hit_ratio"] == 0.4

    assert len(body["exams"]) == 1
    ex = body["exams"][0]
    assert ex["tenant_id"] == "t1"
    assert ex["exam_id"] == "math-101"
    assert ex["provider_primary"] == "together"
    assert len(ex["days"]) == 2

    single = client.get("/admin/exam-boxes/t1/math-101/token-usage", headers=headers)
    assert single.status_code == 200
    sb = single.json()
    assert sb["cached_prompt_tokens"] == 600
    assert sb["fresh_input_tokens"] == 900
    assert sb["completion_tokens"] == 300


def test_token_stats_breakdown_sqlite():
    store = SqliteStore(":memory:")
    apply_migrations(store.conn)
    store.set_system_state("default_provider", "fireworks")
    store.set_system_state("default_model", "openai/gpt-4o-mini")
    assert store.get_system_state("default_provider") == "fireworks"
    assert store.get_system_state("default_model") == "openai/gpt-4o-mini"

    store.add_exam_token_usage(
        "t2", "bio-202", "2026-12-25", 1000,
        prompt_tokens=800,
        cached_prompt_tokens=600,
        completion_tokens=150,
        reasoning_tokens=50,
    )
    bd = store.get_exam_token_breakdown("t2", "bio-202")
    assert bd["tokens_used"] == 1000
    assert bd["prompt_tokens"] == 800
    assert bd["cached_prompt_tokens"] == 600
    assert bd["fresh_input_tokens"] == 200
    assert bd["completion_tokens"] == 150
    assert bd["reasoning_tokens"] == 50
    assert bd["cache_hit_ratio"] == 0.75

    stats = store.list_exam_token_stats(tenant_id="t2")
    assert len(stats) == 1
    assert stats[0]["exam_id"] == "bio-202"
    assert stats[0]["cached_prompt_tokens"] == 600


def test_pipeline_usage_detail_hook_invoked():
    from types import SimpleNamespace
    from gapi.pipeline import Pipeline

    recorded = []
    q = SimpleNamespace(
        exam_id="e1",
        question_id="q1",
        rubric_version="v1",
        profile="text",
    )
    reply = SimpleNamespace(
        usage=TokenUsage(
            prompt_tokens=300,
            completion_tokens=50,
            reasoning_tokens=0,
            cached_prompt_tokens=180,
            total_tokens=350,
        )
    )
    pipe = Pipeline(
        q,
        client=SimpleNamespace(),
        model="m",
        provider="p",
        usage_detail_hook=lambda u: recorded.append(u),
    )
    pipe._record_usage(reply)
    assert len(recorded) == 1
    assert recorded[0].cached_prompt_tokens == 180
    assert recorded[0].completion_tokens == 50
