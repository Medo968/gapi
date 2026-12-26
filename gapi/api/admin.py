"""Task 6A -- Admin API router.

All routes live under ``/admin`` and are guarded by ``_require_admin_token``.
If ``admin_token`` is None (``GAPI_ADMIN_TOKEN`` unset), every request returns
503 ``{"detail": "admin disabled"}``. Missing or mismatched ``X-Admin-Token``
returns 401 ``{"detail": "unauthorized"}``.

MFA/VPN enforcement belongs at the deployment/network layer, not in code.
"""

from __future__ import annotations

import hmac
import secrets
from typing import Any, Literal

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from ..config import Settings
from ..crypto import decrypt_secret, encrypt_secret
from ..exam_box import ExamBoxConfig
from ..llm import build_client
from ..overrides import backfill_override
from ..rubric_parser import parse_rubric_message
from ..shadow import get_shadow_compare_report, run_shadow_compare
from ..store import open_cache
from ..teachers import (
    ExamDefinition,
    QuestionSpec,
    create_teacher,
    delete_exam_definition,
    delete_teacher,
    find_teacher_by_token,
    get_exam_definition,
    get_teacher,
    get_teacher_preferences,
    list_exam_definitions,
    list_teachers,
    resolve_exam_effective_settings,
    rotate_teacher_token,
    save_exam_definition,
    set_exam_batch_size,
    set_exam_settings,
    set_teacher_preferences,
    sync_exam_to_questions,
)

_DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")

PRESET_PROVIDERS = [
    {"id": "openrouter", "label": "OpenRouter (auto-route)"},
    {"id": "wafer", "label": "OpenRouter → Wafer pin"},
    {"id": "coreweave", "label": "OpenRouter → CoreWeave pin"},
    {"id": "relace", "label": "OpenRouter → Relace pin"},
    {"id": "together", "label": "OpenRouter → Together pin"},
    {"id": "fireworks", "label": "OpenRouter → Fireworks pin"},
    {"id": "deepinfra", "label": "OpenRouter → DeepInfra pin"},
    {"id": "deepseek_direct", "label": "DeepSeek Direct (api.deepseek.com)"},
    {"id": "google_ai_studio", "label": "Google AI Studio (Gemini / Gemma / TTS / STT)"},
    {"id": "ollama", "label": "Ollama (local)"},
    {"id": "mock", "label": "Mock (offline)"},
]

PRESET_MODELS = [
    "deepseek/deepseek-v4.1-flash-1214",
    "deepseek-flash",
    "deepseek/deepseek-chat",
    "openai/gpt-4o-mini",
    "google/gemini-2.0-flash-001",
    "anthropic/claude-3.5-haiku",
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "gemma-3-27b-it",
    "gemini-2.5-flash",
]


class PauseToggleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: Literal["global", "tenant", "exam"]
    paused: bool
    tenant_id: str | None = None
    exam_id: str | None = None


class LLMSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    parser_provider: str | None = None
    parser_model: str | None = None
    api_key: str | None = None
    clear_api_key: bool = False
    google_api_key: str | None = None
    clear_google_api_key: bool = False
    deepseek_api_key: str | None = None
    clear_deepseek_api_key: bool = False


class CreateTenantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1, max_length=120)
    name: str = Field(min_length=1, max_length=200)
    key_id: str | None = None
    secret: str | None = None
    webhook_url: str | None = None


class SetTenantWebhookRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    webhook_url: str | None = None


class SetTenantPauseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paused: bool


class SetTeacherPriorityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    priority: int = Field(ge=-1, le=10000)


class ConcurrencySettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_total_concurrency: int | None = Field(default=None, ge=1, le=2400)
    mode: Literal["strict_priority", "weighted"] | None = None


class SetExamBatchSizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: int | None = Field(default=None, ge=1, le=50)


def _mask_key(key: str | None) -> str | None:
    if not key:
        return None
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:6]}...{key[-4:]}"


class CreateTeacherRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    teacher_id: str | None = None
    tenant_id: str | None = None


class TeacherPreferencesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: int | None = Field(default=None, ge=1, le=50)
    provider: str | None = None
    model: str | None = None
    use_peak_time: bool | None = None
    enabled: bool | None = None


class UpdateExamSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    use_peak_time: bool | None = None
    batch_size: int | None = Field(default=None, ge=1, le=50)
    provider: str | None = None
    model: str | None = None


class ToggleExamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: Literal["enabled", "use_peak_time"] = "enabled"
    value: bool | None = None


class CreateExamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exam_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    tenant_id: str | None = None
    teacher_id: str | None = None
    enabled: bool | None = None
    use_peak_time: bool | None = None
    batch_size: int | None = Field(default=None, ge=1, le=50)
    provider: str | None = None
    model: str | None = None
    questions: list[QuestionSpec] = Field(min_length=1)


class UpdateExamModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)


class ShadowCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_provider: str = Field(min_length=1)
    test_model: str = Field(min_length=1)
    limit_per_question: int = Field(default=100, ge=1, le=1000)
    batch_size: int = Field(default=20, ge=1, le=50)


class ParseRubricRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_text: str = Field(min_length=1)


def create_admin_router(store, *, admin_token: str | None) -> APIRouter:
    router = APIRouter(prefix="/admin", tags=["admin"])

    @router.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    def admin_dashboard_ui() -> HTMLResponse:
        if not _DASHBOARD_PATH.exists():
            raise HTTPException(status_code=404, detail="dashboard not found")
        return HTMLResponse(_DASHBOARD_PATH.read_text(encoding="utf-8"))

    def _require_admin_token(request: Request) -> str:
        if admin_token is None:
            raise HTTPException(status_code=503, detail="admin disabled")
        supplied = request.headers.get("x-admin-token")
        if not supplied or not hmac.compare_digest(supplied, admin_token):
            raise HTTPException(status_code=401, detail="unauthorized")
        request.state.admin_actor = "admin"
        return "admin"

    def _require_admin_or_teacher(request: Request) -> dict[str, Any]:
        admin_hdr = request.headers.get("x-admin-token")
        if admin_hdr and admin_token is not None and hmac.compare_digest(admin_hdr, admin_token):
            request.state.admin_actor = "admin"
            return {
                "role": "admin",
                "actor": "admin",
                "teacher_id": None,
                "tenant_id": None,
                "name": "Admin",
            }
        teacher_hdr = request.headers.get("x-teacher-token")
        if teacher_hdr:
            teacher = find_teacher_by_token(store, teacher_hdr)
            if teacher is not None:
                request.state.admin_actor = f"teacher:{teacher['teacher_id']}"
                return {
                    "role": "teacher",
                    "actor": f"teacher:{teacher['teacher_id']}",
                    "teacher_id": teacher["teacher_id"],
                    "tenant_id": teacher["tenant_id"],
                    "name": teacher["name"],
                }
        if admin_token is None and not teacher_hdr:
            raise HTTPException(status_code=503, detail="admin disabled")
        raise HTTPException(status_code=401, detail="unauthorized")

    # ------------------------------------------------- exam box configurator ----
    @router.get("/exam-boxes")
    def list_exam_boxes_admin(
        tenant_id: str | None = Query(default=None),
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        boxes = store.list_exam_boxes(tenant_id=tenant_id)
        return {"exam_boxes": [b.model_dump(mode="json") for b in boxes]}

    @router.get("/exam-boxes/{tenant_id}/{exam_id}")
    def get_exam_box_admin(
        tenant_id: str,
        exam_id: str,
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        cfg = store.get_exam_box(tenant_id, exam_id)
        if cfg is None:
            raise HTTPException(status_code=404, detail="exam box not found")
        return cfg.model_dump(mode="json")

    @router.put("/exam-boxes/{tenant_id}/{exam_id}")
    def upsert_exam_box_admin(
        tenant_id: str,
        exam_id: str,
        payload: dict[str, Any],
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        existing = store.get_exam_box(tenant_id, exam_id)
        data = dict(payload)
        data.pop("tenant_id", None)
        data.pop("exam_id", None)
        data.pop("updated_at", None)
        data["tenant_id"] = tenant_id
        data["exam_id"] = exam_id
        try:
            cfg = ExamBoxConfig.model_validate(data)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        saved = store.upsert_exam_box(cfg)
        store.append_audit_entry(
            actor=actor,
            action="exam_box.upsert_admin",
            target_type="exam_box",
            target_id=f"{tenant_id}/{exam_id}",
            tenant_id=tenant_id,
            before=existing.model_dump(mode="json") if existing is not None else None,
            after=saved.model_dump(mode="json"),
        )
        return saved.model_dump(mode="json")

    @router.delete("/exam-boxes/{tenant_id}/{exam_id}")
    def delete_exam_box_admin(
        tenant_id: str,
        exam_id: str,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        existing = store.get_exam_box(tenant_id, exam_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="exam box not found")
        store.delete_exam_box(tenant_id, exam_id)
        store.append_audit_entry(
            actor=actor,
            action="exam_box.delete_admin",
            target_type="exam_box",
            target_id=f"{tenant_id}/{exam_id}",
            tenant_id=tenant_id,
            before=existing.model_dump(mode="json"),
            after=None,
        )
        return {"deleted": True, "tenant_id": tenant_id, "exam_id": exam_id}

    # ------------------------------------------------------- pause switches ----
    @router.get("/pause")
    def get_pause_state(
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        return {
            "global": store.is_global_paused(),
            "tenants": list(store.paused_tenants()) if hasattr(store, "paused_tenants") else [],
            "exam_boxes": [
                {"tenant_id": eb.tenant_id, "exam_id": eb.exam_id}
                for eb in store.list_exam_boxes()
                if eb.is_paused
            ],
        }

    @router.post("/pause")
    def toggle_pause(
        body: PauseToggleRequest,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        if body.scope == "global":
            before = {"paused": store.is_global_paused()}
            store.set_global_paused(body.paused)
            after = {"paused": body.paused}
            store.append_audit_entry(
                actor=actor,
                action="pause.toggle",
                target_type="global",
                target_id="global",
                tenant_id=None,
                before=before,
                after=after,
            )
            return {"scope": "global", "paused": body.paused}

        if body.scope == "tenant":
            if not body.tenant_id:
                raise HTTPException(status_code=400, detail="tenant_id required for tenant pause")
            t = store.get_tenant(body.tenant_id)
            if t is None:
                raise HTTPException(status_code=404, detail="tenant not found")
            before = {"paused": t.paused}
            store.set_tenant_paused(body.tenant_id, body.paused)
            after = {"paused": body.paused}
            store.append_audit_entry(
                actor=actor,
                action="pause.toggle",
                target_type="tenant",
                target_id=body.tenant_id,
                tenant_id=body.tenant_id,
                before=before,
                after=after,
            )
            return {"scope": "tenant", "tenant_id": body.tenant_id, "paused": body.paused}

        # scope == "exam"
        if not body.tenant_id or not body.exam_id:
            raise HTTPException(
                status_code=400,
                detail="tenant_id and exam_id required for exam pause",
            )
        existing = store.get_exam_box(body.tenant_id, body.exam_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="exam box not found")
        before = {"is_paused": existing.is_paused}
        updated = existing.model_copy(update={"is_paused": body.paused})
        store.upsert_exam_box(updated)
        after = {"is_paused": body.paused}
        store.append_audit_entry(
            actor=actor,
            action="pause.toggle",
            target_type="exam",
            target_id=f"{body.tenant_id}/{body.exam_id}",
            tenant_id=body.tenant_id,
            before=before,
            after=after,
        )
        return {
            "scope": "exam",
            "tenant_id": body.tenant_id,
            "exam_id": body.exam_id,
            "paused": body.paused,
        }

    # --------------------------------------------------------- queue health ----
    @router.get("/queue/health")
    def queue_health(
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        return store.queue_health_summary()

    # -------------------------------------------------- override monitoring ----
    @router.get("/overrides")
    def list_overrides_admin(
        tenant_id: str | None = Query(default=None),
        status: str | None = Query(default=None),
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        return {"overrides": store.list_overrides(tenant_id=tenant_id, status=status)}

    @router.post("/overrides/{override_id}/backfill")
    def trigger_override_backfill(
        override_id: int,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        rec = store.get_override(override_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="override not found")
        result = backfill_override(store, open_cache(store), override_id)
        payload = {
            "override_id": result.override_id,
            "cache_key": result.cache_key,
            "cache_updated": result.cache_updated,
            "backfill_status": result.backfill_status,
            "backfill_total": result.backfill_total,
        }
        store.append_audit_entry(
            actor=actor,
            action="override.backfill_triggered",
            target_type="override",
            target_id=str(override_id),
            tenant_id=rec.get("tenant_id"),
            after=payload,
        )
        return payload

    # -------------------------------------------------------- audit log ----
    @router.get("/audit")
    def list_audit_admin(
        tenant_id: str | None = Query(default=None),
        action: str | None = Query(default=None),
        target_type: str | None = Query(default=None),
        since: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
        after_id: int | None = Query(default=None),
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        entries = store.list_audit_entries(
            tenant_id=tenant_id,
            action=action,
            target_type=target_type,
            since=since,
            limit=limit,
            after_id=after_id,
        )
        next_after_id = entries[-1]["id"] if len(entries) == limit else None
        return {"entries": entries, "next_after_id": next_after_id}

    # ----------------------------------------------------- provider health ----
    @router.get("/providers/health")
    def providers_health(
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        return {"providers": store.get_provider_health()}

    # ------------------------------------------------------- dead letter ----
    @router.get("/dead-letter")
    def list_dead_letter_admin(
        tenant_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        items = store.list_dead_letter(tenant_id=tenant_id, limit=limit)
        return {"items": items, "count": store.get_dead_letter_count()}

    # ------------------------------------------------------ result links ----
    @router.get("/result-links")
    def list_result_links_admin(
        tenant_id: str | None = Query(default=None),
        submission_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        tokens = store.list_student_result_tokens(
            tenant_id=tenant_id,
            submission_id=submission_id,
            limit=limit,
        )
        return {"tokens": tokens}

    # ------------------------------------------------------- llm settings ----
    @router.get("/llm-settings")
    def get_llm_settings_admin(
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        get_st = store.get_system_state if hasattr(store, "get_system_state") else (lambda _k: None)
        provider = get_st("default_provider") or "openrouter"
        model = get_st("default_model") or "deepseek/deepseek-v4.1-flash-1214"
        parser_provider = get_st("parser_provider") or provider
        parser_model = get_st("parser_model") or model
        saved_key = decrypt_secret(get_st("openrouter_api_key") or "")
        saved_google_key = decrypt_secret(get_st("google_ai_studio_api_key") or "")
        saved_deepseek_key = decrypt_secret(get_st("deepseek_api_key") or "")
        return {
            "provider": provider,
            "model": model,
            "parser_provider": parser_provider,
            "parser_model": parser_model,
            "has_api_key": bool(saved_key),
            "api_key_masked": _mask_key(saved_key),
            "has_google_api_key": bool(saved_google_key),
            "google_api_key_masked": _mask_key(saved_google_key),
            "has_deepseek_api_key": bool(saved_deepseek_key),
            "deepseek_api_key_masked": _mask_key(saved_deepseek_key),
            "preset_providers": PRESET_PROVIDERS,
            "preset_models": PRESET_MODELS,
        }

    @router.put("/llm-settings")
    def update_llm_settings_admin(
        body: LLMSettingsRequest,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        provider = body.provider.strip()
        model = body.model.strip()
        if not provider or not model:
            raise HTTPException(status_code=400, detail="provider and model must be non-empty")
        if not hasattr(store, "set_system_state"):
            raise HTTPException(status_code=501, detail="store does not support dynamic llm settings")

        get_st = store.get_system_state if hasattr(store, "get_system_state") else (lambda _k: None)
        parser_provider = (body.parser_provider or "").strip() or provider
        parser_model = (body.parser_model or "").strip() or model

        before = {
            "provider": get_st("default_provider"),
            "model": get_st("default_model"),
            "parser_provider": get_st("parser_provider"),
            "parser_model": get_st("parser_model"),
            "has_api_key": bool(get_st("openrouter_api_key")),
            "has_google_api_key": bool(get_st("google_ai_studio_api_key")),
            "has_deepseek_api_key": bool(get_st("deepseek_api_key")),
        }
        store.set_system_state("default_provider", provider)
        store.set_system_state("default_model", model)
        store.set_system_state("parser_provider", parser_provider)
        store.set_system_state("parser_model", parser_model)
        if body.clear_api_key:
            store.set_system_state("openrouter_api_key", "")
        elif body.api_key and body.api_key.strip():
            store.set_system_state("openrouter_api_key", encrypt_secret(body.api_key.strip()))
        if body.clear_google_api_key:
            store.set_system_state("google_ai_studio_api_key", "")
        elif body.google_api_key and body.google_api_key.strip():
            store.set_system_state("google_ai_studio_api_key", encrypt_secret(body.google_api_key.strip()))
        if body.clear_deepseek_api_key:
            store.set_system_state("deepseek_api_key", "")
        elif body.deepseek_api_key and body.deepseek_api_key.strip():
            store.set_system_state("deepseek_api_key", encrypt_secret(body.deepseek_api_key.strip()))

        saved_key = decrypt_secret(get_st("openrouter_api_key") or "")
        saved_google_key = decrypt_secret(get_st("google_ai_studio_api_key") or "")
        saved_deepseek_key = decrypt_secret(get_st("deepseek_api_key") or "")
        after = {
            "provider": provider,
            "model": model,
            "parser_provider": parser_provider,
            "parser_model": parser_model,
            "has_api_key": bool(saved_key),
            "api_key_masked": _mask_key(saved_key),
            "has_google_api_key": bool(saved_google_key),
            "google_api_key_masked": _mask_key(saved_google_key),
            "has_deepseek_api_key": bool(saved_deepseek_key),
            "deepseek_api_key_masked": _mask_key(saved_deepseek_key),
        }
        store.append_audit_entry(
            actor=actor,
            action="llm_settings.update",
            target_type="global",
            target_id="llm_settings",
            tenant_id=None,
            before=before,
            after={k: v for k, v in after.items() if not k.endswith("_masked")},
        )
        return after

    # ------------------------------------------------------- token stats ----
    @router.get("/token-stats")
    def get_all_exam_token_stats_admin(
        tenant_id: str | None = Query(default=None),
        exam_id: str | None = Query(default=None),
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        from datetime import datetime, timezone
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        boxes = store.list_exam_boxes(tenant_id=tenant_id)
        box_map = {(b.tenant_id, b.exam_id): b for b in boxes if exam_id is None or b.exam_id == exam_id}

        raw_stats = (
            store.list_exam_token_stats(tenant_id=tenant_id, exam_id=exam_id)
            if hasattr(store, "list_exam_token_stats")
            else []
        )
        stats_map = {(r["tenant_id"], r["exam_id"]): r for r in raw_stats}

        all_keys = sorted(set(box_map.keys()) | set(stats_map.keys()))
        exams: list[dict[str, Any]] = []
        totals = {
            "tokens_used": 0,
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "fresh_input_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cache_hit_ratio": 0.0,
        }
        default_provider = (
            store.get_system_state("default_provider")
            if hasattr(store, "get_system_state")
            else None
        ) or "openrouter"
        default_model = (
            store.get_system_state("default_model")
            if hasattr(store, "get_system_state")
            else None
        ) or "deepseek/deepseek-v4.1-flash-1214"

        for t_id, e_id in all_keys:
            eb = box_map.get((t_id, e_id))
            st = stats_map.get((t_id, e_id), {})
            tok = int(st.get("tokens_used", 0))
            pt = int(st.get("prompt_tokens", 0))
            ct = int(st.get("cached_prompt_tokens", 0))
            ft = int(st.get("fresh_input_tokens", max(0, pt - ct)))
            ot = int(st.get("completion_tokens", 0))
            rt = int(st.get("reasoning_tokens", 0))
            used_today = store.get_exam_token_usage(t_id, e_id, today) if hasattr(store, "get_exam_token_usage") else 0
            totals["tokens_used"] += tok
            totals["prompt_tokens"] += pt
            totals["cached_prompt_tokens"] += ct
            totals["fresh_input_tokens"] += ft
            totals["completion_tokens"] += ot
            totals["reasoning_tokens"] += rt
            exams.append({
                "tenant_id": t_id,
                "exam_id": e_id,
                "provider_primary": eb.provider_primary if eb is not None else default_provider,
                "model_slug": eb.model_slug if eb is not None else default_model,
                "has_override": eb is not None,
                "daily_token_budget": eb.daily_token_budget if eb is not None else 0,
                "is_paused": eb.is_paused if eb is not None else False,
                "used_today": used_today,
                "tokens_used": tok,
                "prompt_tokens": pt,
                "cached_prompt_tokens": ct,
                "fresh_input_tokens": ft,
                "completion_tokens": ot,
                "reasoning_tokens": rt,
                "cache_hit_ratio": round(ct / pt, 4) if pt > 0 else 0.0,
                "days": st.get("days", []),
            })
        if totals["prompt_tokens"] > 0:
            totals["cache_hit_ratio"] = round(
                totals["cached_prompt_tokens"] / totals["prompt_tokens"], 4
            )
        return {"today": today, "totals": totals, "exams": exams}

    # ------------------------------------------------------- token usage ----
    @router.get("/exam-boxes/{tenant_id}/{exam_id}/token-usage")
    def get_exam_token_usage_admin(
        tenant_id: str,
        exam_id: str,
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        from datetime import datetime, timezone
        eb = store.get_exam_box(tenant_id, exam_id)
        if eb is None:
            raise HTTPException(status_code=404, detail="exam box not found")
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        used = store.get_exam_token_usage(tenant_id, exam_id, today)
        breakdown = (
            store.get_exam_token_breakdown(tenant_id, exam_id)
            if hasattr(store, "get_exam_token_breakdown")
            else {
                "tokens_used": used,
                "prompt_tokens": 0,
                "cached_prompt_tokens": 0,
                "fresh_input_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "cache_hit_ratio": 0.0,
            }
        )
        return {
            "tenant_id": tenant_id,
            "exam_id": exam_id,
            "today": today,
            "used_today": used,
            "daily_token_budget": eb.daily_token_budget,
            **breakdown,
        }

    @router.post("/exam-boxes/{tenant_id}/{exam_id}/token-usage/reset")
    def reset_exam_token_usage_admin(
        tenant_id: str,
        exam_id: str,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        from datetime import datetime, timezone
        eb = store.get_exam_box(tenant_id, exam_id)
        if eb is None:
            raise HTTPException(status_code=404, detail="exam box not found")
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        before = store.get_exam_token_usage(tenant_id, exam_id, today)
        if hasattr(store, "reset_exam_token_usage"):
            store.reset_exam_token_usage(tenant_id, exam_id, today)
        else:
            store.add_exam_token_usage(tenant_id, exam_id, today, -before)
        after = {"today": today, "used_today": 0}
        store.append_audit_entry(
            actor=actor,
            action="token_usage.reset",
            target_type="exam_box",
            target_id=f"{tenant_id}/{exam_id}",
            tenant_id=tenant_id,
            before={"today": today, "used_today": before},
            after=after,
        )
        return {
            "tenant_id": tenant_id,
            "exam_id": exam_id,
            "today": today,
            "used_today": 0,
            "daily_token_budget": eb.daily_token_budget,
        }

    # ------------------------------------------------------- auth identity ----
    @router.get("/auth/me")
    def auth_me(principal: dict[str, Any] = Depends(_require_admin_or_teacher)) -> dict[str, Any]:
        return principal

    # ------------------------------------------------------------ teachers ----
    @router.get("/teachers")
    def list_teachers_admin(
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        return {"teachers": list_teachers(store)}

    @router.post("/teachers")
    def create_teacher_admin(
        body: CreateTeacherRequest,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        try:
            teacher, token = create_teacher(
                store,
                name=body.name,
                teacher_id=body.teacher_id,
                tenant_id=body.tenant_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        tenant_credentials = None
        if hasattr(store, "create_tenant") and hasattr(store, "get_tenant"):
            if store.get_tenant(teacher["tenant_id"]) is None:
                key_id = f"key_{teacher['teacher_id']}"
                secret = secrets.token_hex(32)
                store.create_tenant(
                    tenant_id=teacher["tenant_id"],
                    name=teacher["name"],
                    key_id=key_id,
                    secret=secret,
                )
                tenant_credentials = {
                    "tenant_id": teacher["tenant_id"],
                    "key_id": key_id,
                    "secret": secret,
                }
        store.append_audit_entry(
            actor=actor,
            action="teacher.create",
            target_type="teacher",
            target_id=teacher["teacher_id"],
            tenant_id=teacher["tenant_id"],
            after=teacher,
        )
        resp: dict[str, Any] = {"teacher": teacher, "token": token}
        if tenant_credentials is not None:
            resp["tenant_credentials"] = tenant_credentials
        return resp

    @router.post("/teachers/{teacher_id}/rotate-token")
    def rotate_teacher_token_admin(
        teacher_id: str,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        res = rotate_teacher_token(store, teacher_id)
        if res is None:
            raise HTTPException(status_code=404, detail="teacher not found")
        teacher, token = res
        store.append_audit_entry(
            actor=actor,
            action="teacher.rotate_token",
            target_type="teacher",
            target_id=teacher_id,
            tenant_id=teacher["tenant_id"],
        )
        return {"teacher": teacher, "token": token}

    @router.delete("/teachers/{teacher_id}")
    def delete_teacher_admin(
        teacher_id: str,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        existing = get_teacher(store, teacher_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="teacher not found")
        delete_teacher(store, teacher_id)
        store.append_audit_entry(
            actor=actor,
            action="teacher.delete",
            target_type="teacher",
            target_id=teacher_id,
            tenant_id=existing["tenant_id"],
            before=existing,
        )
        return {"deleted": True, "teacher_id": teacher_id}

    # ------------------------------------------------- structured exams ------
    @router.get("/exams")
    def list_exams_route(
        teacher_id: str | None = Query(default=None),
        tenant_id: str | None = Query(default=None),
        principal: dict[str, Any] = Depends(_require_admin_or_teacher),
    ) -> dict[str, Any]:
        if principal["role"] == "teacher":
            exams = list_exam_definitions(store, teacher_id=principal["teacher_id"])
        else:
            exams = list_exam_definitions(store, teacher_id=teacher_id, tenant_id=tenant_id)
        return {"exams": exams}

    @router.post("/exams")
    def create_exam_route(
        body: CreateExamRequest,
        principal: dict[str, Any] = Depends(_require_admin_or_teacher),
    ) -> dict[str, Any]:
        if principal["role"] == "teacher":
            assigned_teacher = principal["teacher_id"]
            assigned_tenant = principal["tenant_id"]
        else:
            assigned_teacher = body.teacher_id
            if assigned_teacher:
                t = get_teacher(store, assigned_teacher)
                if t is None:
                    raise HTTPException(status_code=404, detail="teacher not found")
                assigned_tenant = body.tenant_id or t["tenant_id"]
            else:
                assigned_tenant = body.tenant_id or "default"

        # Inherit default settings from the assigned teacher's preferences when omitted.
        t_prefs = get_teacher_preferences(store, assigned_teacher) if assigned_teacher else None

        # Only admins may assign a custom per-exam provider/model.
        if principal["role"] == "admin":
            exam_provider = (body.provider or "").strip() or (t_prefs.get("provider") if t_prefs else None)
            exam_model = (body.model or "").strip() or (t_prefs.get("model") if t_prefs else None)
        else:
            exam_provider = t_prefs.get("provider") if t_prefs else None
            exam_model = t_prefs.get("model") if t_prefs else None

        exam_enabled = (
            body.enabled
            if body.enabled is not None
            else (bool(t_prefs.get("enabled", True)) if t_prefs else True)
        )
        exam_batch_size = (
            body.batch_size
            if body.batch_size is not None
            else (t_prefs.get("batch_size") if t_prefs else None)
        )
        exam_use_peak = body.use_peak_time  # None inherits teacher preference dynamically

        exam = ExamDefinition(
            exam_id=body.exam_id.strip(),
            title=body.title.strip(),
            tenant_id=assigned_tenant,
            teacher_id=assigned_teacher,
            created_by_role=principal["role"],
            enabled=exam_enabled,
            use_peak_time=exam_use_peak,
            batch_size=exam_batch_size,
            provider=exam_provider,
            model=exam_model,
            questions=body.questions,
        )
        saved = save_exam_definition(store, exam)
        synced_qids = sync_exam_to_questions(store, exam)

        # Ensure an ExamBoxConfig exists; let admins override provider/model per exam.
        existing_eb = store.get_exam_box(assigned_tenant, exam.exam_id)
        if existing_eb is None or (principal["role"] == "admin" and (exam_provider or exam_model)):
            default_provider = (
                store.get_system_state("default_provider")
                if hasattr(store, "get_system_state")
                else None
            ) or "openrouter"
            default_model = (
                store.get_system_state("default_model")
                if hasattr(store, "get_system_state")
                else None
            ) or "deepseek/deepseek-v4.1-flash-1214"
            base_provider = existing_eb.provider_primary if existing_eb is not None else default_provider
            base_model = existing_eb.model_slug if existing_eb is not None else default_model
            updated_eb = (
                existing_eb.model_copy(update={
                    "provider_primary": exam_provider or base_provider,
                    "model_slug": exam_model or base_model,
                })
                if existing_eb is not None
                else ExamBoxConfig(
                    tenant_id=assigned_tenant,
                    exam_id=exam.exam_id,
                    provider_primary=exam_provider or base_provider,
                    model_slug=exam_model or base_model,
                )
            )
            store.upsert_exam_box(updated_eb)

        store.append_audit_entry(
            actor=principal["actor"],
            action="exam.upsert",
            target_type="exam",
            target_id=f"{assigned_tenant}/{exam.exam_id}",
            tenant_id=assigned_tenant,
            after={
                "title": saved["title"],
                "teacher_id": assigned_teacher,
                "counts": saved["counts"],
                "synced_question_ids": synced_qids,
            },
        )
        return {**saved, "synced_question_ids": synced_qids}

    @router.delete("/exams/{tenant_id}/{exam_id}")
    def delete_exam_route(
        tenant_id: str,
        exam_id: str,
        principal: dict[str, Any] = Depends(_require_admin_or_teacher),
    ) -> dict[str, Any]:
        existing = get_exam_definition(store, tenant_id, exam_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="exam not found")
        if principal["role"] == "teacher" and existing.teacher_id != principal["teacher_id"]:
            raise HTTPException(status_code=403, detail="cannot delete another teacher's exam")
        delete_exam_definition(store, tenant_id, exam_id)
        store.append_audit_entry(
            actor=principal["actor"],
            action="exam.delete",
            target_type="exam",
            target_id=f"{tenant_id}/{exam_id}",
            tenant_id=tenant_id,
            before=existing.summary(),
        )
        return {"deleted": True, "tenant_id": tenant_id, "exam_id": exam_id}

    @router.post("/exams/parse-rubric")
    def parse_rubric_route(
        body: ParseRubricRequest,
        _principal: dict[str, Any] = Depends(_require_admin_or_teacher),
    ) -> dict[str, Any]:
        client = None
        try:
            from dataclasses import replace
            settings = Settings.from_env()
            get_st = store.get_system_state if hasattr(store, "get_system_state") else (lambda _k: None)
            saved_key = decrypt_secret(get_st("openrouter_api_key") or "")
            if saved_key:
                settings = replace(settings, openrouter_key=saved_key)
            saved_google_key = decrypt_secret(get_st("google_ai_studio_api_key") or "")
            if saved_google_key:
                settings = replace(settings, google_ai_studio_key=saved_google_key)
            saved_deepseek_key = decrypt_secret(get_st("deepseek_api_key") or "")
            if saved_deepseek_key:
                settings = replace(settings, deepseek_api_key=saved_deepseek_key)
            provider = get_st("parser_provider") or get_st("default_provider") or settings.provider
            model = get_st("parser_model") or get_st("default_model") or settings.model
            has_key = (
                provider == "ollama"
                or (provider in ("google_ai_studio", "google", "gemini") and settings.google_ai_studio_key)
                or (provider in ("deepseek_direct", "deepseek") and settings.deepseek_api_key)
                or (provider not in ("google_ai_studio", "google", "gemini", "deepseek_direct", "deepseek") and settings.openrouter_key)
            )
            if provider != "mock" and has_key:
                client = build_client(settings, provider=provider, model=model)
        except Exception:
            client = None
        return parse_rubric_message(body.raw_text, client=client)

    @router.put("/exams/{tenant_id}/{exam_id}/model")
    def update_exam_model_route(
        tenant_id: str,
        exam_id: str,
        body: UpdateExamModelRequest,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        existing = get_exam_definition(store, tenant_id, exam_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="exam not found")
        new_provider = body.provider.strip()
        new_model = body.model.strip()
        before = {"provider": existing.provider, "model": existing.model}
        updated_exam = existing.model_copy(update={"provider": new_provider, "model": new_model})
        saved = save_exam_definition(store, updated_exam)

        existing_eb = store.get_exam_box(tenant_id, exam_id)
        updated_eb = (
            existing_eb.model_copy(update={"provider_primary": new_provider, "model_slug": new_model})
            if existing_eb is not None
            else ExamBoxConfig(
                tenant_id=tenant_id,
                exam_id=exam_id,
                provider_primary=new_provider,
                model_slug=new_model,
            )
        )
        store.upsert_exam_box(updated_eb)
        store.append_audit_entry(
            actor=actor,
            action="exam.model.update",
            target_type="exam",
            target_id=f"{tenant_id}/{exam_id}",
            tenant_id=tenant_id,
            before=before,
            after={"provider": new_provider, "model": new_model},
        )
        return {
            "tenant_id": tenant_id,
            "exam_id": exam_id,
            "provider": new_provider,
            "model": new_model,
            "exam": saved,
        }

    @router.put("/exams/{tenant_id}/{exam_id}/batch-size")
    def update_exam_batch_size_route(
        tenant_id: str,
        exam_id: str,
        body: SetExamBatchSizeRequest,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        existing = get_exam_definition(store, tenant_id, exam_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="exam not found")
        before = {"batch_size": existing.batch_size}
        try:
            saved = set_exam_batch_size(store, tenant_id, exam_id, body.batch_size)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        store.append_audit_entry(
            actor=actor,
            action="exam.batch_size.update",
            target_type="exam",
            target_id=f"{tenant_id}/{exam_id}",
            tenant_id=tenant_id,
            before=before,
            after={"batch_size": body.batch_size},
        )
        return {
            "tenant_id": tenant_id,
            "exam_id": exam_id,
            "batch_size": body.batch_size,
            "exam": saved,
        }

    @router.get("/batches/flagged")
    def list_flagged_batches_route(
        limit: int = Query(default=100, ge=1, le=500),
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        import json as _json
        raw = (
            store.get_system_state("incomplete_batches_log")
            if hasattr(store, "get_system_state")
            else None
        )
        items: list[dict[str, Any]] = []
        if raw:
            try:
                parsed = _json.loads(raw)
                if isinstance(parsed, list):
                    items = parsed[-limit:]
            except Exception:
                items = []
        return {"flagged_batches": items, "count": len(items)}

    @router.post("/batches/flagged/clear")
    def clear_flagged_batches_route(
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        if hasattr(store, "set_system_state"):
            store.set_system_state("incomplete_batches_log", "[]")
        store.append_audit_entry(
            actor=actor,
            action="batches.flagged.clear",
            target_type="system",
            target_id="incomplete_batches_log",
            tenant_id=None,
            after={"cleared": True},
        )
        return {"cleared": True}

    @router.get("/teachers/{teacher_id}/preferences")
    def get_teacher_preferences_route(
        teacher_id: str,
        principal: dict[str, Any] = Depends(_require_admin_or_teacher),
    ) -> dict[str, Any]:
        if principal["role"] == "teacher" and principal["teacher_id"] != teacher_id:
            raise HTTPException(status_code=403, detail="cannot read another teacher's preferences")
        prefs = get_teacher_preferences(store, teacher_id)
        if prefs is None:
            raise HTTPException(status_code=404, detail="teacher not found")
        return {"teacher_id": teacher_id, "preferences": prefs}

    @router.put("/teachers/{teacher_id}/preferences")
    def update_teacher_preferences_route(
        teacher_id: str,
        body: TeacherPreferencesRequest,
        principal: dict[str, Any] = Depends(_require_admin_or_teacher),
    ) -> dict[str, Any]:
        if principal["role"] == "teacher" and principal["teacher_id"] != teacher_id:
            raise HTTPException(status_code=403, detail="cannot update another teacher's preferences")
        updates = body.model_dump(exclude_unset=True)
        if principal["role"] != "admin":
            updates.pop("provider", None)
            updates.pop("model", None)
        before = get_teacher_preferences(store, teacher_id)
        if before is None:
            raise HTTPException(status_code=404, detail="teacher not found")
        try:
            updated = set_teacher_preferences(store, teacher_id, updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        store.append_audit_entry(
            actor=principal["actor"],
            action="teacher.preferences.update",
            target_type="teacher",
            target_id=teacher_id,
            tenant_id=updated["tenant_id"] if updated else None,
            before=before,
            after=updated["preferences"] if updated else None,
        )
        return {"teacher_id": teacher_id, "preferences": updated["preferences"], "teacher": updated}

    @router.put("/exams/{tenant_id}/{exam_id}/settings")
    def update_exam_settings_route(
        tenant_id: str,
        exam_id: str,
        body: UpdateExamSettingsRequest,
        principal: dict[str, Any] = Depends(_require_admin_or_teacher),
    ) -> dict[str, Any]:
        existing = get_exam_definition(store, tenant_id, exam_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="exam not found")
        if principal["role"] == "teacher" and existing.teacher_id != principal["teacher_id"]:
            raise HTTPException(status_code=403, detail="cannot update another teacher's exam")
        updates = body.model_dump(exclude_unset=True)
        if principal["role"] != "admin":
            updates.pop("provider", None)
            updates.pop("model", None)
        before = resolve_exam_effective_settings(store, existing)
        try:
            saved = set_exam_settings(store, tenant_id, exam_id, updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        updated_def = get_exam_definition(store, tenant_id, exam_id)
        effective = resolve_exam_effective_settings(store, updated_def) if updated_def else {}
        store.append_audit_entry(
            actor=principal["actor"],
            action="exam.settings.update",
            target_type="exam",
            target_id=f"{tenant_id}/{exam_id}",
            tenant_id=tenant_id,
            before=before,
            after=updates,
        )
        return {
            "tenant_id": tenant_id,
            "exam_id": exam_id,
            "effective": effective,
            "exam": saved,
        }

    @router.post("/exams/{tenant_id}/{exam_id}/toggle")
    def toggle_exam_route(
        tenant_id: str,
        exam_id: str,
        body: ToggleExamRequest,
        principal: dict[str, Any] = Depends(_require_admin_or_teacher),
    ) -> dict[str, Any]:
        existing = get_exam_definition(store, tenant_id, exam_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="exam not found")
        if principal["role"] == "teacher" and existing.teacher_id != principal["teacher_id"]:
            raise HTTPException(status_code=403, detail="cannot toggle another teacher's exam")
        if body.field == "enabled":
            new_val = (not existing.enabled) if body.value is None else bool(body.value)
        else:
            current_eff = resolve_exam_effective_settings(store, existing)["use_peak_time"]
            new_val = (not current_eff) if body.value is None else bool(body.value)
        saved = set_exam_settings(store, tenant_id, exam_id, {body.field: new_val})
        store.append_audit_entry(
            actor=principal["actor"],
            action=f"exam.toggle.{body.field}",
            target_type="exam",
            target_id=f"{tenant_id}/{exam_id}",
            tenant_id=tenant_id,
            after={body.field: new_val},
        )
        return {
            "tenant_id": tenant_id,
            "exam_id": exam_id,
            "field": body.field,
            "value": new_val,
            "exam": saved,
        }

    @router.get("/peak-status")
    def get_peak_status_route(
        _principal: dict[str, Any] = Depends(_require_admin_or_teacher),
    ) -> dict[str, Any]:
        from ..peak import peak_status
        return peak_status()

    @router.post("/exams/{tenant_id}/{exam_id}/shadow-compare")
    def run_shadow_compare_route(
        tenant_id: str,
        exam_id: str,
        body: ShadowCompareRequest,
        actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        from dataclasses import replace

        test_provider = body.test_provider.strip()
        test_model = body.test_model.strip()
        if test_provider == "mock":
            from ..llm import MockClient
            test_client = MockClient()
        else:
            settings = Settings.from_env()
            get_st = store.get_system_state if hasattr(store, "get_system_state") else (lambda _k: None)
            saved_key = decrypt_secret(get_st("openrouter_api_key") or "")
            if saved_key:
                settings = replace(settings, openrouter_key=saved_key)
            saved_google_key = decrypt_secret(get_st("google_ai_studio_api_key") or "")
            if saved_google_key:
                settings = replace(settings, google_ai_studio_key=saved_google_key)
            saved_deepseek_key = decrypt_secret(get_st("deepseek_api_key") or "")
            if saved_deepseek_key:
                settings = replace(settings, deepseek_api_key=saved_deepseek_key)
            test_client = build_client(settings, provider=test_provider, model=test_model)

        try:
            report = run_shadow_compare(
                store,
                tenant_id,
                exam_id,
                test_provider=test_provider,
                test_model=test_model,
                test_client=test_client,
                limit_per_question=body.limit_per_question,
                batch_size=body.batch_size,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        store.append_audit_entry(
            actor=actor,
            action="exam.shadow_compare",
            target_type="exam",
            target_id=f"{tenant_id}/{exam_id}",
            tenant_id=tenant_id,
            after={
                "test_provider": test_provider,
                "test_model": test_model,
                "total_compared": report["total_compared"],
                "exact_match_pct": report["exact_match_pct"],
                "mean_abs_error": report["mean_abs_error"],
            },
        )
        return report

    @router.get("/exams/{tenant_id}/{exam_id}/shadow-compare")
    def get_shadow_compare_route(
        tenant_id: str,
        exam_id: str,
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        report = get_shadow_compare_report(store, tenant_id, exam_id)
        if report is None:
            raise HTTPException(status_code=404, detail="no shadow comparison report found")
        return report

    # ---- Tenants & Webhooks (admin-only) ----

    def _tenant_public_dict(t) -> dict[str, Any]:
        webhook_url = store.get_tenant_webhook(t.tenant_id) if hasattr(store, "get_tenant_webhook") else None
        return {
            "tenant_id": t.tenant_id,
            "name": t.name,
            "key_id": t.key_id,
            "paused": bool(getattr(t, "paused", False)),
            "webhook_url": webhook_url,
            "rate_per_s": getattr(t, "rate_per_s", None),
            "burst": getattr(t, "burst", None),
        }

    @router.get("/tenants")
    def list_tenants_route(_actor: str = Depends(_require_admin_token)) -> dict[str, Any]:
        tenants = store.list_tenants() if hasattr(store, "list_tenants") else []
        return {"tenants": [_tenant_public_dict(t) for t in tenants]}

    @router.post("/tenants")
    def create_tenant_route(
        payload: CreateTenantRequest,
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        import secrets as _secrets
        tid = payload.tenant_id.strip()
        if store.get_tenant(tid) is not None:
            raise HTTPException(status_code=409, detail="tenant already exists")
        key_id = (payload.key_id or f"key_{_secrets.token_hex(8)}").strip()
        secret = (payload.secret or _secrets.token_hex(32)).strip()
        t = store.create_tenant(tid, payload.name.strip(), key_id, secret)
        if payload.webhook_url and hasattr(store, "set_tenant_webhook"):
            store.set_tenant_webhook(tid, payload.webhook_url.strip())
        store.append_audit_entry(
            actor=_actor,
            action="tenant.create",
            target_type="tenant",
            target_id=tid,
            tenant_id=tid,
            after={"name": t.name, "key_id": t.key_id, "webhook_url": payload.webhook_url},
        )
        out = _tenant_public_dict(t)
        out["secret"] = secret
        return out

    @router.put("/tenants/{tenant_id}/webhook")
    def set_tenant_webhook_route(
        tenant_id: str,
        payload: SetTenantWebhookRequest,
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        t = store.get_tenant(tenant_id)
        if t is None:
            raise HTTPException(status_code=404, detail="tenant not found")
        url = (payload.webhook_url or "").strip() or None
        if hasattr(store, "set_tenant_webhook"):
            store.set_tenant_webhook(tenant_id, url)
        store.append_audit_entry(
            actor=_actor,
            action="tenant.webhook",
            target_type="tenant",
            target_id=tenant_id,
            tenant_id=tenant_id,
            after={"webhook_url": url},
        )
        return _tenant_public_dict(t)

    @router.post("/tenants/{tenant_id}/pause")
    def set_tenant_pause_route(
        tenant_id: str,
        payload: SetTenantPauseRequest,
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        t = store.get_tenant(tenant_id)
        if t is None:
            raise HTTPException(status_code=404, detail="tenant not found")
        store.set_tenant_paused(tenant_id, bool(payload.paused))
        store.append_audit_entry(
            actor=_actor,
            action="tenant.pause",
            target_type="tenant",
            target_id=tenant_id,
            tenant_id=tenant_id,
            after={"paused": bool(payload.paused)},
        )
        return _tenant_public_dict(store.get_tenant(tenant_id))

    @router.post("/tenants/{tenant_id}/rotate-secret")
    def rotate_tenant_secret_route(
        tenant_id: str,
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        import secrets as _secrets
        t = store.get_tenant(tenant_id)
        if t is None:
            raise HTTPException(status_code=404, detail="tenant not found")
        new_secret = _secrets.token_hex(32)
        store.rotate_tenant_secret(tenant_id, new_secret)
        store.append_audit_entry(
            actor=_actor,
            action="tenant.rotate_secret",
            target_type="tenant",
            target_id=tenant_id,
            tenant_id=tenant_id,
            after={"rotated": True},
        )
        out = _tenant_public_dict(t)
        out["secret"] = new_secret
        return out

    # ---- Concurrency Cap (max 2400) & Teacher Priority Split (admin-only) ----

    @router.put("/teachers/{teacher_id}/priority")
    def set_teacher_priority_route(
        teacher_id: str,
        payload: SetTeacherPriorityRequest,
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        from ..teachers import set_teacher_priority
        try:
            updated = set_teacher_priority(store, teacher_id, payload.priority)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail="teacher not found")
        store.append_audit_entry(
            actor=_actor,
            action="teacher.priority",
            target_type="teacher",
            target_id=teacher_id,
            tenant_id=updated["tenant_id"],
            after={"priority": updated["priority"]},
        )
        return {"teacher": updated}

    @router.get("/concurrency")
    def get_concurrency_route(_actor: str = Depends(_require_admin_token)) -> dict[str, Any]:
        from ..concurrency import compute_live_allocation_plan
        return compute_live_allocation_plan(store)

    @router.put("/concurrency")
    def update_concurrency_route(
        payload: ConcurrencySettingsRequest,
        _actor: str = Depends(_require_admin_token),
    ) -> dict[str, Any]:
        from ..concurrency import compute_live_allocation_plan, set_concurrency_settings
        try:
            cfg = set_concurrency_settings(
                store,
                max_total_concurrency=payload.max_total_concurrency,
                mode=payload.mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        store.append_audit_entry(
            actor=_actor,
            action="concurrency.update",
            target_type="system",
            target_id="concurrency_settings",
            after=cfg,
        )
        return compute_live_allocation_plan(store)

    return router
