"""Task 6A -- Admin API router.

All routes live under ``/admin`` and are guarded by ``_require_admin_token``.
If ``admin_token`` is None (``GAPI_ADMIN_TOKEN`` unset), every request returns
503 ``{"detail": "admin disabled"}``. Missing or mismatched ``X-Admin-Token``
returns 401 ``{"detail": "unauthorized"}``.

MFA/VPN enforcement belongs at the deployment/network layer, not in code.
"""

from __future__ import annotations

import hmac
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict

from ..exam_box import ExamBoxConfig
from ..overrides import backfill_override
from ..store import open_cache


class PauseToggleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: Literal["global", "tenant", "exam"]
    paused: bool
    tenant_id: str | None = None
    exam_id: str | None = None


def create_admin_router(store, *, admin_token: str | None) -> APIRouter:
    router = APIRouter(prefix="/admin", tags=["admin"])

    def _require_admin_token(request: Request) -> str:
        if admin_token is None:
            raise HTTPException(status_code=503, detail="admin disabled")
        supplied = request.headers.get("x-admin-token")
        if not supplied or not hmac.compare_digest(supplied, admin_token):
            raise HTTPException(status_code=401, detail="unauthorized")
        request.state.admin_actor = "admin"
        return "admin"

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
        return {
            "tenant_id": tenant_id,
            "exam_id": exam_id,
            "today": today,
            "used_today": used,
            "daily_token_budget": eb.daily_token_budget,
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

    return router
