"""Exam Box configuration layer (GAPISP v2.0 Task 3).

Every customizable knob (provider, model, failover, batch size, rate limits,
prefix caching, calibration cap, polarity, normalization, cache scope, budget,
pause switch, and injection keywords) lives inside an isolated ``ExamBoxConfig``
keyed by ``(tenant_id, exam_id)``.

Resolution precedence:
    exam box override  ->  tenant default  ->  global default

Every resolution returns both the effective ``ExamBoxConfig`` and a
``source_map`` dict mapping each field name to ``"exam"``, ``"tenant"``,
``"global"``, or ``"default"`` (Pydantic field default when no layer set it)
so audit lineage records where every value came from.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("gapi.exam_box")

DEFAULT_EXAM_BOX_DIR = Path(__file__).resolve().parents[1] / "config" / "exam_boxes"

CacheScope = Literal["tenant_isolated", "global_exam"]
SubjectMode = Literal["general", "math_science", "essay"]
ItemPolarity = Literal["add", "deduct", "mixed"]
ConfigLayer = Literal["exam", "tenant", "global", "default"]


class ExamBoxConfig(BaseModel):
    """Per-exam-box configuration model (GAPISP v2.0 Section 4)."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    exam_id: str = Field(min_length=1)
    tenant_id: str = Field(default="default", min_length=1)
    provider_primary: str = Field(default="together", min_length=1)
    model_slug: str = Field(default="deepseek/deepseek-v4.1-flash-1214", min_length=1)
    model_slug_fallback: str | None = None
    provider_fallback: str | None = None
    consecutive_errors_before_failover: int = Field(default=5, ge=1, le=100)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    batch_size: int = Field(default=20, ge=1, le=100)
    max_rps: float = Field(default=0.0, ge=0.0)
    max_tpm: float = Field(default=0.0, ge=0.0)
    priority_tier: int = Field(default=2, ge=0, le=3)
    prefix_caching_enabled: bool = True
    calibration_limit: int = Field(default=25, ge=1, le=25)
    rubric_version: str = Field(default="v1", min_length=1)
    item_polarity: ItemPolarity = "add"
    allow_partial: bool = True
    subject_mode: SubjectMode = "general"
    unify_taa_marbuta_in_hash: bool = False
    cache_scope: CacheScope = "tenant_isolated"
    daily_token_budget: int = Field(default=0, ge=0)
    # Snapshot field for admin display; real source of truth is exam_token_usage (Task 11).
    tokens_used_today: int = Field(default=0, ge=0)
    is_paused: bool = False
    injection_keywords: list[str] = Field(default_factory=list)
    updated_at: str | None = None

    def effective_cache_scope_value(self) -> str:
        """Return the scope string used in the cache hash key."""
        if self.cache_scope == "global_exam":
            return "GLOBAL"
        return self.tenant_id

    def effective_fallback_model(self) -> str:
        """Task 7: fallback model is model_slug_fallback or model_slug."""
        return self.model_slug_fallback or self.model_slug

    def effective_calibration_limit(self) -> int:
        """Auto-cap calibration examples to <= 8 when prefix caching is off."""
        if not self.prefix_caching_enabled:
            return min(self.calibration_limit, 8)
        return self.calibration_limit

    def with_updated_timestamp(self, now_iso: str | None = None) -> "ExamBoxConfig":
        ts = now_iso or datetime.now(timezone.utc).isoformat()
        return self.model_copy(update={"updated_at": ts})


_CONFIG_FIELDS = tuple(
    name for name in ExamBoxConfig.model_fields if name not in ("exam_id", "tenant_id", "updated_at")
)


@dataclass(frozen=True, slots=True)
class ResolvedExamBox:
    """Resolved ExamBoxConfig plus per-field provenance for audit lineage."""

    config: ExamBoxConfig
    source_map: dict[str, ConfigLayer]


def _coerce_mapping(value: ExamBoxConfig | Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, ExamBoxConfig):
        return value.model_dump(exclude_none=True)
    return dict(value)


def resolve_exam_box_config(
    exam_id: str,
    *,
    tenant_id: str = "default",
    exam_override: ExamBoxConfig | Mapping[str, Any] | None = None,
    tenant_default: ExamBoxConfig | Mapping[str, Any] | None = None,
    global_default: ExamBoxConfig | Mapping[str, Any] | None = None,
) -> ResolvedExamBox:
    """Resolve config in order: exam override -> tenant default -> global default.

    Records which layer supplied each field in ``source_map`` and logs lineage.
    """
    exam_map = _coerce_mapping(exam_override)
    tenant_map = _coerce_mapping(tenant_default)
    global_map = _coerce_mapping(global_default)

    merged: dict[str, Any] = {"exam_id": exam_id, "tenant_id": tenant_id}
    source_map: dict[str, ConfigLayer] = {}

    for field_name in _CONFIG_FIELDS:
        if field_name in exam_map:
            merged[field_name] = exam_map[field_name]
            source_map[field_name] = "exam"
        elif field_name in tenant_map:
            merged[field_name] = tenant_map[field_name]
            source_map[field_name] = "tenant"
        elif field_name in global_map:
            merged[field_name] = global_map[field_name]
            source_map[field_name] = "global"
        else:
            source_map[field_name] = "default"

    if "updated_at" in exam_map:
        merged["updated_at"] = exam_map["updated_at"]

    cfg = ExamBoxConfig.model_validate(merged)
    logger.debug(
        "resolved exam_box tenant=%s exam=%s sources=%s",
        tenant_id,
        exam_id,
        source_map,
    )
    return ResolvedExamBox(config=cfg, source_map=source_map)


def load_template(path: str | Path) -> dict[str, Any]:
    """Load an exam box template JSON file from ``config/exam_boxes/``."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def export_json_schema(path: str | Path | None = None) -> dict[str, Any]:
    """Return (and optionally write) the JSON schema for ``ExamBoxConfig``."""
    schema = ExamBoxConfig.model_json_schema()
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return schema


class ExamBoxConfigLoader:
    """Hot-reloading loader over a store implementing ``get_exam_box``.

    Checks the persisted row's ``updated_at`` (and raw payload equality) so
    updates take effect on the next job without restarting workers.
    """

    def __init__(
        self,
        store: Any,
        *,
        global_default: ExamBoxConfig | Mapping[str, Any] | None = None,
        tenant_defaults: Mapping[str, ExamBoxConfig | Mapping[str, Any]] | None = None,
    ) -> None:
        self._store = store
        self._global_default = _coerce_mapping(global_default)
        self._tenant_defaults: dict[str, dict[str, Any]] = {
            tid: _coerce_mapping(cfg) for tid, cfg in (tenant_defaults or {}).items()
        }
        self._cache: dict[tuple[str, str], tuple[str | None, str, ResolvedExamBox]] = {}

    def set_tenant_default(
        self,
        tenant_id: str,
        default: ExamBoxConfig | Mapping[str, Any],
    ) -> None:
        self._tenant_defaults[tenant_id] = _coerce_mapping(default)
        for key in list(self._cache):
            if key[0] == tenant_id:
                del self._cache[key]

    def invalidate(self, tenant_id: str | None = None, exam_id: str | None = None) -> None:
        if tenant_id is None and exam_id is None:
            self._cache.clear()
            return
        for key in list(self._cache):
            if (tenant_id is None or key[0] == tenant_id) and (exam_id is None or key[1] == exam_id):
                del self._cache[key]

    def get(self, exam_id: str, tenant_id: str = "default") -> ResolvedExamBox:
        """Fetch and resolve the latest config, reloading automatically on DB change."""
        row = self._store.get_exam_box(tenant_id, exam_id) if hasattr(self._store, "get_exam_box") else None
        raw_override = row if isinstance(row, ExamBoxConfig) else (dict(row) if isinstance(row, Mapping) else None)
        if isinstance(row, ExamBoxConfig):
            updated_at = row.updated_at
            fingerprint = row.model_dump_json()
        elif isinstance(row, Mapping):
            updated_at = row.get("updated_at")
            fingerprint = json.dumps(row, sort_keys=True, ensure_ascii=False)
        else:
            updated_at = None
            fingerprint = ""

        cache_key = (tenant_id, exam_id)
        cached = self._cache.get(cache_key)
        if cached is not None and cached[0] == updated_at and cached[1] == fingerprint:
            return cached[2]

        resolved = resolve_exam_box_config(
            exam_id,
            tenant_id=tenant_id,
            exam_override=raw_override,
            tenant_default=self._tenant_defaults.get(tenant_id),
            global_default=self._global_default,
        )
        self._cache[cache_key] = (updated_at, fingerprint, resolved)
        return resolved
