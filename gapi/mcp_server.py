"""GAPISP MCP Control Server (JSON-RPC 2.0 over stdio AND Streamable HTTP /mcp).

Allows an AI assistant (Antigravity, Claude Code, etc.) to inspect, read, create,
edit, and delete everything in GAPISP:
  - System status, queue health, provider health, global/tenant/exam pause
  - LLM & Rubric Parser settings (OpenRouter, DeepSeek Direct, Google AI Studio,
    Wafer, CoreWeave, Relace, Together, Fireworks, DeepInfra, Ollama, mock)
  - Token stats & resets
  - Audit log, dead-letter queue, teacher overrides & backfills, result links
  - Teachers (list, create, rotate token, delete)
  - Exam boxes (list, get, create/update, delete)
  - Structured exams (list, create/update with optional per-exam model, delete, parse rubric)
  - Per-exam model overrides & Shadow Compare (run + read report)

Environment variables (for stdio mode):
    GAPI_BASE_URL     Base URL of the running GAPISP API (default: http://127.0.0.1:8000)
    GAPI_ADMIN_TOKEN  Admin token matching GAPI_ADMIN_TOKEN on the server (default: dev-admin)

Usage (local stdio):
    .\\.venv\\Scripts\\python.exe -m gapi.mcp_server

Remote HTTP mode:
    Mounted directly on the GAPISP FastAPI server at POST /mcp (accepts
    X-Admin-Token or Authorization: Bearer <GAPI_ADMIN_TOKEN>).
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Awaitable, Callable

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "gapisp-control", "version": "2.1.0"}

BASE_URL = os.environ.get("GAPI_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
ADMIN_TOKEN = os.environ.get("GAPI_ADMIN_TOKEN", "dev-admin")

ApiCall = Callable[[str, str, dict[str, Any] | None], Any]
AsyncApiCall = Callable[[str, str, dict[str, Any] | None], Awaitable[Any]]

_PROVIDER_DOC = (
    "Provider slug: openrouter, deepseek_direct, google_ai_studio, wafer, coreweave, "
    "relace, together, fireworks, deepinfra, ollama, mock, or custom slug."
)


def _api_call(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    url = f"{BASE_URL}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Content-Type": "application/json",
            "X-Admin-Token": ADMIN_TOKEN,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {raw}") from exc


TOOLS: list[dict[str, Any]] = [
    # ---- System & LLM settings ----
    {
        "name": "get_system_status",
        "description": "Get global pause state, queue health, provider health, and current LLM + Parser settings.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_llm_settings",
        "description": "Read current Grading AI provider/model, Rubric Parser AI provider/model, and masked API key status (never returns raw secrets).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "set_llm_settings",
        "description": f"Update Grading AI and/or Rubric Parser AI provider and model. {_PROVIDER_DOC}",
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {"type": "string"},
                "model": {"type": "string"},
                "parser_provider": {"type": "string"},
                "parser_model": {"type": "string"},
            },
        },
    },
    {
        "name": "set_llm_provider_model",
        "description": f"Change the global default Grading AI provider and model. {_PROVIDER_DOC}",
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {"type": "string"},
                "model": {"type": "string"},
            },
            "required": ["provider", "model"],
        },
    },
    {
        "name": "set_pause",
        "description": "Pause or resume grading at global, tenant, or exam scope.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "enum": ["global", "tenant", "exam"]},
                "paused": {"type": "boolean"},
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
            },
            "required": ["scope", "paused"],
        },
    },
    {
        "name": "set_global_pause",
        "description": "Pause or resume grading globally.",
        "inputSchema": {
            "type": "object",
            "properties": {"paused": {"type": "boolean"}},
            "required": ["paused"],
        },
    },
    {
        "name": "get_token_stats",
        "description": "Get per-exam and total token usage stats (fresh input, cached input, output, reasoning, cache hit ratio).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
            },
        },
    },
    {
        "name": "reset_exam_token_usage",
        "description": "Reset today's token usage counter for an exam.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
            },
            "required": ["tenant_id", "exam_id"],
        },
    },
    # ---- Audit, Dead-letter, Overrides, Result links ----
    {
        "name": "list_audit_log",
        "description": "Read recent admin audit log entries (optionally filtered by tenant_id or action).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "action": {"type": "string"},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "list_dead_letter",
        "description": "Inspect dead-lettered submissions that failed grading after retries.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "list_overrides",
        "description": "List teacher grade overrides.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "backfill_override",
        "description": "Trigger backfill for a specific grade override ID.",
        "inputSchema": {
            "type": "object",
            "properties": {"override_id": {"type": "string"}},
            "required": ["override_id"],
        },
    },
    {
        "name": "list_result_links",
        "description": "List issued student result links (metadata only, never exposes raw tokens).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "limit": {"type": "integer"},
            },
        },
    },
    # ---- Teachers ----
    {
        "name": "list_teachers",
        "description": "List all registered teachers.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "create_teacher",
        "description": "Add a new teacher account and return the generated X-Teacher-Token.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "teacher_id": {"type": "string"},
                "tenant_id": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "rotate_teacher_token",
        "description": "Rotate a teacher's X-Teacher-Token by teacher_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"teacher_id": {"type": "string"}},
            "required": ["teacher_id"],
        },
    },
    {
        "name": "delete_teacher",
        "description": "Remove a teacher account by teacher_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"teacher_id": {"type": "string"}},
            "required": ["teacher_id"],
        },
    },
    # ---- Concurrency Cap (max 2400) & Teacher Priority Split ----
    {
        "name": "set_teacher_priority",
        "description": "Set a teacher's editable priority index (-1 = exclusive highest, takes up to all 2400 slots first; otherwise 0..10000 where higher = graded first).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "teacher_id": {"type": "string"},
                "priority": {"type": "integer"},
            },
            "required": ["teacher_id", "priority"],
        },
    },
    {
        "name": "get_concurrency_plan",
        "description": "Get the global concurrency cap (max 2400), split mode (strict_priority or weighted), ranked teachers, and live slot allocations.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "set_concurrency_settings",
        "description": "Update the global max total concurrency cap (1..2400 to prevent 429s) and/or split mode (strict_priority = finish top priority first, weighted = proportional).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_total_concurrency": {"type": "integer"},
                "mode": {"type": "string", "enum": ["strict_priority", "weighted"]},
            },
        },
    },
    # ---- Per-exam Batch Size & Incomplete Batch Flagging ----
    {
        "name": "set_exam_batch_size",
        "description": "Set or clear the per-exam batch_size (1..50, or null to use worker default).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
                "batch_size": {"type": ["integer", "null"]},
            },
            "required": ["tenant_id", "exam_id"],
        },
    },
    {
        "name": "list_flagged_batches",
        "description": "List incomplete/flagged batches where students sent into a batch did not match students returned (auto-requeued or flagged for review).",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 500}},
        },
    },
    {
        "name": "clear_flagged_batches",
        "description": "Clear the flagged incomplete batches log.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    # ---- Teacher Preferences, Exam Toggles & Peak-Time Scheduling ----
    {
        "name": "get_teacher_preferences",
        "description": "Get default exam preferences saved for a teacher (batch_size, provider, model, use_peak_time, enabled).",
        "inputSchema": {
            "type": "object",
            "properties": {"teacher_id": {"type": "string"}},
            "required": ["teacher_id"],
        },
    },
    {
        "name": "set_teacher_preferences",
        "description": "Update default exam preferences for a teacher so new exams inherit them automatically (use_peak_time=false defers grading until off-peak).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "teacher_id": {"type": "string"},
                "batch_size": {"type": ["integer", "null"]},
                "provider": {"type": ["string", "null"]},
                "model": {"type": ["string", "null"]},
                "use_peak_time": {"type": "boolean"},
                "enabled": {"type": "boolean"},
            },
            "required": ["teacher_id"],
        },
    },
    {
        "name": "set_exam_settings",
        "description": "Update per-exam settings (enabled, use_peak_time, batch_size, provider, model). Set use_peak_time=null to inherit teacher preference.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
                "enabled": {"type": "boolean"},
                "use_peak_time": {"type": ["boolean", "null"]},
                "batch_size": {"type": ["integer", "null"]},
                "provider": {"type": ["string", "null"]},
                "model": {"type": ["string", "null"]},
            },
            "required": ["tenant_id", "exam_id"],
        },
    },
    {
        "name": "toggle_exam",
        "description": "Quickly toggle an exam's enabled or use_peak_time switch (omit value to flip).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
                "field": {"type": "string", "enum": ["enabled", "use_peak_time"]},
                "value": {"type": ["boolean", "null"]},
            },
            "required": ["tenant_id", "exam_id"],
        },
    },
    {
        "name": "get_peak_status",
        "description": "Check whether it is currently DeepSeek peak or off-peak time (UTC) and when off-peak resumes.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    # ---- Tenants & Webhooks ----
    {
        "name": "list_tenants",
        "description": "List all registered teacher-site tenants with key_id, pause state, and webhook_url (never returns secrets).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "create_tenant",
        "description": "Create a new tenant for a teacher site and return its generated key_id and HMAC secret once.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "name": {"type": "string"},
                "key_id": {"type": "string"},
                "secret": {"type": "string"},
                "webhook_url": {"type": "string"},
            },
            "required": ["tenant_id", "name"],
        },
    },
    {
        "name": "set_tenant_webhook",
        "description": "Set or clear the HTTPS webhook URL for a tenant.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "webhook_url": {"type": "string"},
            },
            "required": ["tenant_id"],
        },
    },
    {
        "name": "set_tenant_pause",
        "description": "Pause or resume a single tenant by tenant_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "paused": {"type": "boolean"},
            },
            "required": ["tenant_id", "paused"],
        },
    },
    {
        "name": "rotate_tenant_secret",
        "description": "Rotate a tenant's HMAC-SHA256 secret and return the new secret once.",
        "inputSchema": {
            "type": "object",
            "properties": {"tenant_id": {"type": "string"}},
            "required": ["tenant_id"],
        },
    },
    # ---- Exam Boxes (limits/pause config) ----
    {
        "name": "list_exam_boxes",
        "description": "List all exam boxes and their operational settings (pause state, token caps, etc.).",
        "inputSchema": {
            "type": "object",
            "properties": {"tenant_id": {"type": "string"}},
        },
    },
    {
        "name": "get_exam_box",
        "description": "Read a single exam box's configuration by tenant_id and exam_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
            },
            "required": ["tenant_id", "exam_id"],
        },
    },
    {
        "name": "upsert_exam_box",
        "description": "Create or edit an exam box configuration (settings dict).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
                "config": {"type": "object"},
            },
            "required": ["tenant_id", "exam_id", "config"],
        },
    },
    {
        "name": "delete_exam_box",
        "description": "Delete an exam box configuration by tenant_id and exam_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
            },
            "required": ["tenant_id", "exam_id"],
        },
    },
    # ---- Structured Exams (MCQ / Bool / Essay) ----
    {
        "name": "list_exams",
        "description": "List structured exams (MCQ/Bool/Essay) including questions and assigned provider/model, optionally filtered by teacher_id or tenant_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "teacher_id": {"type": "string"},
                "tenant_id": {"type": "string"},
            },
        },
    },
    {
        "name": "create_exam",
        "description": "Create or update/edit an exam with MCQ, Bool, and/or Essay questions, optionally assigned to a teacher_id and optional admin-only provider/model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "exam_id": {"type": "string"},
                "title": {"type": "string"},
                "teacher_id": {"type": "string"},
                "tenant_id": {"type": "string"},
                "enabled": {"type": "boolean"},
                "use_peak_time": {"type": ["boolean", "null"]},
                "batch_size": {"type": ["integer", "null"]},
                "provider": {"type": "string"},
                "model": {"type": "string"},
                "questions": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["exam_id", "title", "questions"],
        },
    },
    {
        "name": "delete_exam",
        "description": "Delete an exam by tenant_id and exam_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
            },
            "required": ["tenant_id", "exam_id"],
        },
    },
    {
        "name": "parse_rubric_to_exam",
        "description": "Parse a raw rubric message into structured MCQ/Bool/Essay questions. If exam_id and title are provided, saves the exam directly.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "raw_text": {"type": "string"},
                "exam_id": {"type": "string"},
                "title": {"type": "string"},
                "teacher_id": {"type": "string"},
                "tenant_id": {"type": "string"},
            },
            "required": ["raw_text"],
        },
    },
    # ---- Per-exam Model Override & Shadow Compare ----
    {
        "name": "set_exam_model",
        "description": f"Assign or clear a per-exam AI provider/model override (admin-only). {_PROVIDER_DOC}",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
                "provider": {"type": "string"},
                "model": {"type": "string"},
            },
            "required": ["tenant_id", "exam_id"],
        },
    },
    {
        "name": "run_shadow_compare",
        "description": "Re-grade already-graded essay submissions for an exam using a second test provider/model WITHOUT overwriting student grades, and return the agreement report.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
                "provider": {"type": "string"},
                "model": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["tenant_id", "exam_id", "provider", "model"],
        },
    },
    {
        "name": "get_shadow_compare_report",
        "description": "Read the latest saved Shadow Compare report for an exam.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string"},
                "exam_id": {"type": "string"},
            },
            "required": ["tenant_id", "exam_id"],
        },
    },
]


def _qs(args: dict[str, Any], allowed: tuple[str, ...]) -> str:
    params = {k: str(v) for k, v in args.items() if k in allowed and v is not None and v != ""}
    return f"?{urllib.parse.urlencode(params)}" if params else ""


def _build_api_request(name: str, args: dict[str, Any]) -> tuple[str, str, dict[str, Any] | None]:
    """Translate an MCP tool call into a single (method, path, body) admin API call."""
    if name == "get_llm_settings":
        return "GET", "/admin/llm-settings", None
    if name == "set_llm_settings":
        body = {k: args[k] for k in ("provider", "model", "parser_provider", "parser_model") if k in args and args[k] is not None}
        return "PUT", "/admin/llm-settings", body
    if name == "set_llm_provider_model":
        return "PUT", "/admin/llm-settings", {"provider": args["provider"], "model": args["model"]}
    if name == "set_pause":
        body: dict[str, Any] = {"scope": args["scope"], "paused": bool(args["paused"])}
        if args.get("tenant_id"):
            body["tenant_id"] = args["tenant_id"]
        if args.get("exam_id"):
            body["exam_id"] = args["exam_id"]
        return "POST", "/admin/pause", body
    if name == "set_global_pause":
        return "POST", "/admin/pause", {"scope": "global", "paused": bool(args["paused"])}
    if name == "get_token_stats":
        return "GET", f"/admin/token-stats{_qs(args, ('tenant_id', 'exam_id'))}", None
    if name == "reset_exam_token_usage":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        return "POST", f"/admin/exam-boxes/{t}/{e}/token-usage/reset", None
    if name == "list_audit_log":
        return "GET", f"/admin/audit{_qs(args, ('tenant_id', 'action', 'limit'))}", None
    if name == "list_dead_letter":
        return "GET", f"/admin/dead-letter{_qs(args, ('tenant_id', 'limit'))}", None
    if name == "list_overrides":
        return "GET", f"/admin/overrides{_qs(args, ('tenant_id', 'limit'))}", None
    if name == "backfill_override":
        oid = urllib.parse.quote(args["override_id"], safe="")
        return "POST", f"/admin/overrides/{oid}/backfill", None
    if name == "list_result_links":
        return "GET", f"/admin/result-links{_qs(args, ('tenant_id', 'limit'))}", None
    if name == "list_teachers":
        return "GET", "/admin/teachers", None
    if name == "create_teacher":
        payload = {"name": args["name"]}
        for k in ("teacher_id", "tenant_id"):
            if args.get(k):
                payload[k] = args[k]
        return "POST", "/admin/teachers", payload
    if name == "rotate_teacher_token":
        tid = urllib.parse.quote(args["teacher_id"], safe="")
        return "POST", f"/admin/teachers/{tid}/rotate-token", None
    if name == "delete_teacher":
        tid = urllib.parse.quote(args["teacher_id"], safe="")
        return "DELETE", f"/admin/teachers/{tid}", None
    if name == "set_teacher_priority":
        tid = urllib.parse.quote(args["teacher_id"], safe="")
        return "PUT", f"/admin/teachers/{tid}/priority", {"priority": int(args["priority"])}
    if name == "get_concurrency_plan":
        return "GET", "/admin/concurrency", None
    if name == "set_concurrency_settings":
        body = {}
        if args.get("max_total_concurrency") is not None:
            body["max_total_concurrency"] = int(args["max_total_concurrency"])
        if args.get("mode"):
            body["mode"] = args["mode"]
        return "PUT", "/admin/concurrency", body
    if name == "list_tenants":
        return "GET", "/admin/tenants", None
    if name == "create_tenant":
        payload = {"tenant_id": args["tenant_id"], "name": args["name"]}
        for k in ("key_id", "secret", "webhook_url"):
            if args.get(k):
                payload[k] = args[k]
        return "POST", "/admin/tenants", payload
    if name == "set_tenant_webhook":
        tid = urllib.parse.quote(args["tenant_id"], safe="")
        return "PUT", f"/admin/tenants/{tid}/webhook", {"webhook_url": args.get("webhook_url")}
    if name == "set_tenant_pause":
        tid = urllib.parse.quote(args["tenant_id"], safe="")
        return "POST", f"/admin/tenants/{tid}/pause", {"paused": bool(args["paused"])}
    if name == "rotate_tenant_secret":
        tid = urllib.parse.quote(args["tenant_id"], safe="")
        return "POST", f"/admin/tenants/{tid}/rotate-secret", None
    if name == "list_exam_boxes":
        return "GET", f"/admin/exam-boxes{_qs(args, ('tenant_id',))}", None
    if name == "get_exam_box":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        return "GET", f"/admin/exam-boxes/{t}/{e}", None
    if name == "upsert_exam_box":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        return "PUT", f"/admin/exam-boxes/{t}/{e}", dict(args["config"])
    if name == "delete_exam_box":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        return "DELETE", f"/admin/exam-boxes/{t}/{e}", None
    if name == "list_exams":
        return "GET", f"/admin/exams{_qs(args, ('teacher_id', 'tenant_id'))}", None
    if name == "create_exam":
        payload = {
            "exam_id": args["exam_id"],
            "title": args["title"],
            "questions": args["questions"],
        }
        for k in ("teacher_id", "tenant_id", "provider", "model"):
            if args.get(k):
                payload[k] = args[k]
        for k in ("enabled", "use_peak_time", "batch_size"):
            if k in args:
                payload[k] = args[k]
        return "POST", "/admin/exams", payload
    if name == "delete_exam":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        return "DELETE", f"/admin/exams/{t}/{e}", None
    if name == "set_exam_model":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        body = {
            "provider": args.get("provider"),
            "model": args.get("model"),
        }
        return "PUT", f"/admin/exams/{t}/{e}/model", body
    if name == "set_exam_batch_size":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        return "PUT", f"/admin/exams/{t}/{e}/batch-size", {"batch_size": args.get("batch_size")}
    if name == "list_flagged_batches":
        return "GET", f"/admin/batches/flagged{_qs(args, ('limit',))}", None
    if name == "clear_flagged_batches":
        return "POST", "/admin/batches/flagged/clear", None
    if name == "get_teacher_preferences":
        tid = urllib.parse.quote(args["teacher_id"], safe="")
        return "GET", f"/admin/teachers/{tid}/preferences", None
    if name == "set_teacher_preferences":
        tid = urllib.parse.quote(args["teacher_id"], safe="")
        body = {k: args[k] for k in ("batch_size", "provider", "model", "use_peak_time", "enabled") if k in args}
        return "PUT", f"/admin/teachers/{tid}/preferences", body
    if name == "set_exam_settings":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        body = {k: args[k] for k in ("enabled", "use_peak_time", "batch_size", "provider", "model") if k in args}
        return "PUT", f"/admin/exams/{t}/{e}/settings", body
    if name == "toggle_exam":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        body: dict[str, Any] = {"field": args.get("field", "enabled")}
        if "value" in args and args["value"] is not None:
            body["value"] = bool(args["value"])
        return "POST", f"/admin/exams/{t}/{e}/toggle", body
    if name == "get_peak_status":
        return "GET", "/admin/peak-status", None
    if name == "run_shadow_compare":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        body = {"provider": args["provider"], "model": args["model"]}
        if args.get("limit") is not None:
            body["limit"] = int(args["limit"])
        return "POST", f"/admin/exams/{t}/{e}/shadow-compare", body
    if name == "get_shadow_compare_report":
        t = urllib.parse.quote(args["tenant_id"], safe="")
        e = urllib.parse.quote(args["exam_id"], safe="")
        return "GET", f"/admin/exams/{t}/{e}/shadow-compare", None
    raise ValueError(f"Unknown tool: {name}")


def _handle_tool_call(name: str, args: dict[str, Any], api_call: ApiCall | None = None) -> Any:
    call = api_call or _api_call
    if name == "get_system_status":
        return {
            "llm_settings": call("GET", "/admin/llm-settings", None),
            "pause": call("GET", "/admin/pause", None),
            "queue_health": call("GET", "/admin/queue/health", None),
            "providers_health": call("GET", "/admin/providers/health", None),
        }
    if name == "parse_rubric_to_exam":
        parsed = call("POST", "/admin/exams/parse-rubric", {"raw_text": args["raw_text"]})
        if args.get("exam_id") and args.get("title") and parsed.get("questions"):
            payload: dict[str, Any] = {
                "exam_id": args["exam_id"],
                "title": args["title"],
                "questions": parsed["questions"],
            }
            for k in ("teacher_id", "tenant_id"):
                if args.get(k):
                    payload[k] = args[k]
            saved = call("POST", "/admin/exams", payload)
            return {"parsed_source": parsed.get("source"), "saved_exam": saved}
        return parsed
    method, path, body = _build_api_request(name, args)
    return call(method, path, body)


async def _handle_tool_call_async(name: str, args: dict[str, Any], api_call: AsyncApiCall) -> Any:
    if name == "get_system_status":
        return {
            "llm_settings": await api_call("GET", "/admin/llm-settings", None),
            "pause": await api_call("GET", "/admin/pause", None),
            "queue_health": await api_call("GET", "/admin/queue/health", None),
            "providers_health": await api_call("GET", "/admin/providers/health", None),
        }
    if name == "parse_rubric_to_exam":
        parsed = await api_call("POST", "/admin/exams/parse-rubric", {"raw_text": args["raw_text"]})
        if args.get("exam_id") and args.get("title") and parsed.get("questions"):
            payload: dict[str, Any] = {
                "exam_id": args["exam_id"],
                "title": args["title"],
                "questions": parsed["questions"],
            }
            for k in ("teacher_id", "tenant_id"):
                if args.get(k):
                    payload[k] = args[k]
            saved = await api_call("POST", "/admin/exams", payload)
            return {"parsed_source": parsed.get("source"), "saved_exam": saved}
        return parsed
    method, path, body = _build_api_request(name, args)
    return await api_call(method, path, body)


def handle_rpc(message: dict[str, Any], *, api_call: ApiCall | None = None) -> dict[str, Any] | None:
    method = message.get("method")
    msg_id = message.get("id")
    params = message.get("params") or {}

    if msg_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            res = _handle_tool_call(tool_name, tool_args, api_call=api_call)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


async def handle_rpc_async(message: dict[str, Any], *, api_call: AsyncApiCall) -> dict[str, Any] | None:
    method = message.get("method")
    msg_id = message.get("id")
    params = message.get("params") or {}

    if msg_id is None:
        return None
    if method in ("initialize", "ping", "tools/list"):
        return handle_rpc(message)
    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            res = await _handle_tool_call_async(tool_name, tool_args, api_call=api_call)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_rpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
