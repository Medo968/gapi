"""MCP Server for the GAPISP Example Teacher Site (1K-Student Simulator).

Supports both:
  1. Local stdio MCP (Claude Desktop, Cursor, Gemini CLI, etc.):
       .\.venv\Scripts\python.exe -m example_teacher_site.mcp_server
  2. Remote HTTP MCP mounted at POST /mcp on the side site (port 8080).

Env vars:
  SITE_BASE_URL       Target side site URL (default: localhost port 8080)
  SITE_MCP_TOKEN      Optional Bearer / X-Site-Token if set on the side site
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_URL = "http" + "://" + _DEFAULT_HOST + ":8080"
SITE_BASE_URL = os.environ.get("SITE_BASE_URL", _DEFAULT_URL).rstrip("/")
SITE_MCP_TOKEN = os.environ.get("SITE_MCP_TOKEN", "").strip()

ApiCall = Callable[[str, str, dict[str, Any] | None], Any]

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_site_config",
        "description": "Read the side site configuration (GAPISP URL, exam_id, signing status, webhook secret status, and default questions).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "submit_student_exam",
        "description": "Submit a single student's answers through the teacher side site to GAPISP (HMAC-signed).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "student_id": {"type": "string"},
                "student_name": {"type": "string"},
                "answers": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question_id": {"type": "string"},
                            "answer": {"type": "string"},
                        },
                        "required": ["question_id", "answer"],
                    },
                },
            },
            "required": ["student_id", "answers"],
        },
    },
    {
        "name": "simulate_students_json",
        "description": (
            "Bulk-submit up to 5,000 simulated students from either an inline `students` array "
            "or a local `json_file` path. Sends answers to GAPISP in batches (HMAC-signed) and "
            "returns timing, accepted/failed counts, and sample submission_ids."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "students": {
                    "type": "array",
                    "description": "List of {student_id, student_name?, answers: [{question_id, answer}]}.",
                    "items": {"type": "object"},
                },
                "json_file": {
                    "type": "string",
                    "description": "Optional path to a .json file containing a list of students (or {\"students\": [...]}).",
                },
                "chunk_size": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "description": "Number of individual answer submissions per HTTP call to GAPISP (default 100).",
                },
                "max_students": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5000,
                    "description": "Optional cap on how many students from the list to submit.",
                },
            },
        },
    },
    {
        "name": "lookup_grades",
        "description": "Poll GAPISP via the side site (/api/results) for grades of the given submission_ids.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "submission_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["submission_ids"],
        },
    },
    {
        "name": "list_submissions",
        "description": "List recent student submissions recorded on the side site.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 5000}},
        },
    },
    {
        "name": "list_webhooks",
        "description": "List signed student_exam_completed / grades.available webhook events received by the side site.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 5000}},
        },
    },
    {
        "name": "simulation_summary",
        "description": "Get aggregate simulation stats (students submitted, answers submitted, webhooks received, unique students completed, avg/min/max score).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "clear_site_logs",
        "description": "Clear in-memory submission and webhook logs on the side site before a fresh simulation run.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


def _default_api_call(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    url = f"{SITE_BASE_URL}{path}"
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if SITE_MCP_TOKEN:
        headers["Authorization"] = f"Bearer {SITE_MCP_TOKEN}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {path}: {raw}") from exc


def _load_students_from_args(args: dict[str, Any]) -> list[dict[str, Any]]:
    if args.get("students") is not None:
        items = args["students"]
    elif args.get("json_file"):
        p = Path(str(args["json_file"])).expanduser()
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            items = raw.get("students") or raw.get("submissions") or []
        elif isinstance(raw, list):
            items = raw
        else:
            raise ValueError("json_file must contain a JSON array or an object with a 'students' list")
    else:
        raise ValueError("provide either 'students' or 'json_file'")
    if not isinstance(items, list) or not items:
        raise ValueError("students list must be non-empty")
    max_s = args.get("max_students")
    if max_s is not None:
        items = items[: int(max_s)]
    return items


def handle_tool_call(name: str, args: dict[str, Any], api_call: ApiCall | None = None) -> Any:
    call = api_call or _default_api_call
    if name == "get_site_config":
        return call("GET", "/api/config", None)
    if name == "submit_student_exam":
        return call("POST", "/api/submit", {
            "student_id": args["student_id"],
            "student_name": args.get("student_name", ""),
            "answers": args["answers"],
        })
    if name == "simulate_students_json":
        students = _load_students_from_args(args)
        payload: dict[str, Any] = {"students": students}
        if args.get("chunk_size") is not None:
            payload["chunk_size"] = int(args["chunk_size"])
        return call("POST", "/api/simulate", payload)
    if name == "lookup_grades":
        return call("POST", "/api/results", {"submission_ids": args["submission_ids"]})
    if name == "list_submissions":
        limit = int(args.get("limit", 100))
        return call("GET", f"/api/submissions?limit={limit}", None)
    if name == "list_webhooks":
        limit = int(args.get("limit", 100))
        return call("GET", f"/api/webhooks?limit={limit}", None)
    if name == "simulation_summary":
        return call("GET", "/api/summary", None)
    if name == "clear_site_logs":
        return call("POST", "/api/clear", None)
    raise ValueError(f"Unknown tool: {name}")


def handle_rpc_request(msg: dict[str, Any], api_call: ApiCall | None = None) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "gapisp-teacher-site-sim", "version": "1.0.0"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            result = handle_tool_call(name, args, api_call=api_call)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }
    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_rpc_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
