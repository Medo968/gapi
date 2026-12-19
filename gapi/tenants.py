"""H4 - tenants, namespaced submission ids, content hashing.

Ids are namespaced at the API boundary only: the stored submission_id is
"<tenant_id>/<client_submission_id>". Everything below the API (WAL, store,
worker, pipeline, grades) treats submission_id as an opaque string. Tenant ids
cannot contain "/", so splitting at the first "/" is unambiguous.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

TENANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
DEFAULT_TENANT = "default"


def valid_tenant_id(tenant_id: str) -> bool:
    return TENANT_ID_RE.match(tenant_id) is not None


def namespaced(tenant_id: str, client_submission_id: str) -> str:
    return f"{tenant_id}/{client_submission_id}"


def split_namespaced(stored_id: str) -> tuple[str, str]:
    tenant_id, sep, client_id = stored_id.partition("/")
    if not sep:
        return DEFAULT_TENANT, stored_id
    return tenant_id, client_id


def content_hash(student_id: str, question_id: str, answer: str) -> str:
    payload = json.dumps([student_id, question_id, answer], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_UNSET = object()


@dataclass(frozen=True, slots=True)
class Tenant:
    tenant_id: str
    name: str
    key_id: str
    secret: str
    paused: bool = False
    created_at: str | None = None
    rate_per_s: float | None = None
    burst: int | None = None
    daily_answer_limit: int | None = None
    daily_char_limit: int | None = None


@runtime_checkable
class TenantStore(Protocol):
    def create_tenant(self, tenant_id: str, name: str, key_id: str, secret: str) -> Tenant: ...
    def get_tenant(self, tenant_id: str) -> Tenant | None: ...
    def get_tenant_by_key(self, key_id: str) -> Tenant | None: ...
    def list_tenants(self) -> list[Tenant]: ...
    def set_tenant_paused(self, tenant_id: str, paused: bool) -> None: ...
    def rotate_tenant_secret(self, tenant_id: str, new_secret: str) -> None: ...


def tenant_from_row(row) -> Tenant:
    def _opt(idx):
        return row[idx] if len(row) > idx else None
    return Tenant(
        tenant_id=row[0], name=row[1], key_id=row[2], secret=row[3],
        paused=bool(row[4]),
        created_at=str(row[5]) if row[5] is not None else None,
        rate_per_s=_opt(6), burst=_opt(7),
        daily_answer_limit=_opt(8), daily_char_limit=_opt(9),
    )
