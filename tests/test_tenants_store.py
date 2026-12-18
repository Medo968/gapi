"""H4 chunk 2 - TenantStore CRUD on InMemory + SQLite. SYNTHETIC (rule 9)."""
from __future__ import annotations

import pytest

from gapi.store import InMemorySubmissionStore, SqliteStore, apply_migrations
from gapi.tenants import Tenant, TenantStore

pytestmark = pytest.mark.synthetic


@pytest.fixture(params=["memory", "sqlite"])
def tstore(request):
    if request.param == "memory":
        s = InMemorySubmissionStore()
    else:
        s = SqliteStore(":memory:")
        apply_migrations(s.conn)
    yield s
    s.close()


def test_satisfies_tenant_store_protocol(tstore):
    assert isinstance(tstore, TenantStore)


def test_create_and_get(tstore):
    t = tstore.create_tenant("acme", "Acme Corp", "gk_1", "secret1")
    assert t.tenant_id == "acme" and t.name == "Acme Corp" and t.paused is False
    got = tstore.get_tenant("acme")
    assert got.key_id == "gk_1" and got.secret == "secret1"


def test_get_by_key(tstore):
    tstore.create_tenant("acme", "Acme", "gk_abc", "s")
    assert tstore.get_tenant_by_key("gk_abc").tenant_id == "acme"
    assert tstore.get_tenant_by_key("nope") is None


def test_get_unknown(tstore):
    assert tstore.get_tenant("nope") is None


def test_list(tstore):
    tstore.create_tenant("a", "A", "gk_a", "s")
    tstore.create_tenant("b", "B", "gk_b", "s")
    assert {t.tenant_id for t in tstore.list_tenants()} == {"a", "b"}


def test_pause_resume(tstore):
    tstore.create_tenant("acme", "Acme", "gk_a", "s")
    tstore.set_tenant_paused("acme", True)
    assert tstore.get_tenant("acme").paused is True
    tstore.set_tenant_paused("acme", False)
    assert tstore.get_tenant("acme").paused is False


def test_rotate_secret(tstore):
    tstore.create_tenant("acme", "Acme", "gk_a", "old")
    tstore.rotate_tenant_secret("acme", "new")
    assert tstore.get_tenant("acme").secret == "new"
    assert tstore.get_tenant_by_key("gk_a").secret == "new"