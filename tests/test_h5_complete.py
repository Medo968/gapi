"""H5a - migration 3, tenant limit fields, tenant-limits admin CLI. SYNTHETIC."""
from __future__ import annotations

import secrets
import sqlite3

import pytest

from gapi.admin import main as admin_main
from gapi.store import InMemorySubmissionStore, SqliteStore, open_store
from gapi.tenants import Tenant

pytestmark = pytest.mark.synthetic


def test_migration_3_on_v2_db(tmp_path, monkeypatch):
    """A v2 database (H4 schema) gains tenants limit columns and tenant_usage
    without losing existing rows."""
    from gapi import store as store_mod
    monkeypatch.setattr(store_mod, "MIGRATIONS", store_mod.MIGRATIONS[:2])
    conn = sqlite3.connect(str(tmp_path / "m.db"))
    store_mod.apply_migrations(conn)
    conn.execute(
        "INSERT INTO tenants (tenant_id, name, key_id, secret, paused) "
        "VALUES ('t1', 'T1', 'gk_x', 'sec', 0)"
    )
    conn.commit()
    cols_before = {r[1] for r in conn.execute("PRAGMA table_info(tenants)")}
    assert "rate_per_s" not in cols_before, "v2 schema should not have limit cols"
    tables_before = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    assert "tenant_usage" not in tables_before

    monkeypatch.undo()
    store_mod.apply_migrations(conn)
    cols_after = {r[1] for r in conn.execute("PRAGMA table_info(tenants)")}
    assert {"rate_per_s", "burst", "daily_answer_limit", "daily_char_limit"} <= cols_after
    tables_after = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    assert "tenant_usage" in tables_after
    row = conn.execute(
        "SELECT tenant_id, name, key_id, secret FROM tenants WHERE tenant_id='t1'"
    ).fetchone()
    assert row == ("t1", "T1", "gk_x", "sec")
    conn.close()


def test_set_tenant_limits_roundtrip_sqlite(tmp_path):
    s = open_store(str(tmp_path / "l.db"))
    s.create_tenant("t1", "T1", "gk_1", "s" * 64)
    s.set_tenant_limits(
        "t1", rate_per_s=5.0, burst=10,
        daily_answer_limit=1000, daily_char_limit=50000,
    )
    t = s.get_tenant("t1")
    assert t.rate_per_s == 5.0
    assert t.burst == 10
    assert t.daily_answer_limit == 1000
    assert t.daily_char_limit == 50000
    s.close()


def test_set_tenant_limits_partial_leaves_others_null(tmp_path):
    s = open_store(str(tmp_path / "p.db"))
    s.create_tenant("t2", "T2", "gk_2", "s" * 64)
    s.set_tenant_limits("t2", rate_per_s=1.0)
    t = s.get_tenant("t2")
    assert t.rate_per_s == 1.0
    assert t.burst is None
    assert t.daily_answer_limit is None
    assert t.daily_char_limit is None
    s.close()


def test_set_tenant_limits_inmemory():
    s = InMemorySubmissionStore()
    s.create_tenant("t1", "T1", "gk_1", "s" * 64)
    s.set_tenant_limits(
        "t1", rate_per_s=5.0, burst=10,
        daily_answer_limit=1000, daily_char_limit=50000,
    )
    t = s.get_tenant("t1")
    assert t.rate_per_s == 5.0
    assert t.burst == 10
    assert t.daily_answer_limit == 1000
    assert t.daily_char_limit == 50000


def test_set_tenant_limits_unknown_tenant_raises(tmp_path):
    s = open_store(str(tmp_path / "u.db"))
    with pytest.raises(KeyError):
        s.set_tenant_limits("nope", rate_per_s=1.0)
    s.close()


def test_set_tenant_limits_negative_rate_rejected(tmp_path):
    s = open_store(str(tmp_path / "n.db"))
    s.create_tenant("t3", "T3", "gk_3", "s" * 64)
    with pytest.raises(ValueError):
        s.set_tenant_limits("t3", rate_per_s=-1.0)
    s.close()


def test_admin_tenant_limits_subcommand(tmp_path):
    db = tmp_path / "a.db"
    rc = admin_main(
        ["tenant-create", "--id", "acme", "--name", "Acme"],
        env={"GAPI_STORE_PATH": str(db)},
    )
    assert rc == 0
    rc = admin_main(
        ["tenant-limits", "--id", "acme",
         "--rate", "5", "--burst", "10",
         "--daily-answers", "1000", "--daily-chars", "50000"],
        env={"GAPI_STORE_PATH": str(db)},
    )
    assert rc == 0
    s = open_store(str(db))
    t = s.get_tenant("acme")
    assert t.rate_per_s == 5.0
    assert t.burst == 10
    assert t.daily_answer_limit == 1000
    assert t.daily_char_limit == 50000
    s.close()


def test_admin_tenant_limits_unknown_tenant_returns_2(tmp_path):
    rc = admin_main(
        ["tenant-limits", "--id", "nope", "--rate", "1"],
        env={"GAPI_STORE_PATH": str(tmp_path / "b.db")},
    )
    assert rc == 2


def test_admin_tenant_limits_negative_rejected(tmp_path):
    db = tmp_path / "c.db"
    admin_main(
        ["tenant-create", "--id", "x", "--name", "X"],
        env={"GAPI_STORE_PATH": str(db)},
    )
    rc = admin_main(
        ["tenant-limits", "--id", "x", "--rate", "-1"],
        env={"GAPI_STORE_PATH": str(db)},
    )
    assert rc == 2


def test_admin_tenant_limits_partial_only_sets_given(tmp_path):
    db = tmp_path / "d.db"
    admin_main(
        ["tenant-create", "--id", "p", "--name", "P"],
        env={"GAPI_STORE_PATH": str(db)},
    )
    admin_main(
        ["tenant-limits", "--id", "p", "--rate", "2"],
        env={"GAPI_STORE_PATH": str(db)},
    )
    s = open_store(str(db))
    t = s.get_tenant("p")
    assert t.rate_per_s == 2.0
    assert t.burst is None
    assert t.daily_answer_limit is None
    assert t.daily_char_limit is None
    s.close()


@pytest.mark.postgres
def test_set_tenant_limits_roundtrip_pg():
    import os
    url = os.environ.get("GAPI_TEST_PG_URL")
    if not url:
        pytest.skip("needs GAPI_TEST_PG_URL")
    from gapi.pg_store import PgStore
    s = PgStore(url)
    try:
        tid = "zz_" + secrets.token_hex(4)
        s.create_tenant(tid, "ZL", "gk_" + secrets.token_hex(8), "s" * 64)
        s.set_tenant_limits(
            tid, rate_per_s=5.0, burst=10,
            daily_answer_limit=1000, daily_char_limit=50000,
        )
        t = s.get_tenant(tid)
        assert t.rate_per_s == 5.0
        assert t.burst == 10
        assert t.daily_answer_limit == 1000
        assert t.daily_char_limit == 50000
    finally:
        s.close()
