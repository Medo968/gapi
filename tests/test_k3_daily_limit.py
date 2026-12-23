import os
import pytest
import threading
from gapi.schema import Submission
from gapi.store import SqliteStore, InMemorySubmissionStore, apply_migrations
from gapi.pg_store import PgStore, apply_pg_migrations

@pytest.fixture(params=["memory", "sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "memory":
        s = InMemorySubmissionStore()
        yield s
    elif request.param == "sqlite":
        db = tmp_path / "gapi.db"
        s = SqliteStore(str(db))
        apply_migrations(s.conn)
        yield s
    elif request.param == "postgres":
        pg_url = os.environ.get("GAPI_TEST_PG_URL")
        if not pg_url:
            pytest.skip("GAPI_TEST_PG_URL not set")
        import psycopg
        conn = psycopg.connect(pg_url, autocommit=False)
        apply_pg_migrations(conn)
        with conn.cursor() as cur:
            cur.execute("TRUNCATE submissions, grades, tenant_usage, cache_entries CASCADE")
        conn.commit()
        s = PgStore(conn)
        yield s
        conn.close()

def setup_tenant_and_items(store, tenant_id, limit, n):
    if hasattr(store, "create_tenant"):
        try: store.create_tenant(tenant_id, tenant_id, "K_" + tenant_id, "S_" + tenant_id)
        except Exception: pass
        store.set_tenant_limits(tenant_id, daily_answer_limit=limit)
    
    items = []
    for i in range(n):
        sub = Submission(submission_id=f"S_{tenant_id}_{i:04d}", student_id="ST", question_id="Q1", answer="ans")
        items.append((sub, tenant_id, "hash1", "2026-01-01", 10, limit, None))
    return items

def test_k3_batch_limit(store):
    items = setup_tenant_and_items(store, "T1", 10, 1000)
    results = store.enqueue_many_checked(items)
    assert results.count("accepted") == 10
    assert results.count("daily_limit") == 990

def test_k3_duplicate_does_not_consume_budget(store):
    items = setup_tenant_and_items(store, "T2", 2, 3)
    store.enqueue_many_checked(items)
    results = store.enqueue_many_checked(items)
    assert results.count("duplicate") == 2
    assert results.count("daily_limit") == 1

def test_k3_concurrent_batch_limit(store, tmp_path):
    if not hasattr(store, "create_tenant"):
        pytest.skip("concurrent test only for DB stores")
    
    if isinstance(store, SqliteStore):
        db_path = str(tmp_path / "gapi_conc.db")
        s = SqliteStore(db_path)
        apply_migrations(s.conn)
    elif isinstance(store, PgStore):
        import psycopg
        conn = psycopg.connect(os.environ["GAPI_TEST_PG_URL"], autocommit=False)
        apply_pg_migrations(conn)
        s = PgStore(conn)
    else:
        s = store
        
    try: s.create_tenant("T3", "T3", "K_T3", "S_T3")
    except Exception: pass
    s.set_tenant_limits("T3", daily_answer_limit=10)
    
    def worker(offset, tid="T3"):
        if isinstance(s, PgStore):
            import psycopg
            c = psycopg.connect(os.environ["GAPI_TEST_PG_URL"], autocommit=False)
            apply_pg_migrations(c)
            t_store = PgStore(c)
        elif isinstance(s, SqliteStore):
            t_store = SqliteStore(db_path)
            apply_migrations(t_store.conn)
        else:
            t_store = s
            
        items = []
        for i in range(8):
            sub = Submission(submission_id=f"T{offset}_{i:04d}", student_id="ST", question_id="Q1", answer="ans")
            items.append((sub, tid, "hash1", "2026-03-01", 10, 10, None))
        res = t_store.enqueue_many_checked(items)
        if isinstance(t_store, PgStore) or isinstance(t_store, SqliteStore):
            t_store.close()
        return res.count("accepted")
        
    threads = []
    results = []
    def run(offset):
        results.append(worker(offset))
        
    t1 = threading.Thread(target=run, args=(1,))
    t2 = threading.Thread(target=run, args=(2,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    
    assert sum(results) == 10
    if isinstance(s, PgStore) or isinstance(s, SqliteStore):
        s.close()
