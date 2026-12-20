"""H9 bulk results: keyset grades pagination + tenant-scoped lookup. SYNTHETIC."""
from __future__ import annotations
import json, os
import pytest
from fastapi.testclient import TestClient
from gapi.api import create_app
from gapi.schema import Submission
from gapi.store import open_store
from gapi.tenant_auth import sign
pytestmark = pytest.mark.synthetic
TS = 1700000000
def _sub(sid, qid="Q1", answer="a"):
    return Submission(submission_id=sid, student_id="STU", question_id=qid, answer=answer)
def _populate(store, tid, n, make_grade, prefix):
    for i in range(n):
        store.enqueue_checked(_sub(f"{tid}/{prefix}{i}", answer=f"a{i}"), tenant_id=tid, content_hash=f"h{prefix}{i}")
    store.save_grades([make_grade(submission_id=f"{tid}/{prefix}{i}") for i in range(n)])
def test_h9_pages_2500_across_tenants_no_gaps_no_leak(tmp_path, make_grade):
    store = open_store(str(tmp_path/"h9.db"))
    try:
        store.create_tenant("ta","A","ka","a"*64); store.create_tenant("tb","B","kb","b"*64)
        _populate(store,"ta",2500,make_grade,"a"); _populate(store,"tb",100,make_grade,"b")
        seen, after = [], None
        while True:
            page = store.grades_page("ta", after=after, limit=700)
            if not page: break
            seen.extend(g.submission_id for _,g in page); after=(page[-1][0], page[-1][1].submission_id)
        assert len(seen)==2500 and len(set(seen))==2500 and all(s.startswith("ta/") for s in seen)
        b_seen=[g.submission_id for _,g in store.grades_page("tb",limit=1000)]
        assert len(b_seen)==100 and all(s.startswith("tb/") for s in b_seen)
    finally: store.close()
def _app(store): return create_app(store, tenant_auth=True, clock=lambda: TS)
def _get(client,key,secret,path,query):
    sig=sign(secret,str(TS),"GET",path,query,b"")
    return client.get(path+("?"+query if query else ""),headers={"X-Gapi-Key":key,"X-Gapi-Timestamp":str(TS),"X-Gapi-Signature":sig})
def _post(client,key,secret,path,body):
    raw=json.dumps(body).encode(); sig=sign(secret,str(TS),"POST",path,"",raw)
    return client.post(path,content=raw,headers={"X-Gapi-Key":key,"X-Gapi-Timestamp":str(TS),"X-Gapi-Signature":sig,"Content-Type":"application/json"})
def _setup(tmp_path,make_grade):
    store=open_store(str(tmp_path/"h9api.db")); store.create_tenant("ta","A","key_a","a"*64)
    _populate(store,"ta",3,make_grade,"a"); store.enqueue_checked(_sub("ta/pending0"),tenant_id="ta",content_hash="hp")
    return store
def test_h9_malformed_cursor_400(tmp_path,make_grade):
    s=_setup(tmp_path,make_grade); c=TestClient(_app(s)); assert _get(c,"key_a","a"*64,"/v1/grades","cursor=abcd").status_code==400; s.close()
def test_h9_limit_over_5000_rejected(tmp_path,make_grade):
    s=_setup(tmp_path,make_grade); c=TestClient(_app(s)); assert _get(c,"key_a","a"*64,"/v1/grades","limit=5001").status_code==400; s.close()
def test_h9_pagination_and_empty_page_echo(tmp_path,make_grade):
    s=_setup(tmp_path,make_grade); c=TestClient(_app(s))
    b1=_get(c,"key_a","a"*64,"/v1/grades","limit=2").json()
    assert len(b1["grades"])==2 and b1["has_more"] is True and all("/" not in g["submission_id"] for g in b1["grades"])
    b2=_get(c,"key_a","a"*64,"/v1/grades",f"cursor={b1['next']}&limit=2").json()
    assert len(b2["grades"])==1 and b2["has_more"] is False
    b3=_get(c,"key_a","a"*64,"/v1/grades",f"cursor={b2['next']}&limit=2").json()
    assert b3["grades"]==[] and b3["has_more"] is False and b3["next"]==b2["next"]; s.close()
def test_h9_lookup_grades_pending_unknown(tmp_path,make_grade):
    s=_setup(tmp_path,make_grade); c=TestClient(_app(s))
    b=_post(c,"key_a","a"*64,"/v1/grades/lookup",{"submission_ids":["a0","a1","pending0","nope"]}).json()
    assert sorted(g["submission_id"] for g in b["grades"])==["a0","a1"] and b["pending"]==["pending0"] and b["unknown"]==["nope"]; s.close()
def test_h9_lookup_not_shadowed_by_id_route(tmp_path,make_grade):
    s=_setup(tmp_path,make_grade); c=TestClient(_app(s))
    r=_post(c,"key_a","a"*64,"/v1/grades/lookup",{"submission_ids":["a0"]}); assert r.status_code==200 and len(r.json()["grades"])==1; s.close()
@pytest.mark.postgres
@pytest.mark.skipif(not os.environ.get("GAPI_TEST_PG_URL"), reason="needs GAPI_TEST_PG_URL")
def test_h9_pg_pagination(make_grade):
    store=open_store(os.environ["GAPI_TEST_PG_URL"])
    try:
        with store.conn.cursor() as cur: cur.execute("TRUNCATE submissions, grades, tenants RESTART IDENTITY CASCADE")
        store.conn.commit(); store.create_tenant("ta","A","ka","a"*64); _populate(store,"ta",50,make_grade,"a")
        seen,after=[],None
        while True:
            page=store.grades_page("ta",after=after,limit=10)
            if not page: break
            seen.extend(g.submission_id for _,g in page); after=(page[-1][0],page[-1][1].submission_id)
        assert len(seen)==50 and len(set(seen))==50
    finally: store.close()