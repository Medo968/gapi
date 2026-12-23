import pytest
import re
from gapi.llm import LLMError, LLMReply, TokenUsage
from gapi.schema import Submission
from gapi.store import SqliteStore, apply_migrations
from gapi.worker import run_once, loop

pytestmark = pytest.mark.synthetic

def _dash_reply(prompt):
    lines = re.findall(r"^(\d+)\|", prompt, re.MULTILINE)
    return LLMReply(text="\n".join(f"{i}|-" for i in lines), model="mock", provider="mock", usage=TokenUsage(total_tokens=10))

class _Always503Client:
    def __init__(self):
        self.calls = 0
    def complete(self, prompt):
        self.calls += 1
        raise LLMError("outage", status=503)

def _setup(tmp_path, n=100):
    db = tmp_path / "gapi.db"
    store = SqliteStore(str(db))
    apply_migrations(store.conn)
    for i in range(n):
        store.enqueue(Submission(submission_id=f"S{i:03d}", student_id="STU", question_id="Q1", answer=f"ans {i}"))
    return store

def test_k2_outage_stays_pending(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    for n in (1, 5, 30, 40, 100):
        for c in (1, 4):
            store = _setup(tmp_path, n=n)
            client = _Always503Client()
            stats = run_once(store, {"Q1": q}, lambda _q: client, model="mock", provider="mock", concurrency=c, breaker_fails=5)
            assert stats.outage is True
            assert len(store.pending()) == n
            for i in range(n):
                assert store.get_attempts(f"S{i:03d}") == 0
