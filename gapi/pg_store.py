"""Phase 2 task 16 - Postgres store.

PgStore implements SubmissionStore; PgCacheStore implements CacheStore; both
share one psycopg 3 connection.

Same logical schema as the SQLite store (gapi/store.py) but real Postgres types
(BIGSERIAL, TIMESTAMPTZ, JSONB). Behaviour-compatible, not byte-identical: the
app-level queries are the same and psycopg 3 returns JSONB columns as native
Python lists/dicts, so no json.loads/loads needed on reads.

Requires: psycopg[binary]>=3.1. Tests: pytest -m postgres (see tests/test_pg_store.py).
"""

from __future__ import annotations

import threading

from psycopg.types.json import Jsonb

from .schema import Grade, Submission
from .tenants import Tenant, tenant_from_row, _UNSET

# H8: fixed 64-bit key for the session-level single-worker advisory lock.
WORKER_LOCK_KEY = 0x47415049574F524B


PG_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS submissions (
        id BIGSERIAL PRIMARY KEY,
        submission_id TEXT NOT NULL UNIQUE,
        student_id TEXT NOT NULL,
        question_id TEXT NOT NULL,
        answer TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        received_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_submissions_status ON submissions(status)",
    "CREATE INDEX IF NOT EXISTS idx_submissions_q_status "
    "ON submissions(question_id, status)",
    """
    CREATE TABLE IF NOT EXISTS grades (
        submission_id TEXT PRIMARY KEY,
        item_ids JSONB NOT NULL,
        score DOUBLE PRECISION NOT NULL,
        max_score DOUBLE PRECISION NOT NULL,
        reason TEXT NOT NULL,
        tier INTEGER NOT NULL,
        status TEXT NOT NULL,
        flags JSONB NOT NULL,
        model TEXT NOT NULL,
        provider TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        rubric_version TEXT NOT NULL,
        graded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS cache_entries (
        key TEXT PRIMARY KEY,
        hash_form TEXT NOT NULL,
        grade_json JSONB NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
)


def _migration_2_pg(cur) -> None:
    cur.execute(
        "CREATE TABLE IF NOT EXISTS tenants ("
        "tenant_id TEXT PRIMARY KEY, name TEXT NOT NULL, "
        "key_id TEXT UNIQUE NOT NULL, secret TEXT NOT NULL, "
        "paused BOOLEAN NOT NULL DEFAULT false, "
        "created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
    )
    cur.execute("ALTER TABLE submissions ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'")
    cur.execute("ALTER TABLE submissions ADD COLUMN IF NOT EXISTS content_hash TEXT")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_submissions_tenant ON submissions(tenant_id)")


def _migration_3_pg(cur) -> None:
    cur.execute("ALTER TABLE tenants ADD COLUMN IF NOT EXISTS rate_per_s REAL")
    cur.execute("ALTER TABLE tenants ADD COLUMN IF NOT EXISTS burst INTEGER")
    cur.execute("ALTER TABLE tenants ADD COLUMN IF NOT EXISTS daily_answer_limit INTEGER")
    cur.execute("ALTER TABLE tenants ADD COLUMN IF NOT EXISTS daily_char_limit INTEGER")
    cur.execute(
        "CREATE TABLE IF NOT EXISTS tenant_usage ("
        "tenant_id TEXT NOT NULL, day TEXT NOT NULL, "
        "answers INTEGER NOT NULL DEFAULT 0, chars INTEGER NOT NULL DEFAULT 0, "
        "PRIMARY KEY (tenant_id, day))"
    )


def _migration_4_pg(cur) -> None:
    cur.execute("ALTER TABLE submissions ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 0")


def _migration_5_pg(cur) -> None:
    cur.execute("SELECT to_regclass('public.grades')")
    if cur.fetchone()[0] is not None:
        cur.execute("CREATE INDEX IF NOT EXISTS idx_grades_graded_at ON grades(graded_at, submission_id)")

def _migration_6_pg(cur) -> None:
    cur.execute("ALTER TABLE tenants ADD COLUMN IF NOT EXISTS webhook_url TEXT")
    cur.execute(
        "CREATE TABLE IF NOT EXISTS webhook_outbox ("
        "id BIGSERIAL PRIMARY KEY, "
        "tenant_id TEXT NOT NULL, "
        "payload TEXT NOT NULL, "
        "created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), "
        "attempts INTEGER NOT NULL DEFAULT 0, "
        "next_attempt_at TIMESTAMPTZ, "
        "delivered_at TIMESTAMPTZ, "
        "dead BOOLEAN NOT NULL DEFAULT false, "
        "last_error TEXT)"
    )


def _migration_7_pg(cur) -> None:
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_submissions_pending "
        "ON submissions (question_id, id) WHERE status = 'pending'"
    )


def _migration_8_pg(cur) -> None:
    cur.execute(
        "CREATE TABLE IF NOT EXISTS exam_boxes ("
        "tenant_id TEXT NOT NULL, "
        "exam_id TEXT NOT NULL, "
        "config_json JSONB NOT NULL, "
        "updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), "
        "PRIMARY KEY (tenant_id, exam_id))"
    )


def _migration_9_pg(cur) -> None:
    cur.execute(
        "CREATE TABLE IF NOT EXISTS questions ("
        "tenant_id TEXT NOT NULL, "
        "question_id TEXT NOT NULL, "
        "exam_id TEXT NOT NULL, "
        "rubric_version TEXT NOT NULL, "
        "question_json JSONB NOT NULL, "
        "updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), "
        "PRIMARY KEY (tenant_id, question_id))"
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_questions_tenant_exam "
        "ON questions(tenant_id, exam_id)"
    )


def _migration_10_pg(cur) -> None:
    """Task 9: persistent overrides + submissions.hash_form for backfill.
    See gapi/store.py::_migration_10_sqlite for the design note."""
    cur.execute("ALTER TABLE submissions ADD COLUMN hash_form TEXT")
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_submissions_q_hash "
        "ON submissions(question_id, hash_form) WHERE hash_form IS NOT NULL"
    )
    cur.execute(
        "CREATE TABLE IF NOT EXISTS overrides ("
        "override_id BIGSERIAL PRIMARY KEY, "
        "tenant_id TEXT NOT NULL, "
        "exam_id TEXT NOT NULL, "
        "question_id TEXT NOT NULL, "
        "rubric_version TEXT NOT NULL, "
        "answer_hash TEXT NOT NULL, "
        "cache_key TEXT NOT NULL, "
        "old_item_ids JSONB, "
        "new_item_ids JSONB NOT NULL, "
        "teacher_id TEXT NOT NULL, "
        "reason TEXT NOT NULL, "
        "created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), "
        "backfill_status TEXT NOT NULL DEFAULT 'pending', "
        "backfill_progress INTEGER NOT NULL DEFAULT 0, "
        "backfill_total INTEGER, "
        "backfill_completed_at TIMESTAMPTZ)"
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_overrides_lookup "
        "ON overrides(tenant_id, question_id, answer_hash)"
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_overrides_backfill "
        "ON overrides(backfill_status)"
    )


def _migration_11_pg(cur) -> None:
    """Task 6A: system_state, admin_audit_log, and provider_health tables."""
    cur.execute(
        "CREATE TABLE IF NOT EXISTS system_state ("
        "key TEXT PRIMARY KEY, "
        "value TEXT NOT NULL, "
        "updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
    )
    cur.execute(
        "INSERT INTO system_state (key, value) VALUES ('global_paused', 'false') "
        "ON CONFLICT (key) DO NOTHING"
    )
    cur.execute(
        "CREATE TABLE IF NOT EXISTS admin_audit_log ("
        "id BIGSERIAL PRIMARY KEY, "
        "actor TEXT NOT NULL, "
        "action TEXT NOT NULL, "
        "target_type TEXT NOT NULL, "
        "target_id TEXT NOT NULL, "
        "tenant_id TEXT, "
        "before_json JSONB, "
        "after_json JSONB, "
        "notes TEXT, "
        "created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_created ON admin_audit_log(created_at DESC)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_tenant ON admin_audit_log(tenant_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_action ON admin_audit_log(action)")
    cur.execute(
        "CREATE TABLE IF NOT EXISTS provider_health ("
        "provider TEXT PRIMARY KEY, "
        "breaker_state TEXT NOT NULL DEFAULT 'closed', "
        "consecutive_failures INTEGER NOT NULL DEFAULT 0, "
        "last_error_at TIMESTAMPTZ, "
        "last_error_message TEXT, "
        "updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
    )


def _migration_12_pg(cur) -> None:
    """Task 8: durable queue claims and dead-letter table."""
    cur.execute(
        "CREATE TABLE IF NOT EXISTS queue_claims ("
        "submission_id TEXT PRIMARY KEY, "
        "worker_id TEXT NOT NULL, "
        "claimed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), "
        "expires_at TIMESTAMPTZ NOT NULL)"
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_claims_expires ON queue_claims(expires_at)")
    cur.execute(
        "CREATE TABLE IF NOT EXISTS dead_letter_submissions ("
        "id BIGSERIAL PRIMARY KEY, "
        "submission_id TEXT NOT NULL, "
        "question_id TEXT NOT NULL, "
        "tenant_id TEXT, "
        "attempts INTEGER NOT NULL, "
        "last_flags JSONB NOT NULL, "
        "reason TEXT NOT NULL, "
        "created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
    )


def _migration_13_pg(cur) -> None:
    """Task 11: student_result_tokens table (stores sha256 token_hash only)."""
    cur.execute(
        "CREATE TABLE IF NOT EXISTS student_result_tokens ("
        "token_hash TEXT PRIMARY KEY, "
        "submission_id TEXT NOT NULL, "
        "tenant_id TEXT NOT NULL, "
        "student_id TEXT NOT NULL, "
        "exam_id TEXT NOT NULL, "
        "question_id TEXT NOT NULL, "
        "issued_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), "
        "expires_at TIMESTAMPTZ NOT NULL, "
        "revoked_at TIMESTAMPTZ, "
        "used_count INTEGER NOT NULL DEFAULT 0, "
        "last_used_at TIMESTAMPTZ)"
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_srt_submission ON student_result_tokens(submission_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_srt_expires ON student_result_tokens(expires_at)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_srt_tenant_student ON student_result_tokens(tenant_id, student_id)")


def _migration_14_pg(cur) -> None:
    """Task 11: per-exam daily token usage table."""
    cur.execute(
        "CREATE TABLE IF NOT EXISTS exam_token_usage ("
        "tenant_id TEXT NOT NULL, "
        "exam_id TEXT NOT NULL, "
        "day TEXT NOT NULL, "
        "tokens_used INTEGER NOT NULL DEFAULT 0, "
        "last_updated TIMESTAMPTZ NOT NULL DEFAULT NOW(), "
        "PRIMARY KEY (tenant_id, exam_id, day))"
    )


def _migration_15_pg(cur) -> None:
    """Per-exam token breakdown columns (input, cached input, output, reasoning)."""
    for col in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens", "reasoning_tokens"):
        cur.execute(
            f"ALTER TABLE exam_token_usage ADD COLUMN IF NOT EXISTS {col} INTEGER NOT NULL DEFAULT 0"
        )


def _migration_16_pg(cur) -> None:
    """Composite index for direct exam/student grade aggregation (eliminates N+1 scan)."""
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_submissions_tenant_student_q "
        "ON submissions(tenant_id, student_id, question_id)"
    )


PG_MIGRATIONS = (
    (1, PG_SCHEMA_STATEMENTS),
    (2, _migration_2_pg),
    (3, _migration_3_pg),
    (4, _migration_4_pg),
    (5, _migration_5_pg),
    (6, _migration_6_pg),
    (7, _migration_7_pg),
    (8, _migration_8_pg),
    (9, _migration_9_pg),
    (10, _migration_10_pg),
    (11, _migration_11_pg),
    (12, _migration_12_pg),
    (13, _migration_13_pg),
    (14, _migration_14_pg),
    (15, _migration_15_pg),
    (16, _migration_16_pg),
)

_PG_SCHEMA_MIGRATIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS schema_migrations ("
    "version INTEGER PRIMARY KEY, "
    "applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
)


def apply_pg_migrations(conn) -> None:
    """Idempotent migration runner (psycopg 3). Each migration runs in one
    transaction; a failure rolls it back and leaves the version unchanged. A
    pre-migration database is recorded at version 1 without recreating anything.
    """
    with conn.cursor() as cur:
        cur.execute(_PG_SCHEMA_MIGRATIONS_DDL)
        cur.execute("SELECT version FROM schema_migrations")
        applied = {r[0] for r in cur.fetchall()}
        if not applied:
            cur.execute("SELECT to_regclass('public.submissions')")
            legacy = cur.fetchone()[0] is not None
            if legacy:
                cur.execute("INSERT INTO schema_migrations (version) VALUES (1)")
                applied.add(1)
    conn.commit()
    for version, statements in PG_MIGRATIONS:
        if version in applied:
            continue
        try:
            with conn.cursor() as cur:
                if callable(statements):
                    statements(cur)
                else:
                    for stmt in statements:
                        cur.execute(stmt)
                cur.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
            conn.commit()
        except Exception:
            conn.rollback()
            raise


class PgStore:
    """SubmissionStore backed by a psycopg 3 connection."""

    def __init__(self, conn=None, *, dsn: str | None = None,
                 per_thread: bool = False, connect_fn=None) -> None:
        """One shared connection by default (worker: PgCacheStore shares it).

        per_thread=True (API): each thread lazily gets its own connection,
        created from the saved DSN via connect_fn(dsn) (default psycopg.connect).
        The connection passed here belongs to the constructing thread; pass
        conn=None to create every connection lazily. All connections are
        tracked in a locked list so close() closes them all. A closed
        per-thread connection is replaced on next use.
        """
        if dsn is not None:
            self._dsn = dsn
        else:
            try:
                self._dsn = conn.info.dsn
            except Exception:
                self._dsn = None
        self._per_thread = bool(per_thread)
        self._connect_fn = connect_fn
        self._conn = None            # shared connection (per_thread=False)
        self._local = None           # threading.local (per_thread=True)
        self._all_conns: list = []
        self._conns_lock = threading.Lock()
        if self._per_thread:
            self._local = threading.local()
            if conn is not None:
                self._local.conn = conn
                with self._conns_lock:
                    self._all_conns.append(conn)
        else:
            self._conn = conn

    def _new_conn(self):
        """Open one connection via connect_fn(dsn) or psycopg against the DSN."""
        if self._connect_fn is not None:
            return self._connect_fn(self._dsn)
        if not self._dsn:
            raise RuntimeError("PgStore: no DSN available to open a connection")
        import psycopg
        # prepare_threshold=None disables client-side prepared statements for
        # compatibility with PgBouncer transaction pooling (POOL_MODE=transaction).
        return psycopg.connect(self._dsn, autocommit=False, prepare_threshold=None)

    @property
    def conn(self):
        """The calling thread's connection (per_thread) or the shared one."""
        if not self._per_thread:
            return self._conn
        conn = getattr(self._local, "conn", None)
        if conn is None or getattr(conn, "closed", False):
            conn = self._new_conn()
            self._local.conn = conn
            with self._conns_lock:
                self._all_conns.append(conn)
        return conn

    def close(self) -> None:
        if not self._per_thread:
            self._conn.close()
            return
        with self._conns_lock:
            conns, self._all_conns = self._all_conns, []
        for c in conns:
            try:
                c.close()
            except Exception:
                pass

    def reconnect(self) -> None:
        """Close the calling thread's connection and open a fresh one against
        the saved DSN. With per_thread, other threads keep their connections.
        """
        if not self._dsn and self._connect_fn is None:
            raise RuntimeError("PgStore.reconnect: no DSN available")
        if self._per_thread:
            old = getattr(self._local, "conn", None)
        else:
            old = self._conn
        try:
            if old is not None:
                old.close()
        except Exception:
            pass
        new = self._new_conn()
        if self._per_thread:
            self._local.conn = new
            with self._conns_lock:
                self._all_conns.append(new)
        else:
            self._conn = new

    def enqueue(self, submission: Submission) -> bool:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO submissions (submission_id, student_id, question_id, answer)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (submission_id) DO NOTHING
                """,
                (submission.submission_id, submission.student_id,
                 submission.question_id, submission.answer),
            )
            inserted = cur.rowcount == 1
        self.conn.commit()
        return inserted

    def enqueue_checked(self, submission: Submission, *, tenant_id: str, content_hash: str | None, day=None, answer_chars=0, max_answers=None, max_chars=None) -> str:
        if day is not None and (max_answers is not None or max_chars is not None):
            if not self._submission_exists(submission.submission_id):
                if self._check_usage(tenant_id, day, answer_chars, max_answers, max_chars):
                    return "daily_limit"
        result = self._enqueue_checked_raw(submission, tenant_id=tenant_id, content_hash=content_hash)
        if result == "accepted" and day is not None:
            self._record_usage(tenant_id, day, answer_chars)
        return result

    def _enqueue_checked_raw(self, submission: Submission, *, tenant_id: str, content_hash: str | None) -> str:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO submissions (submission_id, student_id, question_id, answer, tenant_id, content_hash)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (submission_id) DO NOTHING
                """,
                (submission.submission_id, submission.student_id,
                 submission.question_id, submission.answer, tenant_id, content_hash),
            )
            inserted = cur.rowcount == 1
            if inserted:
                self.conn.commit()
                return "accepted"
            cur.execute(
                "SELECT content_hash FROM submissions WHERE submission_id = %s",
                (submission.submission_id,),
            )
            row = cur.fetchone()
        self.conn.commit()
        stored = row[0] if row else None
        if stored is None or stored == content_hash:
            return "duplicate"
        return "conflict"


    def _check_usage(self, tenant_id, day, answer_chars, max_answers, max_chars):
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO tenant_usage (tenant_id, day, answers, chars) VALUES (%s, %s, 0, 0) "
                "ON CONFLICT (tenant_id, day) DO NOTHING",
                (tenant_id, day)
            )
            cur.execute(
                "SELECT answers, chars FROM tenant_usage WHERE tenant_id = %s AND day = %s FOR UPDATE",
                (tenant_id, day)
            )
            row = cur.fetchone()
        used_a, used_c = (row[0], row[1]) if row else (0, 0)
        if max_answers is not None and used_a >= max_answers:
            return True
        if max_chars is not None and used_c + answer_chars > max_chars:
            return True
        return False

    def _submission_exists(self, submission_id):
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM submissions WHERE submission_id = %s",
                (submission_id,)
            )
            return cur.fetchone() is not None


    def enqueue_many_checked(self, items):
        results = []
        pending_usage: dict[tuple[str, str], list[int]] = {}
        
        tenant_days_with_limits = set()
        parsed_items = []
        for item in items:
            if len(item) == 3:
                sub, tid, ch = item
                day = None; answer_chars = 0; max_answers = None; max_chars = None
            else:
                sub, tid, ch, day, answer_chars, max_answers, max_chars = item
            parsed_items.append((sub, tid, ch, day, answer_chars, max_answers, max_chars))
            if day is not None and (max_answers is not None or max_chars is not None):
                tenant_days_with_limits.add((tid, day))
        
        try:
            with self.conn.cursor() as cur:
                for (tid, day) in sorted(tenant_days_with_limits):
                    cur.execute(
                        "INSERT INTO tenant_usage (tenant_id, day, answers, chars) VALUES (%s, %s, 0, 0) "
                        "ON CONFLICT (tenant_id, day) DO NOTHING",
                        (tid, day)
                    )
                locked_usage = {}
                for (tid, day) in sorted(tenant_days_with_limits):
                    cur.execute(
                        "SELECT answers, chars FROM tenant_usage WHERE tenant_id = %s AND day = %s FOR UPDATE",
                        (tid, day)
                    )
                    row = cur.fetchone()
                    locked_usage[(tid, day)] = [row[0], row[1]] if row else [0, 0]
                    
            for sub, tid, ch, day, answer_chars, max_answers, max_chars in parsed_items:
                limit_reached = False
                if day is not None and (max_answers is not None or max_chars is not None):
                    with self.conn.cursor() as cur:
                        cur.execute("SELECT 1 FROM submissions WHERE submission_id = %s", (sub.submission_id,))
                        exists = cur.fetchone() is not None
                    if not exists:
                        if (tid, day) in locked_usage:
                            used_a, used_c = locked_usage[(tid, day)]
                        else:
                            used_a, used_c = 0, 0
                            
                        if (max_answers is not None and used_a >= max_answers) or (
                            max_chars is not None and used_c + answer_chars > max_chars
                        ):
                            limit_reached = True
                            
                if limit_reached:
                    results.append("daily_limit")
                    continue
                    
                with self.conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO submissions (submission_id, student_id, question_id, answer, tenant_id, content_hash) "
                        "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT(submission_id) DO NOTHING",
                        (sub.submission_id, sub.student_id, sub.question_id, sub.answer, tid, ch),
                    )
                    n = cur.rowcount
                    
                if n == 1:
                    results.append("accepted")
                    if day is not None and (tid, day) in locked_usage:
                        locked_usage[(tid, day)][0] += 1
                        locked_usage[(tid, day)][1] += answer_chars
                    if day is not None:
                        acc = pending_usage.setdefault((tid, day), [0, 0])
                        acc[0] += 1
                        acc[1] += answer_chars
                else:
                    with self.conn.cursor() as cur:
                        cur.execute(
                            "SELECT content_hash FROM submissions WHERE submission_id = %s",
                            (sub.submission_id,),
                        )
                        row = cur.fetchone()
                    stored = row[0] if row else None
                    if stored is None or stored == ch:
                        results.append("duplicate")
                    else:
                        results.append("conflict")
                        
            for (tid, day), (da, dc) in pending_usage.items():
                with self.conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO tenant_usage (tenant_id, day, answers, chars) VALUES (%s, %s, %s, %s) "
                        "ON CONFLICT(tenant_id, day) DO UPDATE SET answers = tenant_usage.answers + EXCLUDED.answers, chars = tenant_usage.chars + EXCLUDED.chars",
                        (tid, day, da, dc),
                    )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return results

    def _record_usage(self, tenant_id, day, chars):
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO tenant_usage (tenant_id, day, answers, chars) VALUES (%s, %s, 1, %s) "
                "ON CONFLICT(tenant_id, day) DO UPDATE SET answers = tenant_usage.answers + 1, chars = tenant_usage.chars + excluded.chars",
                (tenant_id, day, chars)
            )
        self.conn.commit()

    def pending(self, question_id: str | None = None, *,
                limit: int | None = None) -> list[Submission]:
        sql = (
            "SELECT submission_id, student_id, question_id, answer "
            "FROM submissions WHERE status = 'pending'"
        )
        params: list = []
        if question_id is not None:
            sql += " AND question_id = %s"
            params.append(question_id)
        sql += " ORDER BY id ASC"
        if limit is not None:
            sql += " LIMIT %s"
            params.append(int(limit))
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [
            Submission(
                submission_id=r[0], student_id=r[1],
                question_id=r[2], answer=r[3],
            )
            for r in rows
        ]

    def pending_grouped(self, *, limit: int | None = None) -> dict[str, list[Submission]]:
        grouped: dict[str, list[Submission]] = {}
        for sub in self.pending(limit=limit):
            grouped.setdefault(sub.question_id, []).append(sub)
        return grouped

    def save_grade(self, grade: Grade) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO grades
                    (submission_id, item_ids, score, max_score, reason, tier,
                     status, flags, model, provider, prompt_version, rubric_version)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (submission_id) DO UPDATE SET
                    item_ids = EXCLUDED.item_ids,
                    score = EXCLUDED.score,
                    max_score = EXCLUDED.max_score,
                    reason = EXCLUDED.reason,
                    tier = EXCLUDED.tier,
                    status = EXCLUDED.status,
                    flags = EXCLUDED.flags,
                    model = EXCLUDED.model,
                    provider = EXCLUDED.provider,
                    prompt_version = EXCLUDED.prompt_version,
                    rubric_version = EXCLUDED.rubric_version,
                    graded_at = NOW()
                """,
                (
                    grade.submission_id,
                    Jsonb(list(grade.item_ids)),
                    grade.score,
                    grade.max_score,
                    grade.reason,
                    grade.tier,
                    grade.status,
                    Jsonb(list(grade.flags)),
                    grade.model,
                    grade.provider,
                    grade.prompt_version,
                    grade.rubric_version,
                ),
            )
            cur.execute(
                "UPDATE submissions SET status = %s WHERE submission_id = %s",
                (grade.status, grade.submission_id),
            )
        self.conn.commit()

    def get_grade(self, submission_id: str) -> Grade | None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT submission_id, item_ids, score, max_score, reason, tier,
                       status, flags, model, provider, prompt_version, rubric_version
                FROM grades WHERE submission_id = %s
                """,
                (submission_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return Grade(
            submission_id=row[0],
            item_ids=list(row[1]),
            score=row[2],
            max_score=row[3],
            reason=row[4],
            tier=row[5],
            status=row[6],
            flags=list(row[7]),
            model=row[8],
            provider=row[9],
            prompt_version=row[10],
            rubric_version=row[11],
        )

    def get_status(self, submission_id: str) -> str | None:
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT status FROM submissions WHERE submission_id = %s",
                (submission_id,),
            )
            row = cur.fetchone()
        return row[0] if row else None

    def ping(self) -> bool:
        try:
            with self.conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            return True
        except Exception:
            return False

    def create_tenant(self, tenant_id: str, name: str, key_id: str, secret: str) -> Tenant:
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO tenants (tenant_id, name, key_id, secret, paused) VALUES (%s, %s, %s, %s, false)",
                (tenant_id, name, key_id, secret),
            )
        self.conn.commit()
        return self.get_tenant(tenant_id)

    def get_tenant(self, tenant_id: str) -> Tenant | None:
        with self.conn.cursor() as cur:
            cur.execute("SELECT tenant_id, name, key_id, secret, paused, created_at, rate_per_s, burst, daily_answer_limit, daily_char_limit FROM tenants WHERE tenant_id = %s", (tenant_id,))
            row = cur.fetchone()
        return tenant_from_row(row) if row else None

    def get_tenant_by_key(self, key_id: str) -> Tenant | None:
        with self.conn.cursor() as cur:
            cur.execute("SELECT tenant_id, name, key_id, secret, paused, created_at, rate_per_s, burst, daily_answer_limit, daily_char_limit FROM tenants WHERE key_id = %s", (key_id,))
            row = cur.fetchone()
        return tenant_from_row(row) if row else None

    def list_tenants(self) -> list[Tenant]:
        with self.conn.cursor() as cur:
            cur.execute("SELECT tenant_id, name, key_id, secret, paused, created_at, rate_per_s, burst, daily_answer_limit, daily_char_limit FROM tenants ORDER BY tenant_id")
            rows = cur.fetchall()
        return [tenant_from_row(r) for r in rows]

    def set_tenant_paused(self, tenant_id: str, paused: bool) -> None:
        with self.conn.cursor() as cur:
            cur.execute("UPDATE tenants SET paused = %s WHERE tenant_id = %s", (bool(paused), tenant_id))
            n = cur.rowcount
        self.conn.commit()
        if n == 0:
            raise KeyError(tenant_id)

    def rotate_tenant_secret(self, tenant_id: str, new_secret: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute("UPDATE tenants SET secret = %s WHERE tenant_id = %s", (new_secret, tenant_id))
            n = cur.rowcount
        self.conn.commit()
        if n == 0:
            raise KeyError(tenant_id)

    def set_tenant_limits(self, tenant_id: str, *,
                          rate_per_s=_UNSET, burst=_UNSET,
                          daily_answer_limit=_UNSET, daily_char_limit=_UNSET) -> None:
        sets = []
        params = []
        if rate_per_s is not _UNSET:
            if rate_per_s is not None and rate_per_s < 0:
                raise ValueError("rate_per_s must be >= 0")
            sets.append("rate_per_s = %s")
            params.append(rate_per_s)
        if burst is not _UNSET:
            if burst is not None and burst < 1:
                raise ValueError("burst must be >= 1")
            sets.append("burst = %s")
            params.append(burst)
        if daily_answer_limit is not _UNSET:
            if daily_answer_limit is not None and daily_answer_limit < 0:
                raise ValueError("daily_answer_limit must be >= 0")
            sets.append("daily_answer_limit = %s")
            params.append(daily_answer_limit)
        if daily_char_limit is not _UNSET:
            if daily_char_limit is not None and daily_char_limit < 0:
                raise ValueError("daily_char_limit must be >= 0")
            sets.append("daily_char_limit = %s")
            params.append(daily_char_limit)
        if not sets:
            return
        params.append(tenant_id)
        with self.conn.cursor() as cur:
            cur.execute(
                "UPDATE tenants SET " + ", ".join(sets) + " WHERE tenant_id = %s",
                params)
            n = cur.rowcount
        self.conn.commit()
        if n == 0:
            raise KeyError(tenant_id)


    # ---- H8 ----
    def pending_page(self, question_id, *, limit, after_id=0, exclude_tenants=()):
        sql = ("SELECT id, submission_id, student_id, question_id, answer "
               "FROM submissions WHERE status = 'pending' AND question_id = %s AND id > %s")
        params = [question_id, int(after_id)]
        if exclude_tenants:
            sql += " AND tenant_id NOT IN (" + ",".join("%s" for _ in exclude_tenants) + ")"
            params.extend(exclude_tenants)
        sql += " ORDER BY id ASC LIMIT %s FOR UPDATE SKIP LOCKED"
        params.append(int(limit))
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [(r[0], Submission(submission_id=r[1], student_id=r[2],
                                  question_id=r[3], answer=r[4])) for r in rows]

    def pending_question_ids(self):
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT question_id FROM submissions WHERE status = 'pending' "
                "ORDER BY question_id"
            )
            rows = cur.fetchall()
        return [r[0] for r in rows]

    def count_pending(self, question_id):
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM submissions WHERE status = 'pending' AND question_id = %s",
                (question_id,),
            )
            row = cur.fetchone()
        return int(row[0])

    def save_grades(self, grades):
        grades = list(grades)
        if not grades:
            return
        try:
            with self.conn.cursor() as cur:
                for g in grades:
                    cur.execute(
                        """INSERT INTO grades
                            (submission_id, item_ids, score, max_score, reason, tier,
                             status, flags, model, provider, prompt_version, rubric_version)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (submission_id) DO UPDATE SET
                            item_ids = EXCLUDED.item_ids, score = EXCLUDED.score,
                            max_score = EXCLUDED.max_score, reason = EXCLUDED.reason,
                            tier = EXCLUDED.tier, status = EXCLUDED.status,
                            flags = EXCLUDED.flags, model = EXCLUDED.model,
                            provider = EXCLUDED.provider, prompt_version = EXCLUDED.prompt_version,
                            rubric_version = EXCLUDED.rubric_version, graded_at = NOW()""",
                        (g.submission_id, Jsonb(list(g.item_ids)), g.score, g.max_score,
                         g.reason, g.tier, g.status, Jsonb(list(g.flags)), g.model,
                         g.provider, g.prompt_version, g.rubric_version),
                    )
                    cur.execute(
                        "UPDATE submissions SET status = %s WHERE submission_id = %s",
                        (g.status, g.submission_id),
                    )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def bump_attempts(self, submission_ids):
        ids = list(submission_ids)
        if not ids:
            return {}
        out = {}
        try:
            with self.conn.cursor() as cur:
                for sid in ids:
                    cur.execute(
                        "UPDATE submissions SET attempts = attempts + 1 "
                        "WHERE submission_id = %s RETURNING attempts", (sid,),
                    )
                    row = cur.fetchone()
                    if row is not None:
                        out[sid] = row[0]
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return out

    def get_attempts(self, submission_id):
        with self.conn.cursor() as cur:
            cur.execute("SELECT attempts FROM submissions WHERE submission_id = %s", (submission_id,))
            row = cur.fetchone()
        return row[0] if row else 0

    def paused_tenants(self):
        with self.conn.cursor() as cur:
            cur.execute("SELECT tenant_id FROM tenants WHERE paused = true")
            rows = cur.fetchall()
        return [r[0] for r in rows]

    def try_acquire_worker_lock(self):
        with self.conn.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(%s)", (WORKER_LOCK_KEY,))
            ok = cur.fetchone()[0]
        self.conn.commit()
        return bool(ok)


    # ---- H9 ----
    def grades_page(self, tenant_id, *, after=None, limit=1000):
        sql = ("SELECT g.submission_id, g.item_ids, g.score, g.max_score, g.reason, g.tier, "
               "g.status, g.flags, g.model, g.provider, g.prompt_version, g.rubric_version, g.graded_at "
               "FROM grades g JOIN submissions s ON g.submission_id = s.submission_id "
               "WHERE s.tenant_id = %s")
        params = [tenant_id]
        if after is not None:
            sql += " AND (g.graded_at, g.submission_id) > (%s::timestamptz, %s)"
            params.extend([after[0], after[1]])
        sql += " ORDER BY g.graded_at ASC, g.submission_id ASC LIMIT %s"
        params.append(int(limit))
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [(str(r[12]), Grade(submission_id=r[0], item_ids=list(r[1]), score=r[2],
                                   max_score=r[3], reason=r[4], tier=r[5], status=r[6],
                                   flags=list(r[7]), model=r[8], provider=r[9],
                                   prompt_version=r[10], rubric_version=r[11])) for r in rows]

    def grades_lookup(self, tenant_id, submission_ids):
        ids = list(submission_ids)
        if not ids:
            return {}
        ph = ",".join("%s" for _ in ids)
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT s.submission_id, g.item_ids, g.score, g.max_score, g.reason, g.tier, "
                "g.status, g.flags, g.model, g.provider, g.prompt_version, g.rubric_version "
                "FROM submissions s LEFT JOIN grades g ON s.submission_id = g.submission_id "
                f"WHERE s.tenant_id = %s AND s.submission_id IN ({ph})",
                [tenant_id] + ids)
            rows = cur.fetchall()
        out = {}
        for r in rows:
            if r[1] is None:
                out[r[0]] = None
            else:
                out[r[0]] = Grade(submission_id=r[0], item_ids=list(r[1]), score=r[2],
                                  max_score=r[3], reason=r[4], tier=r[5], status=r[6],
                                  flags=list(r[7]), model=r[8], provider=r[9],
                                  prompt_version=r[10], rubric_version=r[11])
        return out

    # ---- H10 ----
    def set_tenant_webhook(self, tenant_id, url):
        with self.conn.cursor() as cur:
            cur.execute("UPDATE tenants SET webhook_url = %s WHERE tenant_id = %s", (url, tenant_id))
            n = cur.rowcount
        self.conn.commit()
        if n == 0:
            raise KeyError(tenant_id)

    def get_tenant_webhook(self, tenant_id):
        with self.conn.cursor() as cur:
            cur.execute("SELECT webhook_url FROM tenants WHERE tenant_id = %s", (tenant_id,))
            row = cur.fetchone()
        return row[0] if row else None

    def enqueue_webhook_event(self, tenant_id, payload, now_iso):
        is_student_event = '"student_exam_completed"' in (payload or "")
        with self.conn.cursor() as cur:
            if not is_student_event:
                cur.execute(
                    "SELECT 1 FROM webhook_outbox WHERE tenant_id = %s AND delivered_at IS NULL AND attempts = 0 "
                    "AND payload NOT LIKE %s",
                    (tenant_id, '%"student_exam_completed"%'))
                if cur.fetchone() is not None:
                    self.conn.commit()
                    return None
            cur.execute(
                "INSERT INTO webhook_outbox (tenant_id, payload, attempts, next_attempt_at, dead) "
                "VALUES (%s, %s, 0, %s, false) RETURNING id", (tenant_id, payload, now_iso))
            eid = cur.fetchone()[0]
        self.conn.commit()
        return eid

    def webhook_due(self, now_iso, limit=100):
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT id, tenant_id, payload, attempts FROM webhook_outbox "
                "WHERE delivered_at IS NULL AND dead = false AND next_attempt_at <= %s "
                "ORDER BY next_attempt_at, id LIMIT %s", (now_iso, int(limit)))
            rows = cur.fetchall()
        return [{"id": r[0], "tenant_id": r[1], "payload": r[2], "attempts": r[3]} for r in rows]

    def webhook_mark_delivered(self, event_id, now_iso):
        with self.conn.cursor() as cur:
            cur.execute("UPDATE webhook_outbox SET delivered_at = %s WHERE id = %s", (now_iso, event_id))
        self.conn.commit()

    def webhook_mark_failed(self, event_id, attempts, next_attempt_at, last_error, dead):
        with self.conn.cursor() as cur:
            cur.execute(
                "UPDATE webhook_outbox SET attempts = %s, next_attempt_at = %s, last_error = %s, dead = %s WHERE id = %s",
                (attempts, next_attempt_at, last_error, bool(dead), event_id))
        self.conn.commit()

    # ---- GAPISP v2.0 Task 3: Exam Box configs ----
    def upsert_exam_box(self, config):
        from .exam_box import ExamBoxConfig
        cfg = config if isinstance(config, ExamBoxConfig) else ExamBoxConfig.model_validate(config)
        cfg = cfg.with_updated_timestamp()
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO exam_boxes (tenant_id, exam_id, config_json, updated_at) "
                "VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, exam_id) DO UPDATE SET "
                "config_json = EXCLUDED.config_json, updated_at = EXCLUDED.updated_at",
                (cfg.tenant_id, cfg.exam_id, Jsonb(cfg.model_dump(mode="json")), cfg.updated_at),
            )
        self.conn.commit()
        return cfg

    def get_exam_box(self, tenant_id: str, exam_id: str):
        from .exam_box import ExamBoxConfig
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT config_json, updated_at FROM exam_boxes WHERE tenant_id = %s AND exam_id = %s",
                (tenant_id, exam_id),
            )
            row = cur.fetchone()
        if row is None:
            return None
        data = dict(row[0])
        data["updated_at"] = str(row[1])
        return ExamBoxConfig.model_validate(data)

    def list_exam_boxes(self, tenant_id: str | None = None):
        from .exam_box import ExamBoxConfig
        with self.conn.cursor() as cur:
            if tenant_id is not None:
                cur.execute(
                    "SELECT config_json, updated_at FROM exam_boxes WHERE tenant_id = %s ORDER BY exam_id",
                    (tenant_id,),
                )
            else:
                cur.execute(
                    "SELECT config_json, updated_at FROM exam_boxes ORDER BY tenant_id, exam_id",
                )
            rows = cur.fetchall()
        out = []
        for raw, updated_at in rows:
            data = dict(raw)
            data["updated_at"] = str(updated_at)
            out.append(ExamBoxConfig.model_validate(data))
        return out

    def delete_exam_box(self, tenant_id: str, exam_id: str) -> bool:
        with self.conn.cursor() as cur:
            cur.execute(
                "DELETE FROM exam_boxes WHERE tenant_id = %s AND exam_id = %s",
                (tenant_id, exam_id),
            )
            deleted = cur.rowcount > 0
        self.conn.commit()
        return deleted

    # ---- GAPISP v2.0 Task 4: questions registry ----
    def save_question(self, tenant_id: str, question):
        from .schema import Question as _Q
        if not isinstance(question, _Q):
            question = _Q.model_validate(question)
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO questions (tenant_id, question_id, exam_id, rubric_version, question_json) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, question_id) DO UPDATE SET "
                "exam_id = EXCLUDED.exam_id, "
                "rubric_version = EXCLUDED.rubric_version, "
                "question_json = EXCLUDED.question_json, "
                "updated_at = NOW()",
                (tenant_id, question.question_id, question.exam_id,
                 question.rubric_version, Jsonb(question.model_dump(mode="json"))),
            )
        self.conn.commit()
        return question

    def get_question(self, tenant_id: str, question_id: str):
        from .schema import Question as _Q
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT question_json FROM questions WHERE tenant_id = %s AND question_id = %s",
                (tenant_id, question_id),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return _Q.model_validate(dict(row[0]))

    def list_questions(self, tenant_id: str | None = None, exam_id: str | None = None):
        from .schema import Question as _Q
        sql = "SELECT question_json, tenant_id FROM questions WHERE TRUE"
        params = []
        if tenant_id is not None:
            sql += " AND tenant_id = %s"
            params.append(tenant_id)
        if exam_id is not None:
            sql += " AND exam_id = %s"
            params.append(exam_id)
        sql += " ORDER BY question_id"
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [_Q.model_validate(dict(r[0])).model_copy(update={"tenant_id": r[1]}) for r in rows]

    # ------------------------------------------------- Task 9: overrides ----
    def set_submission_hash_form(self, submission_id: str, hash_form: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                "UPDATE submissions SET hash_form = %s WHERE submission_id = %s",
                (hash_form, submission_id),
            )
        self.conn.commit()

    def set_submission_hash_forms(self, mapping: dict) -> int:
        if not mapping:
            return 0
        count = 0
        with self.conn.cursor() as cur:
            for sid, hf in mapping.items():
                cur.execute(
                    "UPDATE submissions SET hash_form = %s WHERE submission_id = %s",
                    (hf, sid),
                )
                count += cur.rowcount
        self.conn.commit()
        return count

    def save_override(self, record: dict) -> int:
        old_ids = record.get("old_item_ids")
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO overrides (tenant_id, exam_id, question_id, rubric_version, "
                "answer_hash, cache_key, old_item_ids, new_item_ids, teacher_id, reason, "
                "backfill_status, backfill_progress, backfill_total) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "RETURNING override_id",
                (record["tenant_id"], record["exam_id"], record["question_id"],
                 record["rubric_version"], record["answer_hash"], record["cache_key"],
                 Jsonb(old_ids) if old_ids is not None else None,
                 Jsonb(record["new_item_ids"]),
                 record["teacher_id"], record["reason"],
                 record.get("backfill_status", "pending"),
                 record.get("backfill_progress", 0),
                 record.get("backfill_total")),
            )
            oid = cur.fetchone()[0]
        self.conn.commit()
        return oid

    def get_override(self, override_id: int):
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT override_id, tenant_id, exam_id, question_id, rubric_version, "
                "answer_hash, cache_key, old_item_ids, new_item_ids, teacher_id, reason, "
                "created_at, backfill_status, backfill_progress, backfill_total, "
                "backfill_completed_at FROM overrides WHERE override_id = %s",
                (override_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return {
            "override_id": row[0], "tenant_id": row[1], "exam_id": row[2],
            "question_id": row[3], "rubric_version": row[4], "answer_hash": row[5],
            "cache_key": row[6],
            "old_item_ids": row[7] if row[7] is not None else None,
            "new_item_ids": row[8],
            "teacher_id": row[9], "reason": row[10], "created_at": row[11],
            "backfill_status": row[12], "backfill_progress": row[13],
            "backfill_total": row[14], "backfill_completed_at": row[15],
        }

    def list_overrides(self, tenant_id=None, question_id=None, status=None) -> list:
        sql = ("SELECT override_id, tenant_id, exam_id, question_id, rubric_version, "
               "answer_hash, cache_key, old_item_ids, new_item_ids, teacher_id, reason, "
               "created_at, backfill_status, backfill_progress, backfill_total, "
               "backfill_completed_at FROM overrides WHERE TRUE")
        params = []
        if tenant_id is not None:
            sql += " AND tenant_id = %s"
            params.append(tenant_id)
        if question_id is not None:
            sql += " AND question_id = %s"
            params.append(question_id)
        if status is not None:
            sql += " AND backfill_status = %s"
            params.append(status)
        sql += " ORDER BY override_id ASC"
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        out = []
        for r in rows:
            out.append({
                "override_id": r[0], "tenant_id": r[1], "exam_id": r[2],
                "question_id": r[3], "rubric_version": r[4], "answer_hash": r[5],
                "cache_key": r[6],
                "old_item_ids": r[7] if r[7] is not None else None,
                "new_item_ids": r[8],
                "teacher_id": r[9], "reason": r[10], "created_at": r[11],
                "backfill_status": r[12], "backfill_progress": r[13],
                "backfill_total": r[14], "backfill_completed_at": r[15],
            })
        return out

    def update_override_progress(self, override_id: int, *, status: str, progress: int,
                                  total=None, completed_at=None) -> None:
        with self.conn.cursor() as cur:
            if completed_at is not None and total is not None:
                cur.execute(
                    "UPDATE overrides SET backfill_status = %s, backfill_progress = %s, "
                    "backfill_total = %s, backfill_completed_at = %s WHERE override_id = %s",
                    (status, progress, total, completed_at, override_id),
                )
            elif total is not None:
                cur.execute(
                    "UPDATE overrides SET backfill_status = %s, backfill_progress = %s, "
                    "backfill_total = %s WHERE override_id = %s",
                    (status, progress, total, override_id),
                )
            else:
                cur.execute(
                    "UPDATE overrides SET backfill_status = %s, backfill_progress = %s "
                    "WHERE override_id = %s",
                    (status, progress, override_id),
                )
        self.conn.commit()

    def find_grade_submission_ids_for_override(self, tenant_id: str, question_id: str,
                                                rubric_version: str, hash_form: str,
                                                *, after_submission_id=None, limit=1000) -> list:
        """Rows inserted before migration 10 have NULL hash_form and are never
        returned. Backfill any legacy rows manually via a one-off script that
        re-normalizes answers, if needed."""
        sql = ("SELECT g.submission_id FROM grades g "
               "JOIN submissions s ON g.submission_id = s.submission_id "
               "WHERE s.tenant_id = %s AND s.question_id = %s "
               "AND g.rubric_version = %s AND s.hash_form = %s")
        params = [tenant_id, question_id, rubric_version, hash_form]
        if after_submission_id is not None:
            sql += " AND g.submission_id > %s"
            params.append(after_submission_id)
        sql += " ORDER BY g.submission_id ASC LIMIT %s"
        params.append(int(limit))
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [r[0] for r in rows]

    def backfill_grades_batch(self, submission_ids: list, *, new_item_ids: list,
                               new_score: float, new_reason: str) -> int:
        if not submission_ids:
            return 0
        ph = ",".join("%s" for _ in submission_ids)
        with self.conn.cursor() as cur:
            cur.execute(
                "UPDATE grades SET item_ids = %s, score = %s, reason = %s, flags = %s, tier = %s, status = %s "
                "WHERE submission_id IN (%s)" % ("%s", "%s", "%s", "%s", "%s", "%s", ph),
                [Jsonb(list(new_item_ids)), new_score, new_reason, Jsonb(["teacher_override"]), 0, "auto"] + list(submission_ids),
            )
            count = cur.rowcount
            cur.execute(
                "UPDATE submissions SET status = %s WHERE submission_id IN (%s)" % ("%s", ph),
                ["auto"] + list(submission_ids),
            )
        self.conn.commit()
        return count

    # ------------------------------------------------- Task 6A: admin ----
    def get_system_state(self, key: str) -> str | None:
        with self.conn.cursor() as cur:
            cur.execute("SELECT value FROM system_state WHERE key = %s", (key,))
            row = cur.fetchone()
        return row[0] if row else None

    def set_system_state(self, key: str, value: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO system_state (key, value, updated_at) VALUES (%s, %s, NOW()) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()",
                (key, value),
            )
        self.conn.commit()

    def is_global_paused(self) -> bool:
        val = self.get_system_state("global_paused")
        return val is not None and val.lower() == "true"

    def set_global_paused(self, paused: bool) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO system_state (key, value, updated_at) VALUES ('global_paused', %s, NOW()) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()",
                ("true" if paused else "false",),
            )
        self.conn.commit()

    def append_audit_entry(self, *, actor: str, action: str, target_type: str, target_id: str,
                           tenant_id: str | None = None, before: dict | None = None,
                           after: dict | None = None, notes: str | None = None) -> int:
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO admin_audit_log "
                "(actor, action, target_type, target_id, tenant_id, before_json, after_json, notes) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (
                    actor, action, target_type, target_id, tenant_id,
                    Jsonb(before) if before is not None else None,
                    Jsonb(after) if after is not None else None,
                    notes,
                ),
            )
            aid = cur.fetchone()[0]
        self.conn.commit()
        return int(aid)

    def list_audit_entries(self, *, tenant_id: str | None = None, action: str | None = None,
                           target_type: str | None = None, since: str | None = None,
                           limit: int = 100, after_id: int | None = None) -> list[dict]:
        sql = (
            "SELECT id, actor, action, target_type, target_id, tenant_id, "
            "before_json, after_json, notes, created_at FROM admin_audit_log WHERE TRUE"
        )
        params: list = []
        if tenant_id is not None:
            sql += " AND tenant_id = %s"
            params.append(tenant_id)
        if action is not None:
            sql += " AND action = %s"
            params.append(action)
        if target_type is not None:
            sql += " AND target_type = %s"
            params.append(target_type)
        if since is not None:
            sql += " AND created_at >= %s::timestamptz"
            params.append(since)
        if after_id is not None:
            sql += " AND id < %s"
            params.append(int(after_id))
        sql += " ORDER BY id DESC LIMIT %s"
        params.append(int(limit))
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [
            {
                "id": int(r[0]),
                "actor": r[1],
                "action": r[2],
                "target_type": r[3],
                "target_id": r[4],
                "tenant_id": r[5],
                "before": r[6],
                "after": r[7],
                "notes": r[8],
                "created_at": r[9].isoformat() if hasattr(r[9], "isoformat") else str(r[9]),
            }
            for r in rows
        ]

    def upsert_provider_health(self, provider: str, *, breaker_state: str,
                               consecutive_failures: int,
                               last_error_message: str | None = None) -> None:
        is_error = (breaker_state == "open") or (last_error_message is not None)
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO provider_health "
                "(provider, breaker_state, consecutive_failures, last_error_at, last_error_message, updated_at) "
                "VALUES (%s, %s, %s, CASE WHEN %s THEN NOW() ELSE NULL END, %s, NOW()) "
                "ON CONFLICT (provider) DO UPDATE SET "
                "breaker_state = EXCLUDED.breaker_state, "
                "consecutive_failures = EXCLUDED.consecutive_failures, "
                "last_error_at = COALESCE(EXCLUDED.last_error_at, provider_health.last_error_at), "
                "last_error_message = COALESCE(EXCLUDED.last_error_message, provider_health.last_error_message), "
                "updated_at = NOW()",
                (provider, breaker_state, int(consecutive_failures), is_error, last_error_message),
            )
        self.conn.commit()

    def get_provider_health(self, provider: str | None = None) -> list[dict]:
        with self.conn.cursor() as cur:
            if provider is not None:
                cur.execute(
                    "SELECT provider, breaker_state, consecutive_failures, last_error_at, last_error_message, updated_at "
                    "FROM provider_health WHERE provider = %s",
                    (provider,),
                )
            else:
                cur.execute(
                    "SELECT provider, breaker_state, consecutive_failures, last_error_at, last_error_message, updated_at "
                    "FROM provider_health ORDER BY provider ASC",
                )
            rows = cur.fetchall()
        return [
            {
                "provider": r[0],
                "breaker_state": r[1],
                "consecutive_failures": int(r[2]),
                "last_error_at": r[3].isoformat() if hasattr(r[3], "isoformat") else (str(r[3]) if r[3] is not None else None),
                "last_error_message": r[4],
                "updated_at": r[5].isoformat() if hasattr(r[5], "isoformat") else str(r[5]),
            }
            for r in rows
        ]

    def queue_health_summary(self, now_iso: str | None = None) -> dict:
        from datetime import datetime, timedelta, timezone
        from .store import _parse_ts_utc, _percentile_95
        now_dt = _parse_ts_utc(now_iso) if now_iso else datetime.now(timezone.utc)
        cutoff_1m = now_dt - timedelta(seconds=60)
        cutoff_1h = now_dt - timedelta(hours=1)
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM submissions WHERE status = 'pending'")
            pending_total = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM grades")
            graded_total = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM grades WHERE status = 'review'")
            review_total = int(cur.fetchone()[0])
            cur.execute(
                "SELECT question_id, COUNT(*) AS cnt FROM submissions "
                "WHERE status = 'pending' GROUP BY question_id ORDER BY cnt DESC, question_id ASC"
            )
            pq_rows = cur.fetchall()
            cur.execute(
                "SELECT tenant_id, COUNT(*) AS cnt FROM submissions "
                "WHERE status = 'pending' GROUP BY tenant_id ORDER BY cnt DESC, tenant_id ASC"
            )
            pt_rows = cur.fetchall()
            cur.execute("SELECT tier, COUNT(*) FROM grades GROUP BY tier")
            tier_rows = cur.fetchall()
            cur.execute(
                "SELECT COUNT(*) FROM submissions WHERE received_at >= %s",
                (cutoff_1m,),
            )
            recent_1m = int(cur.fetchone()[0])
            cur.execute(
                "SELECT EXTRACT(EPOCH FROM (g.graded_at - s.received_at)) "
                "FROM grades g JOIN submissions s ON g.submission_id = s.submission_id "
                "WHERE g.graded_at >= %s",
                (cutoff_1h,),
            )
            latencies = [max(0.0, float(r[0])) for r in cur.fetchall() if r[0] is not None]
        graded_by_tier = {"0": 0, "1": 0, "2": 0, "3": 0}
        for t, cnt in tier_rows:
            tk = str(t)
            if tk in graded_by_tier:
                graded_by_tier[tk] = int(cnt)
        return {
            "pending_total": pending_total,
            "graded_total": graded_total,
            "review_total": review_total,
            "pending_by_question": [{"question_id": r[0], "count": int(r[1])} for r in pq_rows],
            "pending_by_tenant": [{"tenant_id": r[0], "count": int(r[1])} for r in pt_rows],
            "graded_by_tier": graded_by_tier,
            "submissions_per_sec_1m": recent_1m / 60.0,
            "p95_latency_seconds_1h": _percentile_95(latencies),
        }

    # ------------------------------------------------- Task 6B: teacher ----
    def rollup_summary(self, tenant_id: str, *, exam_id: str | None = None,
                       question_id: str | None = None) -> dict:
        # materialize into rollup tables when latency becomes an issue; Task 8 Redis may take this over.
        from .store import FAILED_FLAGS
        exam_map = {q.question_id: q.exam_id for q in self.list_questions(tenant_id=tenant_id)}
        allowed_qids: set[str] | None = None
        if exam_id is not None:
            allowed_qids = {q.question_id for q in self.list_questions(tenant_id=tenant_id, exam_id=exam_id)}
            if not allowed_qids:
                return {
                    "total_submissions": 0, "queued": 0, "graded": 0,
                    "in_review": 0, "failed": 0, "by_question": [],
                }
        sql = (
            "SELECT s.submission_id, s.question_id, s.status, g.flags "
            "FROM submissions s LEFT JOIN grades g ON s.submission_id = g.submission_id "
            "WHERE s.tenant_id = %s"
        )
        params: list = [tenant_id]
        if question_id is not None:
            sql += " AND s.question_id = %s"
            params.append(question_id)
        if allowed_qids is not None:
            ph = ",".join("%s" for _ in allowed_qids)
            sql += f" AND s.question_id IN ({ph})"
            params.extend(sorted(allowed_qids))
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        total = queued = graded = in_review = failed = 0
        by_q: dict[str, dict] = {}
        for _sid, qid, status, flags in rows:
            total += 1
            entry = by_q.setdefault(qid, {
                "question_id": qid,
                "exam_id": exam_map.get(qid, ""),
                "submitted": 0,
                "queued": 0,
                "graded": 0,
                "in_review": 0,
                "failed": 0,
            })
            entry["submitted"] += 1
            if status == "pending":
                queued += 1
                entry["queued"] += 1
            elif status == "auto":
                graded += 1
                entry["graded"] += 1
            elif status == "review":
                in_review += 1
                entry["in_review"] += 1
                if flags and (set(flags) & FAILED_FLAGS):
                    failed += 1
                    entry["failed"] += 1
        return {
            "total_submissions": total,
            "queued": queued,
            "graded": graded,
            "in_review": in_review,
            "failed": failed,
            "by_question": [by_q[k] for k in sorted(by_q)],
        }

    def score_distribution(self, tenant_id: str, question_id: str, *, buckets: int = 10) -> list[dict]:
        if not 1 <= buckets <= 50:
            raise ValueError(f"buckets must be 1..50, got {buckets}")
        out = [
            {
                "bucket_min": round(i / buckets, 6),
                "bucket_max": round((i + 1) / buckets, 6),
                "count": 0,
            }
            for i in range(buckets)
        ]
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT g.score, g.max_score FROM grades g "
                "JOIN submissions s ON g.submission_id = s.submission_id "
                "WHERE s.tenant_id = %s AND s.question_id = %s "
                "AND g.status IN ('auto', 'review') AND g.score IS NOT NULL AND g.max_score > 0",
                (tenant_id, question_id),
            )
            rows = cur.fetchall()
        for score, max_score in rows:
            ratio = max(0.0, min(1.0, float(score) / float(max_score)))
            idx = min(buckets - 1, int(ratio * buckets))
            out[idx]["count"] += 1
        return out

    def list_review_queue(self, tenant_id: str, *, exam_id: str | None = None,
                          question_id: str | None = None, limit: int = 100,
                          after_submission_id: str | None = None) -> list[dict]:
        allowed_qids: set[str] | None = None
        if exam_id is not None:
            allowed_qids = {q.question_id for q in self.list_questions(tenant_id=tenant_id, exam_id=exam_id)}
            if not allowed_qids:
                return []
        sql = (
            "SELECT s.submission_id, s.student_id, s.question_id, s.answer, s.hash_form, "
            "g.submission_id, g.item_ids, g.score, g.max_score, g.reason, g.tier, "
            "g.status, g.flags, g.model, g.provider, g.prompt_version, g.rubric_version "
            "FROM submissions s LEFT JOIN grades g ON s.submission_id = g.submission_id "
            "WHERE s.tenant_id = %s AND s.status = 'review'"
        )
        params: list = [tenant_id]
        if question_id is not None:
            sql += " AND s.question_id = %s"
            params.append(question_id)
        if allowed_qids is not None:
            ph = ",".join("%s" for _ in allowed_qids)
            sql += f" AND s.question_id IN ({ph})"
            params.extend(sorted(allowed_qids))
        if after_submission_id is not None:
            sql += " AND s.submission_id > %s"
            params.append(after_submission_id)
        sql += " ORDER BY s.submission_id ASC LIMIT %s"
        params.append(int(limit))
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        out = []
        for r in rows:
            grade_dict = None
            if r[5] is not None:
                grade_dict = Grade(
                    submission_id=r[5], item_ids=list(r[6]), score=r[7], max_score=r[8],
                    reason=r[9], tier=r[10], status=r[11], flags=list(r[12]),
                    model=r[13], provider=r[14], prompt_version=r[15], rubric_version=r[16],
                ).model_dump(mode="json")
            out.append({
                "submission_id": r[0],
                "student_id": r[1],
                "question_id": r[2],
                "answer": r[3],
                "hash_form": r[4],
                "grade": grade_dict,
            })
        return out

    def get_submission_full(self, submission_id: str) -> dict | None:
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT s.submission_id, s.student_id, s.question_id, s.answer, s.hash_form, "
                "g.submission_id, g.item_ids, g.score, g.max_score, g.reason, g.tier, "
                "g.status, g.flags, g.model, g.provider, g.prompt_version, g.rubric_version "
                "FROM submissions s LEFT JOIN grades g ON s.submission_id = g.submission_id "
                "WHERE s.submission_id = %s",
                (submission_id,),
            )
            r = cur.fetchone()
        if r is None:
            return None
        grade_dict = None
        if r[5] is not None:
            grade_dict = Grade(
                submission_id=r[5], item_ids=list(r[6]), score=r[7], max_score=r[8],
                reason=r[9], tier=r[10], status=r[11], flags=list(r[12]),
                model=r[13], provider=r[14], prompt_version=r[15], rubric_version=r[16],
            ).model_dump(mode="json")
        return {
            "submission_id": r[0],
            "student_id": r[1],
            "question_id": r[2],
            "answer": r[3],
            "hash_form": r[4],
            "grade": grade_dict,
        }

    def get_student_question_grades(
        self,
        tenant_id: str,
        student_id: str,
        question_ids,
    ) -> list[tuple[str, str, Grade]]:
        qids = list(question_ids)
        if not qids:
            return []
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT g.graded_at, s.question_id, g.submission_id, g.item_ids, g.score, "
                "g.max_score, g.reason, g.tier, g.status, g.flags, g.model, g.provider, "
                "g.prompt_version, g.rubric_version "
                "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
                "WHERE s.tenant_id = %s AND s.student_id = %s AND s.question_id = ANY(%s) "
                "ORDER BY s.question_id, s.submission_id",
                (tenant_id, student_id, qids),
            )
            rows = cur.fetchall()
        out: list[tuple[str, str, Grade]] = []
        for r in rows:
            out.append((
                str(r[0]),
                r[1],
                Grade(
                    submission_id=r[2], item_ids=list(r[3]), score=r[4], max_score=r[5],
                    reason=r[6], tier=r[7], status=r[8], flags=list(r[9]),
                    model=r[10], provider=r[11], prompt_version=r[12], rubric_version=r[13],
                ),
            ))
        return out

    def list_exam_grades(
        self,
        tenant_id: str,
        question_ids,
        student_id: str | None = None,
    ) -> list[tuple[str, str, str, Grade]]:
        """Return (graded_at, student_id, question_id, Grade) via a single JOIN."""
        qids = list(question_ids)
        if not qids:
            return []
        if student_id is not None:
            sql = (
                "SELECT g.graded_at, s.student_id, s.question_id, g.submission_id, g.item_ids, g.score, "
                "g.max_score, g.reason, g.tier, g.status, g.flags, g.model, g.provider, "
                "g.prompt_version, g.rubric_version "
                "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
                "WHERE s.tenant_id = %s AND s.student_id = %s AND s.question_id = ANY(%s) "
                "ORDER BY s.student_id, s.question_id, s.submission_id"
            )
            params = (tenant_id, student_id, qids)
        else:
            sql = (
                "SELECT g.graded_at, s.student_id, s.question_id, g.submission_id, g.item_ids, g.score, "
                "g.max_score, g.reason, g.tier, g.status, g.flags, g.model, g.provider, "
                "g.prompt_version, g.rubric_version "
                "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
                "WHERE s.tenant_id = %s AND s.question_id = ANY(%s) "
                "ORDER BY s.student_id, s.question_id, s.submission_id"
            )
            params = (tenant_id, qids)
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        out: list[tuple[str, str, str, Grade]] = []
        for r in rows:
            out.append((
                str(r[0]),
                r[1],
                r[2],
                Grade(
                    submission_id=r[3], item_ids=list(r[4]), score=r[5], max_score=r[6],
                    reason=r[7], tier=r[8], status=r[9], flags=list(r[10]),
                    model=r[11], provider=r[12], prompt_version=r[13], rubric_version=r[14],
                ),
            ))
        return out

    def list_graded_submissions(
        self,
        tenant_id: str,
        question_id: str,
        *,
        limit: int = 200,
    ) -> list[tuple[Submission, Grade]]:
        lim = max(0, int(limit))
        if lim == 0:
            return []
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT s.submission_id, s.student_id, s.question_id, s.answer, "
                "g.item_ids, g.score, g.max_score, g.reason, g.tier, g.status, "
                "g.flags, g.model, g.provider, g.prompt_version, g.rubric_version "
                "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
                "WHERE s.tenant_id = %s AND s.question_id = %s "
                "ORDER BY s.submission_id LIMIT %s",
                (tenant_id, question_id, lim),
            )
            rows = cur.fetchall()
        out: list[tuple[Submission, Grade]] = []
        for r in rows:
            sub = Submission(submission_id=r[0], student_id=r[1], question_id=r[2], answer=r[3])
            g = Grade(
                submission_id=r[0], item_ids=list(r[4]), score=r[5], max_score=r[6],
                reason=r[7], tier=r[8], status=r[9], flags=list(r[10]),
                model=r[11], provider=r[12], prompt_version=r[13], rubric_version=r[14],
            )
            out.append((sub, g))
        return out

    # ------------------------------------------------- Task 8: queue ----
    def claim_submissions(self, submission_ids: list[str], worker_id: str, ttl_seconds: int) -> int:
        from datetime import datetime, timedelta, timezone
        ids = list(submission_ids)
        if not ids:
            return 0
        now_dt = datetime.now(timezone.utc)
        expires_dt = now_dt + timedelta(seconds=int(ttl_seconds))
        claimed = 0
        try:
            with self.conn.cursor() as cur:
                cur.execute("DELETE FROM queue_claims WHERE expires_at <= %s", (now_dt,))
                for sid in ids:
                    cur.execute(
                        "INSERT INTO queue_claims (submission_id, worker_id, claimed_at, expires_at) "
                        "VALUES (%s, %s, %s, %s) "
                        "ON CONFLICT (submission_id) DO NOTHING",
                        (sid, worker_id, now_dt, expires_dt),
                    )
                    claimed += cur.rowcount
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return claimed

    def get_claimed_ids(self, submission_ids: list[str], worker_id: str) -> set[str]:
        ids = list(submission_ids)
        if not ids:
            return set()
        ph = ",".join("%s" for _ in ids)
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT submission_id FROM queue_claims WHERE worker_id = %s AND submission_id IN ({ph})",
                [worker_id] + ids,
            )
            rows = cur.fetchall()
        return {r[0] for r in rows}

    def release_claims(self, submission_ids: list[str], worker_id: str) -> int:
        ids = list(submission_ids)
        if not ids:
            return 0
        ph = ",".join("%s" for _ in ids)
        with self.conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM queue_claims WHERE worker_id = %s AND submission_id IN ({ph})",
                [worker_id] + ids,
            )
            released = cur.rowcount
        self.conn.commit()
        return int(released)

    def expire_claims(self) -> int:
        from datetime import datetime, timezone
        now_dt = datetime.now(timezone.utc)
        with self.conn.cursor() as cur:
            cur.execute("DELETE FROM queue_claims WHERE expires_at <= %s", (now_dt,))
            expired = cur.rowcount
        self.conn.commit()
        return int(expired)

    def move_to_dead_letter(self, submission_id: str, question_id: str, tenant_id: str | None,
                            attempts: int, last_flags: list[str], reason: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO dead_letter_submissions "
                "(submission_id, question_id, tenant_id, attempts, last_flags, reason) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (submission_id, question_id, tenant_id, int(attempts), Jsonb(list(last_flags)), reason),
            )
        self.conn.commit()

    def list_dead_letter(self, tenant_id: str | None = None, limit: int = 100) -> list[dict]:
        sql = (
            "SELECT id, submission_id, question_id, tenant_id, attempts, last_flags, reason, created_at "
            "FROM dead_letter_submissions WHERE TRUE"
        )
        params: list = []
        if tenant_id is not None:
            sql += " AND tenant_id = %s"
            params.append(tenant_id)
        sql += " ORDER BY id DESC LIMIT %s"
        params.append(int(limit))
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [
            {
                "id": int(r[0]),
                "submission_id": r[1],
                "question_id": r[2],
                "tenant_id": r[3],
                "attempts": int(r[4]),
                "last_flags": list(r[5]) if r[5] is not None else [],
                "reason": r[6],
                "created_at": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
            }
            for r in rows
        ]

    def get_dead_letter_count(self) -> int:
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM dead_letter_submissions")
            row = cur.fetchone()
        return int(row[0]) if row else 0

    # --------------------------------------- Task 11: result links ----
    def save_student_result_token(self, *, token_hash: str, submission_id: str, tenant_id: str,
                                  student_id: str, exam_id: str, question_id: str,
                                  issued_at: str, expires_at: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO student_result_tokens "
                "(token_hash, submission_id, tenant_id, student_id, exam_id, question_id, issued_at, expires_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (token_hash, submission_id, tenant_id, student_id, exam_id, question_id, issued_at, expires_at),
            )
        self.conn.commit()

    def get_student_result_token(self, token_hash: str) -> dict | None:
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT token_hash, submission_id, tenant_id, student_id, exam_id, question_id, "
                "issued_at, expires_at, revoked_at, used_count, last_used_at "
                "FROM student_result_tokens WHERE token_hash = %s",
                (token_hash,),
            )
            r = cur.fetchone()
        if r is None:
            return None
        return {
            "token_hash": r[0],
            "submission_id": r[1],
            "tenant_id": r[2],
            "student_id": r[3],
            "exam_id": r[4],
            "question_id": r[5],
            "issued_at": r[6].isoformat() if hasattr(r[6], "isoformat") else str(r[6]),
            "expires_at": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
            "revoked_at": r[8].isoformat() if hasattr(r[8], "isoformat") else (str(r[8]) if r[8] is not None else None),
            "used_count": int(r[9]),
            "last_used_at": r[10].isoformat() if hasattr(r[10], "isoformat") else (str(r[10]) if r[10] is not None else None),
        }

    def increment_student_result_token_usage(self, token_hash: str, now_iso: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                "UPDATE student_result_tokens SET used_count = used_count + 1, last_used_at = %s "
                "WHERE token_hash = %s",
                (now_iso, token_hash),
            )
        self.conn.commit()

    def revoke_student_result_token(self, token_hash: str, now_iso: str) -> bool:
        with self.conn.cursor() as cur:
            cur.execute(
                "UPDATE student_result_tokens SET revoked_at = %s "
                "WHERE token_hash = %s AND revoked_at IS NULL",
                (now_iso, token_hash),
            )
            n = cur.rowcount
        self.conn.commit()
        return n > 0

    def list_student_result_tokens(self, tenant_id: str | None = None,
                                   submission_id: str | None = None,
                                   limit: int = 100) -> list[dict]:
        sql = (
            "SELECT token_hash, submission_id, tenant_id, student_id, exam_id, question_id, "
            "issued_at, expires_at, revoked_at, used_count, last_used_at "
            "FROM student_result_tokens WHERE TRUE"
        )
        params: list = []
        if tenant_id is not None:
            sql += " AND tenant_id = %s"
            params.append(tenant_id)
        if submission_id is not None:
            sql += " AND submission_id = %s"
            params.append(submission_id)
        sql += " ORDER BY issued_at DESC LIMIT %s"
        params.append(int(limit))
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [
            {
                "token_hash": r[0],
                "submission_id": r[1],
                "tenant_id": r[2],
                "student_id": r[3],
                "exam_id": r[4],
                "question_id": r[5],
                "issued_at": r[6].isoformat() if hasattr(r[6], "isoformat") else str(r[6]),
                "expires_at": r[7].isoformat() if hasattr(r[7], "isoformat") else str(r[7]),
                "revoked_at": r[8].isoformat() if hasattr(r[8], "isoformat") else (str(r[8]) if r[8] is not None else None),
                "used_count": int(r[9]),
                "last_used_at": r[10].isoformat() if hasattr(r[10], "isoformat") else (str(r[10]) if r[10] is not None else None),
            }
            for r in rows
        ]

    def cleanup_expired_student_result_tokens(self, now_iso: str) -> int:
        with self.conn.cursor() as cur:
            cur.execute("DELETE FROM student_result_tokens WHERE expires_at <= %s", (now_iso,))
            n = cur.rowcount
        self.conn.commit()
        return int(n)

    # --------------------------------------- Task 11: exam token usage ----
    def get_exam_token_usage(self, tenant_id: str, exam_id: str, day: str) -> int:
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT tokens_used FROM exam_token_usage "
                "WHERE tenant_id = %s AND exam_id = %s AND day = %s",
                (tenant_id, exam_id, day),
            )
            row = cur.fetchone()
        return int(row[0]) if row else 0

    def add_exam_token_usage(
        self, tenant_id: str, exam_id: str, day: str, tokens: int, *,
        prompt_tokens: int = 0, cached_prompt_tokens: int = 0,
        completion_tokens: int = 0, reasoning_tokens: int = 0,
    ) -> int:
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO exam_token_usage "
                "(tenant_id, exam_id, day, tokens_used, prompt_tokens, cached_prompt_tokens, "
                "completion_tokens, reasoning_tokens, last_updated) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NOW()) "
                "ON CONFLICT (tenant_id, exam_id, day) DO UPDATE SET "
                "tokens_used = exam_token_usage.tokens_used + EXCLUDED.tokens_used, "
                "prompt_tokens = exam_token_usage.prompt_tokens + EXCLUDED.prompt_tokens, "
                "cached_prompt_tokens = exam_token_usage.cached_prompt_tokens + EXCLUDED.cached_prompt_tokens, "
                "completion_tokens = exam_token_usage.completion_tokens + EXCLUDED.completion_tokens, "
                "reasoning_tokens = exam_token_usage.reasoning_tokens + EXCLUDED.reasoning_tokens, "
                "last_updated = NOW() "
                "RETURNING tokens_used",
                (
                    tenant_id, exam_id, day, int(tokens),
                    int(prompt_tokens), int(cached_prompt_tokens),
                    int(completion_tokens), int(reasoning_tokens),
                ),
            )
            new_total = int(cur.fetchone()[0])
        self.conn.commit()
        return new_total

    def get_exam_token_breakdown(self, tenant_id: str, exam_id: str, day: str | None = None) -> dict:
        with self.conn.cursor() as cur:
            if day is not None:
                cur.execute(
                    "SELECT COALESCE(SUM(tokens_used), 0), COALESCE(SUM(prompt_tokens), 0), "
                    "COALESCE(SUM(cached_prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), "
                    "COALESCE(SUM(reasoning_tokens), 0) "
                    "FROM exam_token_usage WHERE tenant_id = %s AND exam_id = %s AND day = %s",
                    (tenant_id, exam_id, day),
                )
            else:
                cur.execute(
                    "SELECT COALESCE(SUM(tokens_used), 0), COALESCE(SUM(prompt_tokens), 0), "
                    "COALESCE(SUM(cached_prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), "
                    "COALESCE(SUM(reasoning_tokens), 0) "
                    "FROM exam_token_usage WHERE tenant_id = %s AND exam_id = %s",
                    (tenant_id, exam_id),
                )
            row = cur.fetchone()
        total_tokens, pt, ct, ot, rt = (int(x) for x in row)
        return {
            "tokens_used": total_tokens,
            "prompt_tokens": pt,
            "cached_prompt_tokens": ct,
            "fresh_input_tokens": max(0, pt - ct),
            "completion_tokens": ot,
            "reasoning_tokens": rt,
            "cache_hit_ratio": round(ct / pt, 4) if pt > 0 else 0.0,
        }

    def list_exam_token_stats(self, *, tenant_id: str | None = None, exam_id: str | None = None) -> list[dict]:
        sql = (
            "SELECT tenant_id, exam_id, day, tokens_used, prompt_tokens, "
            "cached_prompt_tokens, completion_tokens, reasoning_tokens "
            "FROM exam_token_usage WHERE TRUE"
        )
        params: list = []
        if tenant_id is not None:
            sql += " AND tenant_id = %s"
            params.append(tenant_id)
        if exam_id is not None:
            sql += " AND exam_id = %s"
            params.append(exam_id)
        sql += " ORDER BY tenant_id, exam_id, day DESC"
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        grouped: dict[tuple[str, str], dict] = {}
        for t, e, d, tok, pt, ct, ot, rt in rows:
            g = grouped.setdefault((t, e), {
                "tenant_id": t,
                "exam_id": e,
                "tokens_used": 0,
                "prompt_tokens": 0,
                "cached_prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "days": [],
            })
            tok, pt, ct, ot, rt = int(tok), int(pt), int(ct), int(ot), int(rt)
            g["tokens_used"] += tok
            g["prompt_tokens"] += pt
            g["cached_prompt_tokens"] += ct
            g["completion_tokens"] += ot
            g["reasoning_tokens"] += rt
            g["days"].append({
                "day": d,
                "tokens_used": tok,
                "prompt_tokens": pt,
                "cached_prompt_tokens": ct,
                "fresh_input_tokens": max(0, pt - ct),
                "completion_tokens": ot,
                "reasoning_tokens": rt,
            })
        result = []
        for g in grouped.values():
            pt, ct = g["prompt_tokens"], g["cached_prompt_tokens"]
            g["fresh_input_tokens"] = max(0, pt - ct)
            g["cache_hit_ratio"] = round(ct / pt, 4) if pt > 0 else 0.0
            result.append(g)
        return result

    def get_exam_box_tokens_used_today(self, tenant_id: str, exam_id: str, today: str) -> int:
        return self.get_exam_token_usage(tenant_id, exam_id, today)

    def reset_exam_token_usage(self, tenant_id: str, exam_id: str, day: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO exam_token_usage "
                "(tenant_id, exam_id, day, tokens_used, prompt_tokens, cached_prompt_tokens, "
                "completion_tokens, reasoning_tokens, last_updated) "
                "VALUES (%s, %s, %s, 0, 0, 0, 0, 0, NOW()) "
                "ON CONFLICT (tenant_id, exam_id, day) DO UPDATE SET "
                "tokens_used = 0, prompt_tokens = 0, cached_prompt_tokens = 0, "
                "completion_tokens = 0, reasoning_tokens = 0, last_updated = NOW()",
                (tenant_id, exam_id, day),
            )
        self.conn.commit()

class PgCacheStore:
    """CacheStore backed by a psycopg 3 connection."""

    def __init__(self, conn) -> None:
        self.conn = conn

    def get(self, key: str, hash_form: str) -> Grade | None:
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT hash_form, grade_json FROM cache_entries WHERE key = %s",
                (key,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        stored_hash, grade_json = row
        if stored_hash != hash_form:
            return None
        return Grade.model_validate(grade_json)

    def put(self, key: str, hash_form: str, grade: Grade) -> None:
        if grade.status != "auto":
            raise ValueError("review grades must not be written to the cache")
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT hash_form FROM cache_entries WHERE key = %s",
                (key,),
            )
            existing = cur.fetchone()
            if existing is not None and existing[0] != hash_form:
                return
            cur.execute(
                """
                INSERT INTO cache_entries (key, hash_form, grade_json)
                VALUES (%s, %s, %s)
                ON CONFLICT (key) DO UPDATE SET
                    hash_form = EXCLUDED.hash_form,
                    grade_json = EXCLUDED.grade_json
                """,
                (key, hash_form, Jsonb(grade.model_dump(mode="json"))),
            )
        self.conn.commit()

    def __len__(self) -> int:
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM cache_entries")
            row = cur.fetchone()
        return int(row[0]) if row else 0

    def put_many(self, items):
        items = list(items)
        if not items:
            return
        try:
            with self.conn.cursor() as cur:
                for key, hash_form, grade in items:
                    if grade.status != "auto":
                        raise ValueError("review grades must not be written to the cache")
                    cur.execute("SELECT hash_form FROM cache_entries WHERE key = %s", (key,))
                    existing = cur.fetchone()
                    if existing is not None and existing[0] != hash_form:
                        continue
                    cur.execute(
                        """INSERT INTO cache_entries (key, hash_form, grade_json)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (key) DO UPDATE SET
                            hash_form = EXCLUDED.hash_form, grade_json = EXCLUDED.grade_json""",
                        (key, hash_form, Jsonb(grade.model_dump(mode="json"))),
                    )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise