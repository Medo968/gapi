"""Phase 2 task 1 - submission/grades store.

The buffer between ingest (server 1) and grading (long-running worker loop / server 2).

Two implementations, same protocol:

  InMemorySubmissionStore  dict-backed, for fast tests
  SqliteStore              stdlib sqlite3, no extra deps

Same DDL shape is Postgres-compatible (only AUTOINCREMENT needs changing,
noted below); a PgStore will implement the same SubmissionStore protocol
when needed.

Rows are keyed by submission_id (idempotent enqueue, one grade per submission).
Pending rows are ordered by insertion, so the cron processes answers in
arrival order.

SYNTHETIC test data only (rule 9).
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Protocol, runtime_checkable

from .schema import Grade, Submission
from dataclasses import replace

from .tenants import Tenant, tenant_from_row, _UNSET

_AUDIT_LOG_MEMORY_CAP = 10_000

FAILED_FLAGS: frozenset[str] = frozenset({
    "llm_error",
    "retry_exhausted",
    "rejected_by_provider",
    "attempts_exhausted",
    "validation_failed",
    "too_long",
})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_ts_utc(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _percentile_95(samples: list[float]) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return float(ordered[idx])


# -------------------------------------------------------------- schema ----

SCHEMA_STATEMENTS: tuple[str, ...] = (
    # Postgres note: replace "INTEGER PRIMARY KEY AUTOINCREMENT" with
    # "BIGSERIAL PRIMARY KEY" or "INTEGER GENERATED ALWAYS AS IDENTITY".
    """
    CREATE TABLE IF NOT EXISTS submissions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        submission_id TEXT NOT NULL UNIQUE,
        student_id TEXT NOT NULL,
        question_id TEXT NOT NULL,
        answer TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        received_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_submissions_status ON submissions(status)",
    "CREATE INDEX IF NOT EXISTS idx_submissions_q_status "
    "ON submissions(question_id, status)",
    """
    CREATE TABLE IF NOT EXISTS grades (
        submission_id TEXT PRIMARY KEY,
        item_ids TEXT NOT NULL,
        score REAL NOT NULL,
        max_score REAL NOT NULL,
        reason TEXT NOT NULL,
        tier INTEGER NOT NULL,
        status TEXT NOT NULL,
        flags TEXT NOT NULL,
        model TEXT NOT NULL,
        provider TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        rubric_version TEXT NOT NULL,
        graded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS cache_entries (
        key TEXT PRIMARY KEY,
        hash_form TEXT NOT NULL,
        grade_json TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
)


def _migration_2_sqlite(cur) -> None:
    cur.execute(
        "CREATE TABLE IF NOT EXISTS tenants ("
        "tenant_id TEXT PRIMARY KEY, name TEXT NOT NULL, "
        "key_id TEXT UNIQUE NOT NULL, secret TEXT NOT NULL, "
        "paused INTEGER NOT NULL DEFAULT 0, "
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    cols = {r[1] for r in cur.execute("PRAGMA table_info(submissions)").fetchall()}
    if "tenant_id" not in cols:
        cur.execute("ALTER TABLE submissions ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'")
    if "content_hash" not in cols:
        cur.execute("ALTER TABLE submissions ADD COLUMN content_hash TEXT")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_submissions_tenant ON submissions(tenant_id)")


def _migration_3_sqlite(cur) -> None:
    cols = {r[1] for r in cur.execute("PRAGMA table_info(tenants)").fetchall()}
    for col, ddl in (
        ("rate_per_s", "ALTER TABLE tenants ADD COLUMN rate_per_s REAL"),
        ("burst", "ALTER TABLE tenants ADD COLUMN burst INTEGER"),
        ("daily_answer_limit", "ALTER TABLE tenants ADD COLUMN daily_answer_limit INTEGER"),
        ("daily_char_limit", "ALTER TABLE tenants ADD COLUMN daily_char_limit INTEGER"),
    ):
        if col not in cols:
            cur.execute(ddl)
    cur.execute(
        "CREATE TABLE IF NOT EXISTS tenant_usage ("
        "tenant_id TEXT NOT NULL, day TEXT NOT NULL, "
        "answers INTEGER NOT NULL DEFAULT 0, chars INTEGER NOT NULL DEFAULT 0, "
        "PRIMARY KEY (tenant_id, day))"
    )


def _migration_4_sqlite(cur) -> None:
    cols = {r[1] for r in cur.execute("PRAGMA table_info(submissions)").fetchall()}
    if "attempts" not in cols:
        cur.execute("ALTER TABLE submissions ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")


# Ordered, append-only migrations. Version 1 is the original Phase 2 schema.
# H4/H5/H8/H9/H10 APPEND new numbered migrations; never edit an applied one.
# A migration is either a tuple of SQL strings or a callable(cur).
def _migration_5_sqlite(cur) -> None:
    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "grades" in tables:
        cur.execute("CREATE INDEX IF NOT EXISTS idx_grades_graded_at ON grades(graded_at, submission_id)")

def _migration_6_sqlite(cur) -> None:
    cols = {r[1] for r in cur.execute("PRAGMA table_info(tenants)").fetchall()}
    if "webhook_url" not in cols:
        cur.execute("ALTER TABLE tenants ADD COLUMN webhook_url TEXT")
    cur.execute(
        "CREATE TABLE IF NOT EXISTS webhook_outbox ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "tenant_id TEXT NOT NULL, "
        "payload TEXT NOT NULL, "
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
        "attempts INTEGER NOT NULL DEFAULT 0, "
        "next_attempt_at TEXT, "
        "delivered_at TEXT, "
        "dead INTEGER NOT NULL DEFAULT 0, "
        "last_error TEXT)"
    )


def _migration_7_sqlite(cur) -> None:
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_submissions_pending "
        "ON submissions (question_id, id) WHERE status = 'pending'"
    )


def _migration_8_sqlite(cur) -> None:
    cur.execute(
        "CREATE TABLE IF NOT EXISTS exam_boxes ("
        "tenant_id TEXT NOT NULL, "
        "exam_id TEXT NOT NULL, "
        "config_json TEXT NOT NULL, "
        "updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
        "PRIMARY KEY (tenant_id, exam_id))"
    )


def _migration_9_sqlite(cur) -> None:
    cur.execute(
        "CREATE TABLE IF NOT EXISTS questions ("
        "tenant_id TEXT NOT NULL, "
        "question_id TEXT NOT NULL, "
        "exam_id TEXT NOT NULL, "
        "rubric_version TEXT NOT NULL, "
        "question_json TEXT NOT NULL, "
        "updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
        "PRIMARY KEY (tenant_id, question_id))"
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_questions_tenant_exam "
        "ON questions(tenant_id, exam_id)"
    )


def _migration_10_sqlite(cur) -> None:
    """Task 9: persistent overrides + submissions.hash_form for backfill.
    answer_hash is the normalized hash_form (not the full cache key).
    cache_key is the full key at the time of the override, used to update the
    durable cache directly. Submissions created before this migration have
    hash_form = NULL and are never returned by
    find_grade_submission_ids_for_override (documented limitation)."""
    cur.execute("ALTER TABLE submissions ADD COLUMN hash_form TEXT")
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_submissions_q_hash "
        "ON submissions(question_id, hash_form) WHERE hash_form IS NOT NULL"
    )
    cur.execute(
        "CREATE TABLE IF NOT EXISTS overrides ("
        "override_id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "tenant_id TEXT NOT NULL, "
        "exam_id TEXT NOT NULL, "
        "question_id TEXT NOT NULL, "
        "rubric_version TEXT NOT NULL, "
        "answer_hash TEXT NOT NULL, "
        "cache_key TEXT NOT NULL, "
        "old_item_ids TEXT, "
        "new_item_ids TEXT NOT NULL, "
        "teacher_id TEXT NOT NULL, "
        "reason TEXT NOT NULL, "
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
        "backfill_status TEXT NOT NULL DEFAULT 'pending', "
        "backfill_progress INTEGER NOT NULL DEFAULT 0, "
        "backfill_total INTEGER, "
        "backfill_completed_at TEXT)"
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_overrides_lookup "
        "ON overrides(tenant_id, question_id, answer_hash)"
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_overrides_backfill "
        "ON overrides(backfill_status)"
    )


def _migration_11_sqlite(cur) -> None:
    """Task 6A: system_state, admin_audit_log, and provider_health tables."""
    cur.execute(
        "CREATE TABLE IF NOT EXISTS system_state ("
        "key TEXT PRIMARY KEY, "
        "value TEXT NOT NULL, "
        "updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    cur.execute(
        "INSERT OR IGNORE INTO system_state (key, value) VALUES ('global_paused', 'false')"
    )
    cur.execute(
        "CREATE TABLE IF NOT EXISTS admin_audit_log ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "actor TEXT NOT NULL, "
        "action TEXT NOT NULL, "
        "target_type TEXT NOT NULL, "
        "target_id TEXT NOT NULL, "
        "tenant_id TEXT, "
        "before_json TEXT, "
        "after_json TEXT, "
        "notes TEXT, "
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_created ON admin_audit_log(created_at DESC)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_tenant ON admin_audit_log(tenant_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_action ON admin_audit_log(action)")
    cur.execute(
        "CREATE TABLE IF NOT EXISTS provider_health ("
        "provider TEXT PRIMARY KEY, "
        "breaker_state TEXT NOT NULL DEFAULT 'closed', "
        "consecutive_failures INTEGER NOT NULL DEFAULT 0, "
        "last_error_at TEXT, "
        "last_error_message TEXT, "
        "updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )


def _migration_12_sqlite(cur) -> None:
    """Task 8: durable queue claims and dead-letter table."""
    cur.execute(
        "CREATE TABLE IF NOT EXISTS queue_claims ("
        "submission_id TEXT PRIMARY KEY, "
        "worker_id TEXT NOT NULL, "
        "claimed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
        "expires_at TEXT NOT NULL)"
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_claims_expires ON queue_claims(expires_at)")
    cur.execute(
        "CREATE TABLE IF NOT EXISTS dead_letter_submissions ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "submission_id TEXT NOT NULL, "
        "question_id TEXT NOT NULL, "
        "tenant_id TEXT, "
        "attempts INTEGER NOT NULL, "
        "last_flags TEXT NOT NULL, "
        "reason TEXT NOT NULL, "
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )


def _migration_13_sqlite(cur) -> None:
    """Task 11: student_result_tokens table (stores sha256 token_hash only)."""
    cur.execute(
        "CREATE TABLE IF NOT EXISTS student_result_tokens ("
        "token_hash TEXT PRIMARY KEY, "
        "submission_id TEXT NOT NULL, "
        "tenant_id TEXT NOT NULL, "
        "student_id TEXT NOT NULL, "
        "exam_id TEXT NOT NULL, "
        "question_id TEXT NOT NULL, "
        "issued_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
        "expires_at TEXT NOT NULL, "
        "revoked_at TEXT, "
        "used_count INTEGER NOT NULL DEFAULT 0, "
        "last_used_at TEXT)"
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_srt_submission ON student_result_tokens(submission_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_srt_expires ON student_result_tokens(expires_at)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_srt_tenant_student ON student_result_tokens(tenant_id, student_id)")


def _migration_14_sqlite(cur) -> None:
    """Task 11: per-exam daily token usage table."""
    cur.execute(
        "CREATE TABLE IF NOT EXISTS exam_token_usage ("
        "tenant_id TEXT NOT NULL, "
        "exam_id TEXT NOT NULL, "
        "day TEXT NOT NULL, "
        "tokens_used INTEGER NOT NULL DEFAULT 0, "
        "last_updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
        "PRIMARY KEY (tenant_id, exam_id, day))"
    )


def _migration_15_sqlite(cur) -> None:
    """Per-exam token breakdown columns (input, cached input, output, reasoning)."""
    existing = {row[1] for row in cur.execute("PRAGMA table_info(exam_token_usage)").fetchall()}
    for col in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens", "reasoning_tokens"):
        if col not in existing:
            cur.execute(
                f"ALTER TABLE exam_token_usage ADD COLUMN {col} INTEGER NOT NULL DEFAULT 0"
            )


MIGRATIONS = (
    (1, SCHEMA_STATEMENTS),
    (2, _migration_2_sqlite),
    (3, _migration_3_sqlite),
    (4, _migration_4_sqlite),
    (5, _migration_5_sqlite),
    (6, _migration_6_sqlite),
    (7, _migration_7_sqlite),
    (8, _migration_8_sqlite),
    (9, _migration_9_sqlite),
    (10, _migration_10_sqlite),
    (11, _migration_11_sqlite),
    (12, _migration_12_sqlite),
    (13, _migration_13_sqlite),
    (14, _migration_14_sqlite),
    (15, _migration_15_sqlite),
)

_SCHEMA_MIGRATIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS schema_migrations ("
    "version INTEGER PRIMARY KEY, "
    "applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
)


def apply_migrations(conn) -> None:
    """Idempotent migration runner (sqlite3). Each migration runs in one
    transaction; a failure rolls it back and leaves the recorded version
    unchanged. A pre-migration database (submissions table present, no
    schema_migrations rows) is recorded at version 1 without recreating anything.
    """
    old_isolation = conn.isolation_level
    conn.isolation_level = None  # explicit transactions; SQLite DDL is transactional
    cur = conn.cursor()
    try:
        cur.execute(_SCHEMA_MIGRATIONS_DDL)
        applied = {r[0] for r in cur.execute("SELECT version FROM schema_migrations").fetchall()}
        if not applied:
            legacy = cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='submissions'"
            ).fetchone() is not None
            if legacy:
                cur.execute("BEGIN")
                cur.execute("INSERT INTO schema_migrations (version) VALUES (1)")
                cur.execute("COMMIT")
                applied.add(1)
        for version, statements in MIGRATIONS:
            if version in applied:
                continue
            cur.execute("BEGIN")
            try:
                if callable(statements):
                    statements(cur)
                else:
                    for stmt in statements:
                        cur.execute(stmt)
                cur.execute("INSERT INTO schema_migrations (version) VALUES (?)", (version,))
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise
    finally:
        cur.close()
        conn.isolation_level = old_isolation


# ------------------------------------------------------------ protocol ----

@runtime_checkable
class SubmissionStore(Protocol):
    def enqueue(self, submission: Submission) -> bool: ...
    def enqueue_checked(self, submission: Submission, *, tenant_id: str, content_hash: str | None) -> str: ...
    def pending(self, question_id: str | None = None, *,
                limit: int | None = None) -> list[Submission]: ...
    def pending_grouped(self, *, limit: int | None = None) -> dict[str, list[Submission]]: ...
    def pending_question_ids(self) -> list[str]: ...
    def count_pending(self, question_id: str) -> int: ...
    def save_grade(self, grade: Grade) -> None: ...
    def get_grade(self, submission_id: str) -> Grade | None: ...
    def get_status(self, submission_id: str) -> str | None: ...
    def ping(self) -> bool: ...
    def is_global_paused(self) -> bool: ...
    def set_global_paused(self, paused: bool) -> None: ...
    def get_system_state(self, key: str) -> str | None: ...
    def set_system_state(self, key: str, value: str) -> None: ...
    def append_audit_entry(self, *, actor: str, action: str, target_type: str, target_id: str,
                           tenant_id: str | None = None, before: dict | None = None,
                           after: dict | None = None, notes: str | None = None) -> int: ...
    def list_audit_entries(self, *, tenant_id: str | None = None, action: str | None = None,
                           target_type: str | None = None, since: str | None = None,
                           limit: int = 100, after_id: int | None = None) -> list[dict]: ...
    def upsert_provider_health(self, provider: str, *, breaker_state: str,
                               consecutive_failures: int,
                               last_error_message: str | None = None) -> None: ...
    def get_provider_health(self, provider: str | None = None) -> list[dict]: ...
    def queue_health_summary(self, now_iso: str | None = None) -> dict: ...
    def delete_exam_box(self, tenant_id: str, exam_id: str) -> bool: ...
    def rollup_summary(self, tenant_id: str, *, exam_id: str | None = None,
                       question_id: str | None = None) -> dict: ...
    def score_distribution(self, tenant_id: str, question_id: str, *, buckets: int = 10) -> list[dict]: ...
    def list_review_queue(self, tenant_id: str, *, exam_id: str | None = None,
                          question_id: str | None = None, limit: int = 100,
                          after_submission_id: str | None = None) -> list[dict]: ...
    def get_submission_full(self, submission_id: str) -> dict | None: ...
    def claim_submissions(self, submission_ids: list[str], worker_id: str, ttl_seconds: int) -> int: ...
    def release_claims(self, submission_ids: list[str], worker_id: str) -> int: ...
    def expire_claims(self) -> int: ...
    def move_to_dead_letter(self, submission_id: str, question_id: str, tenant_id: str | None,
                            attempts: int, last_flags: list[str], reason: str) -> None: ...
    def list_dead_letter(self, tenant_id: str | None = None, limit: int = 100) -> list[dict]: ...
    def get_dead_letter_count(self) -> int: ...
    def save_student_result_token(self, *, token_hash: str, submission_id: str, tenant_id: str,
                                  student_id: str, exam_id: str, question_id: str,
                                  issued_at: str, expires_at: str) -> None: ...
    def get_student_result_token(self, token_hash: str) -> dict | None: ...
    def increment_student_result_token_usage(self, token_hash: str, now_iso: str) -> None: ...
    def revoke_student_result_token(self, token_hash: str, now_iso: str) -> bool: ...
    def list_student_result_tokens(self, tenant_id: str | None = None,
                                   submission_id: str | None = None,
                                   limit: int = 100) -> list[dict]: ...
    def cleanup_expired_student_result_tokens(self, now_iso: str) -> int: ...
    def get_exam_token_usage(self, tenant_id: str, exam_id: str, day: str) -> int: ...
    def add_exam_token_usage(
        self, tenant_id: str, exam_id: str, day: str, tokens: int, *,
        prompt_tokens: int = 0, cached_prompt_tokens: int = 0,
        completion_tokens: int = 0, reasoning_tokens: int = 0,
    ) -> int: ...
    def get_exam_token_breakdown(self, tenant_id: str, exam_id: str, day: str | None = None) -> dict: ...
    def list_exam_token_stats(self, *, tenant_id: str | None = None, exam_id: str | None = None) -> list[dict]: ...
    def get_exam_box_tokens_used_today(self, tenant_id: str, exam_id: str, today: str) -> int: ...
    def reset_exam_token_usage(self, tenant_id: str, exam_id: str, day: str) -> None: ...


# --------------------------------------------------------- in memory ----

class InMemorySubmissionStore:
    """Dict-backed store for tests. Preserves insertion order in Python 3.7+."""

    def __init__(self) -> None:
        self._submissions: dict[str, Submission] = {}
        self._status: dict[str, str] = {}
        self._grades: dict[str, Grade] = {}
        self._tenant: dict[str, str] = {}
        self._hash: dict[str, str | None] = {}
        self._tenants: dict[str, Tenant] = {}
        self._overrides: dict[int, dict] = {}
        self._hash_forms: dict[str, str] = {}
        self._override_seq: int = 0
        self._rowid: dict[str, int] = {}
        self._next_id = 1
        self._attempts: dict[str, int] = {}
        self._graded_at: dict[str, int] = {}
        self._graded_at_iso: dict[str, str] = {}
        self._received_at: dict[str, str] = {}
        self._grade_seq = 0
        self._webhook_url: dict[str, str] = {}
        self._outbox: list = []
        self._outbox_seq = 0
        self._system_state: dict[str, str] = {"global_paused": "false"}
        self._audit_log: list[dict] = []
        self._audit_seq: int = 0
        self._provider_health: dict[str, dict] = {}
        self._claims: dict[str, tuple[str, datetime, datetime]] = {}
        self._dead_letter: list[dict] = []
        self._dead_letter_seq: int = 0
        self._student_result_tokens: dict[str, dict] = {}
        self._exam_token_usage: dict[tuple[str, str, str], int] = {}
        self._exam_token_breakdown: dict[tuple[str, str, str], dict[str, int]] = {}

    def enqueue(self, submission: Submission) -> bool:
        if submission.submission_id in self._submissions:
            return False
        self._submissions[submission.submission_id] = submission
        self._status[submission.submission_id] = "pending"
        self._received_at[submission.submission_id] = _utc_now_iso()
        self._rowid[submission.submission_id] = self._next_id
        self._next_id += 1
        return True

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
        sid = submission.submission_id
        if sid in self._submissions:
            stored = self._hash.get(sid)
            if stored is None or stored == content_hash:
                return "duplicate"
            return "conflict"
        self._submissions[sid] = submission
        self._status[sid] = "pending"
        self._tenant[sid] = tenant_id
        self._hash[sid] = content_hash
        self._received_at[sid] = _utc_now_iso()
        self._rowid[sid] = self._next_id
        self._next_id += 1
        return "accepted"


    def _check_usage(self, tenant_id, day, answer_chars, max_answers, max_chars):
        if not hasattr(self, "_usage"):
            self._usage = {}
        used_a, used_c = self._usage.get((tenant_id, day), (0, 0))
        if max_answers is not None and used_a >= max_answers:
            return True
        if max_chars is not None and used_c + answer_chars > max_chars:
            return True
        return False

    def _submission_exists(self, submission_id):
        return submission_id in self._submissions


    def enqueue_many_checked(self, items):
        if not hasattr(self, "_usage"):
            self._usage = {}
        pending_usage: dict[tuple[str, str], list[int]] = {}
        results = []
        for item in items:
            if len(item) == 3:
                sub, tid, ch = item
                day = None
                answer_chars = 0
                max_answers = None
                max_chars = None
            else:
                sub, tid, ch, day, answer_chars, max_answers, max_chars = item
            if day is not None and (max_answers is not None or max_chars is not None):
                if not self._submission_exists(sub.submission_id):
                    base_a, base_c = self._usage.get((tid, day), (0, 0))
                    inc_a, inc_c = pending_usage.get((tid, day), [0, 0])
                    used_a, used_c = base_a + inc_a, base_c + inc_c
                    if (max_answers is not None and used_a >= max_answers) or (
                        max_chars is not None and used_c + answer_chars > max_chars
                    ):
                        results.append("daily_limit")
                        continue
            res = self._enqueue_checked_raw(sub, tenant_id=tid, content_hash=ch)
            results.append(res)
            if res == "accepted" and day is not None:
                acc = pending_usage.setdefault((tid, day), [0, 0])
                acc[0] += 1
                acc[1] += answer_chars
        for (tid, day), (da, dc) in pending_usage.items():
            prev_a, prev_c = self._usage.get((tid, day), (0, 0))
            self._usage[(tid, day)] = (prev_a + da, prev_c + dc)
        return results

    def _record_usage(self, tenant_id, day, chars):
        if not hasattr(self, "_usage"):
            self._usage = {}
        used_a, used_c = self._usage.get((tenant_id, day), (0, 0))
        self._usage[(tenant_id, day)] = (used_a + 1, used_c + chars)

    def pending(self, question_id: str | None = None, *,
                limit: int | None = None) -> list[Submission]:
        out: list[Submission] = []
        for sid, sub in self._submissions.items():
            if self._status.get(sid) != "pending":
                continue
            if question_id is not None and sub.question_id != question_id:
                continue
            out.append(sub)
            if limit is not None and len(out) >= limit:
                break
        return out

    def pending_grouped(self, *, limit: int | None = None) -> dict[str, list[Submission]]:
        grouped: dict[str, list[Submission]] = {}
        for sub in self.pending(limit=limit):
            grouped.setdefault(sub.question_id, []).append(sub)
        return grouped

    def save_grade(self, grade: Grade) -> None:
        self._grades[grade.submission_id] = grade
        self._status[grade.submission_id] = grade.status
        self._graded_at[grade.submission_id] = self._grade_seq
        self._graded_at_iso[grade.submission_id] = _utc_now_iso()
        self._grade_seq += 1

    def get_grade(self, submission_id: str) -> Grade | None:
        return self._grades.get(submission_id)

    def get_status(self, submission_id: str) -> str | None:
        return self._status.get(submission_id)

    def ping(self) -> bool:
        return True

    def close(self) -> None:  # symmetry with SqliteStore
        pass

    def create_tenant(self, tenant_id: str, name: str, key_id: str, secret: str) -> Tenant:
        if tenant_id in self._tenants:
            raise ValueError(f"tenant already exists: {tenant_id}")
        if any(t.key_id == key_id for t in self._tenants.values()):
            raise ValueError(f"key_id already in use: {key_id}")
        t = Tenant(tenant_id=tenant_id, name=name, key_id=key_id, secret=secret, paused=False)
        self._tenants[tenant_id] = t
        return t

    def get_tenant(self, tenant_id: str) -> Tenant | None:
        return self._tenants.get(tenant_id)

    def get_tenant_by_key(self, key_id: str) -> Tenant | None:
        for t in self._tenants.values():
            if t.key_id == key_id:
                return t
        return None

    def list_tenants(self) -> list[Tenant]:
        return list(self._tenants.values())

    def set_tenant_paused(self, tenant_id: str, paused: bool) -> None:
        t = self._tenants.get(tenant_id)
        if t is None:
            raise KeyError(tenant_id)
        self._tenants[tenant_id] = replace(t, paused=bool(paused))

    def rotate_tenant_secret(self, tenant_id: str, new_secret: str) -> None:
        t = self._tenants.get(tenant_id)
        if t is None:
            raise KeyError(tenant_id)
        self._tenants[tenant_id] = replace(t, secret=new_secret)

    def set_tenant_limits(self, tenant_id: str, *,
                          rate_per_s=_UNSET, burst=_UNSET,
                          daily_answer_limit=_UNSET, daily_char_limit=_UNSET) -> None:
        t = self._tenants.get(tenant_id)
        if t is None:
            raise KeyError(tenant_id)
        changes = {}
        if rate_per_s is not _UNSET:
            if rate_per_s is not None and rate_per_s < 0:
                raise ValueError("rate_per_s must be >= 0")
            changes["rate_per_s"] = rate_per_s
        if burst is not _UNSET:
            if burst is not None and burst < 1:
                raise ValueError("burst must be >= 1")
            changes["burst"] = burst
        if daily_answer_limit is not _UNSET:
            if daily_answer_limit is not None and daily_answer_limit < 0:
                raise ValueError("daily_answer_limit must be >= 0")
            changes["daily_answer_limit"] = daily_answer_limit
        if daily_char_limit is not _UNSET:
            if daily_char_limit is not None and daily_char_limit < 0:
                raise ValueError("daily_char_limit must be >= 0")
            changes["daily_char_limit"] = daily_char_limit
        if changes:
            self._tenants[tenant_id] = replace(t, **changes)


    # ---- H8 ----
    def pending_page(self, question_id, *, limit, after_id=0, exclude_tenants=()):
        excl = set(exclude_tenants)
        items = []
        for sid, sub in self._submissions.items():
            if self._status.get(sid) != "pending":
                continue
            if sub.question_id != question_id:
                continue
            rid = self._rowid.get(sid, 0)
            if rid <= after_id:
                continue
            if self._tenant.get(sid, "default") in excl:
                continue
            items.append((rid, sub))
        items.sort(key=lambda t: t[0])
        return items[: int(limit)]

    def pending_question_ids(self):
        qids = {sub.question_id for sid, sub in self._submissions.items()
                if self._status.get(sid) == "pending"}
        return sorted(qids)

    def count_pending(self, question_id):
        return sum(1 for sid, sub in self._submissions.items()
                   if self._status.get(sid) == "pending" and sub.question_id == question_id)

    def save_grades(self, grades):
        now_iso = _utc_now_iso()
        for g in grades:
            self._grades[g.submission_id] = g
            self._status[g.submission_id] = g.status
            self._graded_at[g.submission_id] = self._grade_seq
            self._graded_at_iso[g.submission_id] = now_iso
            self._grade_seq += 1

    def bump_attempts(self, submission_ids):
        out = {}
        for sid in submission_ids:
            self._attempts[sid] = self._attempts.get(sid, 0) + 1
            out[sid] = self._attempts[sid]
        return out

    def get_attempts(self, submission_id):
        return self._attempts.get(submission_id, 0)

    def paused_tenants(self):
        return [t.tenant_id for t in self._tenants.values() if t.paused]

    def try_acquire_worker_lock(self):
        return True    # ---- H9 ----
    def grades_page(self, tenant_id, *, after=None, limit=1000):
        items = []
        for sid, g in self._grades.items():
            if self._tenant.get(sid, "default") != tenant_id:
                continue
            items.append((self._graded_at.get(sid, 0), sid, g))
        items.sort(key=lambda t: (t[0], t[1]))
        if after is not None:
            ag, asid = after
            items = [t for t in items if (t[0], t[1]) > (int(ag), asid)]
        return [(str(ga), g) for ga, sid, g in items[: int(limit)]]

    def grades_lookup(self, tenant_id, submission_ids):
        out = {}
        for sid in submission_ids:
            if sid in self._submissions and self._tenant.get(sid, "default") == tenant_id:
                out[sid] = self._grades.get(sid)
        return out

    # ---- H10 ----
    def set_tenant_webhook(self, tenant_id, url):
        if tenant_id not in self._tenants:
            raise KeyError(tenant_id)
        self._webhook_url[tenant_id] = url

    def get_tenant_webhook(self, tenant_id):
        return self._webhook_url.get(tenant_id)

    def enqueue_webhook_event(self, tenant_id, payload, now_iso):
        is_student_event = '"student_exam_completed"' in (payload or "")
        if not is_student_event:
            for e in self._outbox:
                if (
                    e["tenant_id"] == tenant_id
                    and e["delivered_at"] is None
                    and e["attempts"] == 0
                    and '"student_exam_completed"' not in (e.get("payload") or "")
                ):
                    return None
        self._outbox_seq += 1
        e = {"id": self._outbox_seq, "tenant_id": tenant_id, "payload": payload,
             "attempts": 0, "next_attempt_at": now_iso, "delivered_at": None,
             "dead": False, "last_error": None}
        self._outbox.append(e)
        return e["id"]

    def webhook_due(self, now_iso, limit=100):
        due = [e for e in self._outbox if e["delivered_at"] is None and not e["dead"]
               and e["next_attempt_at"] is not None and e["next_attempt_at"] <= now_iso]
        due.sort(key=lambda e: (e["next_attempt_at"], e["id"]))
        return [dict(e) for e in due[: int(limit)]]

    def webhook_mark_delivered(self, event_id, now_iso):
        for e in self._outbox:
            if e["id"] == event_id:
                e["delivered_at"] = now_iso

    def webhook_mark_failed(self, event_id, attempts, next_attempt_at, last_error, dead):
        for e in self._outbox:
            if e["id"] == event_id:
                e["attempts"] = attempts
                e["next_attempt_at"] = next_attempt_at
                e["last_error"] = last_error
                e["dead"] = bool(dead)

    # ---- GAPISP v2.0 Task 3: Exam Box configs ----
    def upsert_exam_box(self, config):
        from .exam_box import ExamBoxConfig
        if not hasattr(self, "_exam_boxes"):
            self._exam_boxes = {}
        cfg = config if isinstance(config, ExamBoxConfig) else ExamBoxConfig.model_validate(config)
        cfg = cfg.with_updated_timestamp()
        self._exam_boxes[(cfg.tenant_id, cfg.exam_id)] = cfg
        return cfg

    def get_exam_box(self, tenant_id: str, exam_id: str):
        return getattr(self, "_exam_boxes", {}).get((tenant_id, exam_id))

    def list_exam_boxes(self, tenant_id: str | None = None):
        items = list(getattr(self, "_exam_boxes", {}).values())
        if tenant_id is not None:
            items = [c for c in items if c.tenant_id == tenant_id]
        items.sort(key=lambda c: (c.tenant_id, c.exam_id))
        return items

    def delete_exam_box(self, tenant_id: str, exam_id: str) -> bool:
        d = getattr(self, "_exam_boxes", None)
        if not d or (tenant_id, exam_id) not in d:
            return False
        del d[(tenant_id, exam_id)]
        return True

    # ---- GAPISP v2.0 Task 4: questions registry ----
    def save_question(self, tenant_id: str, question):
        from .schema import Question as _Q
        if not isinstance(question, _Q):
            question = _Q.model_validate(question)
        if not hasattr(self, "_questions"):
            self._questions = {}
        self._questions[(tenant_id, question.question_id)] = question
        return question

    def get_question(self, tenant_id: str, question_id: str):
        return getattr(self, "_questions", {}).get((tenant_id, question_id))

    def list_questions(self, tenant_id: str | None = None, exam_id: str | None = None):
        d = getattr(self, "_questions", {})
        items = []
        for (tid, _qid), q in d.items():
            if tenant_id is not None and tid != tenant_id:
                continue
            if exam_id is not None and q.exam_id != exam_id:
                continue
            items.append(q.model_copy(update={"tenant_id": tid}))
        items.sort(key=lambda q: q.question_id)
        return items

    # ------------------------------------------------- Task 9: overrides ----
    def set_submission_hash_form(self, submission_id: str, hash_form: str) -> None:
        if submission_id not in self._submissions:
            return
        self._hash_forms[submission_id] = hash_form

    def set_submission_hash_forms(self, mapping: dict) -> int:
        if not mapping:
            return 0
        count = 0
        for sid, hf in mapping.items():
            if sid in self._submissions:
                self._hash_forms[sid] = hf
                count += 1
        return count

    def save_override(self, record: dict) -> int:
        self._override_seq += 1
        oid = self._override_seq
        r = dict(record)
        r["override_id"] = oid
        r.setdefault("backfill_status", "pending")
        r.setdefault("backfill_progress", 0)
        r.setdefault("backfill_total", None)
        r.setdefault("backfill_completed_at", None)
        self._overrides[oid] = r
        return oid

    def get_override(self, override_id: int):
        return self._overrides.get(override_id)

    def list_overrides(self, tenant_id=None, question_id=None, status=None) -> list:
        items = list(self._overrides.values())
        if tenant_id is not None:
            items = [r for r in items if r.get("tenant_id") == tenant_id]
        if question_id is not None:
            items = [r for r in items if r.get("question_id") == question_id]
        if status is not None:
            items = [r for r in items if r.get("backfill_status") == status]
        return sorted(items, key=lambda r: r["override_id"])

    def update_override_progress(self, override_id: int, *, status: str, progress: int,
                                  total=None, completed_at=None) -> None:
        r = self._overrides.get(override_id)
        if r is None:
            return
        r["backfill_status"] = status
        r["backfill_progress"] = progress
        if total is not None:
            r["backfill_total"] = total
        if completed_at is not None:
            r["backfill_completed_at"] = completed_at

    def find_grade_submission_ids_for_override(self, tenant_id: str, question_id: str,
                                                rubric_version: str, hash_form: str,
                                                *, after_submission_id=None, limit=1000) -> list:
        """Rows inserted before migration 10 have NULL hash_form and are never
        returned. Backfill any legacy rows manually via a one-off script that
        re-normalizes answers, if needed."""
        out = []
        for sid in sorted(self._grades.keys()):
            g = self._grades[sid]
            if g.rubric_version != rubric_version:
                continue
            if self._tenant.get(sid, "default") != tenant_id:
                continue
            sub = self._submissions.get(sid)
            if sub is None or sub.question_id != question_id:
                continue
            if self._hash_forms.get(sid) != hash_form:
                continue
            if after_submission_id is not None and sid <= after_submission_id:
                continue
            out.append(sid)
            if len(out) >= limit:
                break
        return out

    def backfill_grades_batch(self, submission_ids: list, *, new_item_ids: list,
                               new_score: float, new_reason: str) -> int:
        count = 0
        for sid in submission_ids:
            g = self._grades.get(sid)
            if g is None:
                continue
            self._grades[sid] = g.model_copy(update={
                "item_ids": list(new_item_ids),
                "score": new_score,
                "reason": new_reason,
                "flags": ["teacher_override"],
                "tier": 0,
                "status": "auto",
            })
            self._status[sid] = "auto"
            count += 1
        return count

    # ------------------------------------------------- Task 6A: admin ----
    def get_system_state(self, key: str) -> str | None:
        return self._system_state.get(key)

    def set_system_state(self, key: str, value: str) -> None:
        self._system_state[key] = value

    def is_global_paused(self) -> bool:
        return self._system_state.get("global_paused", "false").lower() == "true"

    def set_global_paused(self, paused: bool) -> None:
        self._system_state["global_paused"] = "true" if paused else "false"

    def append_audit_entry(self, *, actor: str, action: str, target_type: str, target_id: str,
                           tenant_id: str | None = None, before: dict | None = None,
                           after: dict | None = None, notes: str | None = None) -> int:
        self._audit_seq += 1
        entry = {
            "id": self._audit_seq,
            "actor": actor,
            "action": action,
            "target_type": target_type,
            "target_id": target_id,
            "tenant_id": tenant_id,
            "before": before,
            "after": after,
            "notes": notes,
            "created_at": _utc_now_iso(),
        }
        self._audit_log.append(entry)
        if len(self._audit_log) > _AUDIT_LOG_MEMORY_CAP:
            del self._audit_log[: len(self._audit_log) - _AUDIT_LOG_MEMORY_CAP]
        return entry["id"]

    def list_audit_entries(self, *, tenant_id: str | None = None, action: str | None = None,
                           target_type: str | None = None, since: str | None = None,
                           limit: int = 100, after_id: int | None = None) -> list[dict]:
        since_dt = _parse_ts_utc(since) if since else None
        out = []
        for entry in reversed(self._audit_log):
            if tenant_id is not None and entry["tenant_id"] != tenant_id:
                continue
            if action is not None and entry["action"] != action:
                continue
            if target_type is not None and entry["target_type"] != target_type:
                continue
            if after_id is not None and entry["id"] >= after_id:
                continue
            if since_dt is not None:
                cdt = _parse_ts_utc(entry["created_at"])
                if cdt is None or cdt < since_dt:
                    continue
            out.append(dict(entry))
            if len(out) >= limit:
                break
        return out

    def upsert_provider_health(self, provider: str, *, breaker_state: str,
                               consecutive_failures: int,
                               last_error_message: str | None = None) -> None:
        now_iso = _utc_now_iso()
        existing = self._provider_health.get(provider)
        is_error = (breaker_state == "open") or (last_error_message is not None)
        last_error_at = now_iso if is_error else (existing["last_error_at"] if existing else None)
        err_msg = last_error_message if last_error_message is not None else (
            existing["last_error_message"] if existing else None
        )
        self._provider_health[provider] = {
            "provider": provider,
            "breaker_state": breaker_state,
            "consecutive_failures": int(consecutive_failures),
            "last_error_at": last_error_at,
            "last_error_message": err_msg,
            "updated_at": now_iso,
        }

    def get_provider_health(self, provider: str | None = None) -> list[dict]:
        if provider is not None:
            row = self._provider_health.get(provider)
            return [dict(row)] if row is not None else []
        return [dict(self._provider_health[k]) for k in sorted(self._provider_health)]

    def queue_health_summary(self, now_iso: str | None = None) -> dict:
        now_dt = _parse_ts_utc(now_iso) if now_iso else datetime.now(timezone.utc)
        cutoff_1m = now_dt - timedelta(seconds=60)
        cutoff_1h = now_dt - timedelta(hours=1)

        pending_by_q: dict[str, int] = {}
        pending_by_t: dict[str, int] = {}
        pending_total = 0
        recent_1m = 0

        for sid, sub in self._submissions.items():
            if self._status.get(sid) == "pending":
                pending_total += 1
                pending_by_q[sub.question_id] = pending_by_q.get(sub.question_id, 0) + 1
                tid = self._tenant.get(sid, "default")
                pending_by_t[tid] = pending_by_t.get(tid, 0) + 1
            rec_dt = _parse_ts_utc(self._received_at.get(sid))
            if rec_dt is not None and rec_dt >= cutoff_1m:
                recent_1m += 1

        graded_total = len(self._grades)
        review_total = 0
        graded_by_tier = {"0": 0, "1": 0, "2": 0, "3": 0}
        latencies: list[float] = []

        for sid, g in self._grades.items():
            if g.status == "review":
                review_total += 1
            tk = str(g.tier)
            if tk in graded_by_tier:
                graded_by_tier[tk] += 1
            g_dt = _parse_ts_utc(self._graded_at_iso.get(sid))
            r_dt = _parse_ts_utc(self._received_at.get(sid))
            if g_dt is not None and r_dt is not None and g_dt >= cutoff_1h:
                latencies.append(max(0.0, (g_dt - r_dt).total_seconds()))

        return {
            "pending_total": pending_total,
            "graded_total": graded_total,
            "review_total": review_total,
            "pending_by_question": [
                {"question_id": qid, "count": cnt}
                for qid, cnt in sorted(pending_by_q.items(), key=lambda kv: (-kv[1], kv[0]))
            ],
            "pending_by_tenant": [
                {"tenant_id": tid, "count": cnt}
                for tid, cnt in sorted(pending_by_t.items(), key=lambda kv: (-kv[1], kv[0]))
            ],
            "graded_by_tier": graded_by_tier,
            "submissions_per_sec_1m": recent_1m / 60.0,
            "p95_latency_seconds_1h": _percentile_95(latencies),
        }

    # ------------------------------------------------- Task 6B: teacher ----
    def rollup_summary(self, tenant_id: str, *, exam_id: str | None = None,
                       question_id: str | None = None) -> dict:
        # materialize into rollup tables when latency becomes an issue; Task 8 Redis may take this over.
        exam_map = {q.question_id: q.exam_id for q in self.list_questions(tenant_id=tenant_id)}
        allowed_qids: set[str] | None = None
        if exam_id is not None:
            allowed_qids = {q.question_id for q in self.list_questions(tenant_id=tenant_id, exam_id=exam_id)}
            if not allowed_qids:
                return {
                    "total_submissions": 0, "queued": 0, "graded": 0,
                    "in_review": 0, "failed": 0, "by_question": [],
                }
        total = queued = graded = in_review = failed = 0
        by_q: dict[str, dict] = {}
        for sid, sub in self._submissions.items():
            if self._tenant.get(sid, "default") != tenant_id:
                continue
            if question_id is not None and sub.question_id != question_id:
                continue
            if allowed_qids is not None and sub.question_id not in allowed_qids:
                continue
            status = self._status.get(sid)
            total += 1
            entry = by_q.setdefault(sub.question_id, {
                "question_id": sub.question_id,
                "exam_id": exam_map.get(sub.question_id, ""),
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
                g = self._grades.get(sid)
                if g is not None and (set(g.flags) & FAILED_FLAGS):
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
        for sid, g in self._grades.items():
            if self._tenant.get(sid, "default") != tenant_id:
                continue
            sub = self._submissions.get(sid)
            if sub is None or sub.question_id != question_id:
                continue
            if g.status not in ("auto", "review") or g.score is None or g.max_score <= 0:
                continue
            ratio = max(0.0, min(1.0, float(g.score) / float(g.max_score)))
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
        sids = sorted(self._submissions.keys())
        out = []
        for sid in sids:
            if self._tenant.get(sid, "default") != tenant_id:
                continue
            if self._status.get(sid) != "review":
                continue
            sub = self._submissions[sid]
            if question_id is not None and sub.question_id != question_id:
                continue
            if allowed_qids is not None and sub.question_id not in allowed_qids:
                continue
            if after_submission_id is not None and sid <= after_submission_id:
                continue
            g = self._grades.get(sid)
            out.append({
                "submission_id": sub.submission_id,
                "student_id": sub.student_id,
                "question_id": sub.question_id,
                "answer": sub.answer,
                "hash_form": self._hash_forms.get(sid),
                "grade": g.model_dump(mode="json") if g is not None else None,
            })
            if len(out) >= limit:
                break
        return out

    def get_submission_full(self, submission_id: str) -> dict | None:
        sub = self._submissions.get(submission_id)
        if sub is None:
            return None
        g = self._grades.get(submission_id)
        return {
            "submission_id": sub.submission_id,
            "student_id": sub.student_id,
            "question_id": sub.question_id,
            "answer": sub.answer,
            "hash_form": self._hash_forms.get(submission_id),
            "grade": g.model_dump(mode="json") if g is not None else None,
        }

    def get_student_question_grades(
        self,
        tenant_id: str,
        student_id: str,
        question_ids,
    ) -> list[tuple[str, str, Grade]]:
        qset = set(question_ids)
        if not qset:
            return []
        out: list[tuple[str, str, Grade]] = []
        for sid, sub in self._submissions.items():
            if self._tenant.get(sid, "default") != tenant_id or sub.student_id != student_id:
                continue
            if sub.question_id not in qset:
                continue
            g = self._grades.get(sid)
            if g is None:
                continue
            out.append((str(self._graded_at.get(sid, "")), sub.question_id, g))
        out.sort(key=lambda r: (r[1], r[2].submission_id))
        return out

    def list_exam_grades(
        self,
        tenant_id: str,
        question_ids,
        student_id: str | None = None,
    ) -> list[tuple[str, str, str, Grade]]:
        """Return (graded_at, student_id, question_id, Grade) without N+1 lookups."""
        qset = set(question_ids)
        if not qset:
            return []
        out: list[tuple[str, str, str, Grade]] = []
        for sid, sub in self._submissions.items():
            if self._tenant.get(sid, "default") != tenant_id:
                continue
            if student_id is not None and sub.student_id != student_id:
                continue
            if sub.question_id not in qset:
                continue
            g = self._grades.get(sid)
            if g is None:
                continue
            out.append((str(self._graded_at.get(sid, "")), sub.student_id, sub.question_id, g))
        out.sort(key=lambda r: (r[1], r[2], r[3].submission_id))
        return out

    def list_graded_submissions(
        self,
        tenant_id: str,
        question_id: str,
        *,
        limit: int = 200,
    ) -> list[tuple[Submission, Grade]]:
        out: list[tuple[Submission, Grade]] = []
        for sid, sub in self._submissions.items():
            if self._tenant.get(sid, "default") != tenant_id or sub.question_id != question_id:
                continue
            g = self._grades.get(sid)
            if g is None:
                continue
            out.append((sub, g))
        out.sort(key=lambda pair: pair[0].submission_id)
        return out[: max(0, int(limit))]

    # ------------------------------------------------- Task 8: queue ----
    def claim_submissions(self, submission_ids: list[str], worker_id: str, ttl_seconds: int) -> int:
        if not submission_ids:
            return 0
        now_dt = datetime.now(timezone.utc)
        expires_dt = now_dt + timedelta(seconds=int(ttl_seconds))
        self.expire_claims()
        claimed = 0
        for sid in submission_ids:
            existing = self._claims.get(sid)
            if existing is None:
                self._claims[sid] = (worker_id, now_dt, expires_dt)
                claimed += 1
        return claimed

    def get_claimed_ids(self, submission_ids: list[str], worker_id: str) -> set[str]:
        out: set[str] = set()
        for sid in submission_ids:
            existing = self._claims.get(sid)
            if existing is not None and existing[0] == worker_id:
                out.add(sid)
        return out

    def release_claims(self, submission_ids: list[str], worker_id: str) -> int:
        released = 0
        for sid in submission_ids:
            existing = self._claims.get(sid)
            if existing is not None and existing[0] == worker_id:
                del self._claims[sid]
                released += 1
        return released

    def expire_claims(self) -> int:
        now_dt = datetime.now(timezone.utc)
        expired = [sid for sid, (_wid, _cat, exp) in self._claims.items() if exp <= now_dt]
        for sid in expired:
            del self._claims[sid]
        return len(expired)

    def move_to_dead_letter(self, submission_id: str, question_id: str, tenant_id: str | None,
                            attempts: int, last_flags: list[str], reason: str) -> None:
        self._dead_letter_seq += 1
        self._dead_letter.append({
            "id": self._dead_letter_seq,
            "submission_id": submission_id,
            "question_id": question_id,
            "tenant_id": tenant_id,
            "attempts": int(attempts),
            "last_flags": list(last_flags),
            "reason": reason,
            "created_at": _utc_now_iso(),
        })

    def list_dead_letter(self, tenant_id: str | None = None, limit: int = 100) -> list[dict]:
        items = self._dead_letter
        if tenant_id is not None:
            items = [e for e in items if e["tenant_id"] == tenant_id]
        items = list(reversed(items))
        return [dict(e, last_flags=list(e["last_flags"])) for e in items[: int(limit)]]

    def get_dead_letter_count(self) -> int:
        return len(self._dead_letter)

    # --------------------------------------- Task 11: result links ----
    def save_student_result_token(self, *, token_hash: str, submission_id: str, tenant_id: str,
                                  student_id: str, exam_id: str, question_id: str,
                                  issued_at: str, expires_at: str) -> None:
        self._student_result_tokens[token_hash] = {
            "token_hash": token_hash,
            "submission_id": submission_id,
            "tenant_id": tenant_id,
            "student_id": student_id,
            "exam_id": exam_id,
            "question_id": question_id,
            "issued_at": issued_at,
            "expires_at": expires_at,
            "revoked_at": None,
            "used_count": 0,
            "last_used_at": None,
        }

    def get_student_result_token(self, token_hash: str) -> dict | None:
        rec = self._student_result_tokens.get(token_hash)
        return dict(rec) if rec is not None else None

    def increment_student_result_token_usage(self, token_hash: str, now_iso: str) -> None:
        rec = self._student_result_tokens.get(token_hash)
        if rec is not None:
            rec["used_count"] += 1
            rec["last_used_at"] = now_iso

    def revoke_student_result_token(self, token_hash: str, now_iso: str) -> bool:
        rec = self._student_result_tokens.get(token_hash)
        if rec is None or rec["revoked_at"] is not None:
            return False
        rec["revoked_at"] = now_iso
        return True

    def list_student_result_tokens(self, tenant_id: str | None = None,
                                   submission_id: str | None = None,
                                   limit: int = 100) -> list[dict]:
        items = list(self._student_result_tokens.values())
        if tenant_id is not None:
            items = [r for r in items if r["tenant_id"] == tenant_id]
        if submission_id is not None:
            items = [r for r in items if r["submission_id"] == submission_id]
        items.sort(key=lambda r: r["issued_at"], reverse=True)
        return [dict(r) for r in items[: int(limit)]]

    def cleanup_expired_student_result_tokens(self, now_iso: str) -> int:
        now_dt = _parse_ts_utc(now_iso)
        to_delete = []
        for th, rec in self._student_result_tokens.items():
            exp_dt = _parse_ts_utc(rec["expires_at"])
            if exp_dt is not None and now_dt is not None and exp_dt <= now_dt:
                to_delete.append(th)
        for th in to_delete:
            del self._student_result_tokens[th]
        return len(to_delete)

    # --------------------------------------- Task 11: exam token usage ----
    def get_exam_token_usage(self, tenant_id: str, exam_id: str, day: str) -> int:
        return int(self._exam_token_usage.get((tenant_id, exam_id, day), 0))

    def add_exam_token_usage(
        self, tenant_id: str, exam_id: str, day: str, tokens: int, *,
        prompt_tokens: int = 0, cached_prompt_tokens: int = 0,
        completion_tokens: int = 0, reasoning_tokens: int = 0,
    ) -> int:
        key = (tenant_id, exam_id, day)
        new_total = int(self._exam_token_usage.get(key, 0)) + int(tokens)
        self._exam_token_usage[key] = new_total
        bd = self._exam_token_breakdown.setdefault(key, {
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
        })
        bd["prompt_tokens"] += int(prompt_tokens)
        bd["cached_prompt_tokens"] += int(cached_prompt_tokens)
        bd["completion_tokens"] += int(completion_tokens)
        bd["reasoning_tokens"] += int(reasoning_tokens)
        return new_total

    def get_exam_token_breakdown(self, tenant_id: str, exam_id: str, day: str | None = None) -> dict:
        total_tokens = 0
        prompt_tokens = 0
        cached_prompt_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        for (t, e, d), tok in self._exam_token_usage.items():
            if t != tenant_id or e != exam_id or (day is not None and d != day):
                continue
            total_tokens += int(tok)
            bd = self._exam_token_breakdown.get((t, e, d), {})
            prompt_tokens += int(bd.get("prompt_tokens", 0))
            cached_prompt_tokens += int(bd.get("cached_prompt_tokens", 0))
            completion_tokens += int(bd.get("completion_tokens", 0))
            reasoning_tokens += int(bd.get("reasoning_tokens", 0))
        fresh_input = max(0, prompt_tokens - cached_prompt_tokens)
        hit_ratio = round(cached_prompt_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0
        return {
            "tokens_used": total_tokens,
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_prompt_tokens,
            "fresh_input_tokens": fresh_input,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "cache_hit_ratio": hit_ratio,
        }

    def list_exam_token_stats(self, *, tenant_id: str | None = None, exam_id: str | None = None) -> list[dict]:
        grouped: dict[tuple[str, str], dict] = {}
        for (t, e, d), tok in self._exam_token_usage.items():
            if tenant_id is not None and t != tenant_id:
                continue
            if exam_id is not None and e != exam_id:
                continue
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
            bd = self._exam_token_breakdown.get((t, e, d), {})
            pt = int(bd.get("prompt_tokens", 0))
            ct = int(bd.get("cached_prompt_tokens", 0))
            ot = int(bd.get("completion_tokens", 0))
            rt = int(bd.get("reasoning_tokens", 0))
            g["tokens_used"] += int(tok)
            g["prompt_tokens"] += pt
            g["cached_prompt_tokens"] += ct
            g["completion_tokens"] += ot
            g["reasoning_tokens"] += rt
            g["days"].append({
                "day": d,
                "tokens_used": int(tok),
                "prompt_tokens": pt,
                "cached_prompt_tokens": ct,
                "fresh_input_tokens": max(0, pt - ct),
                "completion_tokens": ot,
                "reasoning_tokens": rt,
            })
        rows = []
        for g in grouped.values():
            pt = g["prompt_tokens"]
            ct = g["cached_prompt_tokens"]
            g["fresh_input_tokens"] = max(0, pt - ct)
            g["cache_hit_ratio"] = round(ct / pt, 4) if pt > 0 else 0.0
            g["days"].sort(key=lambda r: r["day"], reverse=True)
            rows.append(g)
        rows.sort(key=lambda r: (r["tenant_id"], r["exam_id"]))
        return rows

    def get_exam_box_tokens_used_today(self, tenant_id: str, exam_id: str, today: str) -> int:
        return self.get_exam_token_usage(tenant_id, exam_id, today)

    def reset_exam_token_usage(self, tenant_id: str, exam_id: str, day: str) -> None:
        key = (tenant_id, exam_id, day)
        self._exam_token_usage[key] = 0
        self._exam_token_breakdown[key] = {
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
        }

# ------------------------------------------------------------- sqlite ----

class SqliteStore:
    """sqlite3-backed store. stdlib only; no extra dependencies."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path, check_same_thread=False)

    def ping(self) -> bool:
        try:
            self.conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def close(self) -> None:
        self.conn.close()

    def enqueue(self, submission: Submission) -> bool:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO submissions "
            "(submission_id, student_id, question_id, answer) "
            "VALUES (?, ?, ?, ?)",
            (submission.submission_id, submission.student_id,
             submission.question_id, submission.answer),
        )
        self.conn.commit()
        return cur.rowcount == 1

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
        cur = self.conn.execute(
            "INSERT INTO submissions "
            "(submission_id, student_id, question_id, answer, tenant_id, content_hash) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(submission_id) DO NOTHING",
            (submission.submission_id, submission.student_id,
             submission.question_id, submission.answer, tenant_id, content_hash),
        )
        if cur.rowcount == 1:
            self.conn.commit()
            return "accepted"
        row = self.conn.execute(
            "SELECT content_hash FROM submissions WHERE submission_id = ?",
            (submission.submission_id,),
        ).fetchone()
        self.conn.commit()
        stored = row[0] if row else None
        if stored is None or stored == content_hash:
            return "duplicate"
        return "conflict"


    def _check_usage(self, tenant_id, day, answer_chars, max_answers, max_chars):
        row = self.conn.execute(
            "SELECT answers, chars FROM tenant_usage WHERE tenant_id = ? AND day = ?",
            (tenant_id, day)
        ).fetchone()
        used_a, used_c = (row[0], row[1]) if row else (0, 0)
        if max_answers is not None and used_a >= max_answers:
            return True
        if max_chars is not None and used_c + answer_chars > max_chars:
            return True
        return False

    def _submission_exists(self, submission_id):
        row = self.conn.execute(
            "SELECT 1 FROM submissions WHERE submission_id = ?",
            (submission_id,)
        ).fetchone()
        return row is not None

    def _record_usage(self, tenant_id, day, chars):
        self.conn.execute(
            "INSERT INTO tenant_usage (tenant_id, day, answers, chars) VALUES (?, ?, 1, ?) "
            "ON CONFLICT(tenant_id, day) DO UPDATE SET answers = answers + 1, chars = chars + excluded.chars",
            (tenant_id, day, chars)
        )
        self.conn.commit()

    def enqueue_many_checked(self, items):
        results = []
        pending_usage: dict[tuple[str, str], list[int]] = {}
        try:
            for item in items:
                if len(item) == 3:
                    sub, tid, ch = item
                    day = None; answer_chars = 0; max_answers = None; max_chars = None
                else:
                    sub, tid, ch, day, answer_chars, max_answers, max_chars = item
                if day is not None and (max_answers is not None or max_chars is not None):
                    if not self._submission_exists(sub.submission_id):
                        row = self.conn.execute(
                            "SELECT answers, chars FROM tenant_usage WHERE tenant_id = ? AND day = ?",
                            (tid, day),
                        ).fetchone()
                        base_a, base_c = (row[0], row[1]) if row else (0, 0)
                        inc_a, inc_c = pending_usage.get((tid, day), [0, 0])
                        used_a, used_c = base_a + inc_a, base_c + inc_c
                        if (max_answers is not None and used_a >= max_answers) or (
                            max_chars is not None and used_c + answer_chars > max_chars
                        ):
                            results.append("daily_limit")
                            continue
                cur = self.conn.execute(
                    "INSERT INTO submissions (submission_id, student_id, question_id, answer, tenant_id, content_hash) "
                    "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(submission_id) DO NOTHING",
                    (sub.submission_id, sub.student_id, sub.question_id, sub.answer, tid, ch),
                )
                if cur.rowcount == 1:
                    results.append("accepted")
                    if day is not None:
                        acc = pending_usage.setdefault((tid, day), [0, 0])
                        acc[0] += 1
                        acc[1] += answer_chars
                else:
                    row = self.conn.execute(
                        "SELECT content_hash FROM submissions WHERE submission_id = ?",
                        (sub.submission_id,),
                    ).fetchone()
                    stored = row[0] if row else None
                    if stored is None or stored == ch:
                        results.append("duplicate")
                    else:
                        results.append("conflict")
            for (tid, day), (da, dc) in pending_usage.items():
                self.conn.execute(
                    "INSERT INTO tenant_usage (tenant_id, day, answers, chars) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(tenant_id, day) DO UPDATE SET answers = answers + excluded.answers, chars = chars + excluded.chars",
                    (tid, day, da, dc),
                )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return results

    def pending(self, question_id: str | None = None, *,
                limit: int | None = None) -> list[Submission]:
        sql = (
            "SELECT submission_id, student_id, question_id, answer "
            "FROM submissions WHERE status = 'pending'"
        )
        params: list = []
        if question_id is not None:
            sql += " AND question_id = ?"
            params.append(question_id)
        sql += " ORDER BY id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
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
        self.conn.execute(
            """INSERT OR REPLACE INTO grades
               (submission_id, item_ids, score, max_score, reason, tier,
                status, flags, model, provider, prompt_version, rubric_version)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                grade.submission_id,
                json.dumps(grade.item_ids, ensure_ascii=False),
                grade.score,
                grade.max_score,
                grade.reason,
                grade.tier,
                grade.status,
                json.dumps(grade.flags, ensure_ascii=False),
                grade.model,
                grade.provider,
                grade.prompt_version,
                grade.rubric_version,
            ),
        )
        self.conn.execute(
            "UPDATE submissions SET status = ? WHERE submission_id = ?",
            (grade.status, grade.submission_id),
        )
        self.conn.commit()

    def get_grade(self, submission_id: str) -> Grade | None:
        row = self.conn.execute(
            "SELECT submission_id, item_ids, score, max_score, reason, tier, "
            "status, flags, model, provider, prompt_version, rubric_version "
            "FROM grades WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()
        if row is None:
            return None
        return Grade(
            submission_id=row[0],
            item_ids=json.loads(row[1]),
            score=row[2],
            max_score=row[3],
            reason=row[4],
            tier=row[5],
            status=row[6],
            flags=json.loads(row[7]),
            model=row[8],
            provider=row[9],
            prompt_version=row[10],
            rubric_version=row[11],
        )

    def get_status(self, submission_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT status FROM submissions WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()
        return row[0] if row else None

    def create_tenant(self, tenant_id: str, name: str, key_id: str, secret: str) -> Tenant:
        self.conn.execute(
            "INSERT INTO tenants (tenant_id, name, key_id, secret, paused) VALUES (?, ?, ?, ?, 0)",
            (tenant_id, name, key_id, secret),
        )
        self.conn.commit()
        return self.get_tenant(tenant_id)

    def get_tenant(self, tenant_id: str) -> Tenant | None:
        row = self.conn.execute(
            "SELECT tenant_id, name, key_id, secret, paused, created_at, rate_per_s, burst, daily_answer_limit, daily_char_limit FROM tenants WHERE tenant_id = ?",
            (tenant_id,),
        ).fetchone()
        return tenant_from_row(row) if row else None

    def get_tenant_by_key(self, key_id: str) -> Tenant | None:
        row = self.conn.execute(
            "SELECT tenant_id, name, key_id, secret, paused, created_at, rate_per_s, burst, daily_answer_limit, daily_char_limit FROM tenants WHERE key_id = ?",
            (key_id,),
        ).fetchone()
        return tenant_from_row(row) if row else None

    def list_tenants(self) -> list[Tenant]:
        rows = self.conn.execute(
            "SELECT tenant_id, name, key_id, secret, paused, created_at, rate_per_s, burst, daily_answer_limit, daily_char_limit FROM tenants ORDER BY tenant_id"
        ).fetchall()
        return [tenant_from_row(r) for r in rows]

    def set_tenant_paused(self, tenant_id: str, paused: bool) -> None:
        cur = self.conn.execute("UPDATE tenants SET paused = ? WHERE tenant_id = ?", (1 if paused else 0, tenant_id))
        self.conn.commit()
        if cur.rowcount == 0:
            raise KeyError(tenant_id)

    def rotate_tenant_secret(self, tenant_id: str, new_secret: str) -> None:
        cur = self.conn.execute("UPDATE tenants SET secret = ? WHERE tenant_id = ?", (new_secret, tenant_id))
        self.conn.commit()
        if cur.rowcount == 0:
            raise KeyError(tenant_id)

    def set_tenant_limits(self, tenant_id: str, *,
                          rate_per_s=_UNSET, burst=_UNSET,
                          daily_answer_limit=_UNSET, daily_char_limit=_UNSET) -> None:
        sets = []
        params = []
        if rate_per_s is not _UNSET:
            if rate_per_s is not None and rate_per_s < 0:
                raise ValueError("rate_per_s must be >= 0")
            sets.append("rate_per_s = ?")
            params.append(rate_per_s)
        if burst is not _UNSET:
            if burst is not None and burst < 1:
                raise ValueError("burst must be >= 1")
            sets.append("burst = ?")
            params.append(burst)
        if daily_answer_limit is not _UNSET:
            if daily_answer_limit is not None and daily_answer_limit < 0:
                raise ValueError("daily_answer_limit must be >= 0")
            sets.append("daily_answer_limit = ?")
            params.append(daily_answer_limit)
        if daily_char_limit is not _UNSET:
            if daily_char_limit is not None and daily_char_limit < 0:
                raise ValueError("daily_char_limit must be >= 0")
            sets.append("daily_char_limit = ?")
            params.append(daily_char_limit)
        if not sets:
            return
        params.append(tenant_id)
        cur = self.conn.execute(
            "UPDATE tenants SET " + ", ".join(sets) + " WHERE tenant_id = ?", params)
        self.conn.commit()
        if cur.rowcount == 0:
            raise KeyError(tenant_id)


    # ---- H8 ----
    def pending_page(self, question_id, *, limit, after_id=0, exclude_tenants=()):
        sql = ("SELECT id, submission_id, student_id, question_id, answer "
               "FROM submissions WHERE status = 'pending' AND question_id = ? AND id > ?")
        params = [question_id, int(after_id)]
        if exclude_tenants:
            sql += " AND tenant_id NOT IN (" + ",".join("?" for _ in exclude_tenants) + ")"
            params.extend(exclude_tenants)
        sql += " ORDER BY id ASC LIMIT ?"
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        return [(r[0], Submission(submission_id=r[1], student_id=r[2],
                                  question_id=r[3], answer=r[4])) for r in rows]

    def pending_question_ids(self):
        rows = self.conn.execute(
            "SELECT DISTINCT question_id FROM submissions WHERE status = 'pending' "
            "ORDER BY question_id"
        ).fetchall()
        return [r[0] for r in rows]

    def count_pending(self, question_id):
        row = self.conn.execute(
            "SELECT COUNT(*) FROM submissions WHERE status = 'pending' AND question_id = ?",
            (question_id,),
        ).fetchone()
        return int(row[0])

    def save_grades(self, grades):
        grades = list(grades)
        if not grades:
            return
        try:
            for g in grades:
                self.conn.execute(
                    """INSERT OR REPLACE INTO grades
                       (submission_id, item_ids, score, max_score, reason, tier,
                        status, flags, model, provider, prompt_version, rubric_version)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (g.submission_id, json.dumps(g.item_ids, ensure_ascii=False),
                     g.score, g.max_score, g.reason, g.tier, g.status,
                     json.dumps(g.flags, ensure_ascii=False), g.model, g.provider,
                     g.prompt_version, g.rubric_version),
                )
                self.conn.execute(
                    "UPDATE submissions SET status = ? WHERE submission_id = ?",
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
            for sid in ids:
                row = self.conn.execute(
                    "UPDATE submissions SET attempts = attempts + 1 "
                    "WHERE submission_id = ? RETURNING attempts", (sid,),
                ).fetchone()
                if row is not None:
                    out[sid] = row[0]
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return out

    def get_attempts(self, submission_id):
        row = self.conn.execute(
            "SELECT attempts FROM submissions WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()
        return row[0] if row else 0

    def paused_tenants(self):
        rows = self.conn.execute("SELECT tenant_id FROM tenants WHERE paused = 1").fetchall()
        return [r[0] for r in rows]

    def try_acquire_worker_lock(self):
        return True    # ---- H9 ----
    def grades_page(self, tenant_id, *, after=None, limit=1000):
        sql = ("SELECT g.submission_id, g.item_ids, g.score, g.max_score, g.reason, g.tier, "
               "g.status, g.flags, g.model, g.provider, g.prompt_version, g.rubric_version, g.graded_at "
               "FROM grades g JOIN submissions s ON g.submission_id = s.submission_id "
               "WHERE s.tenant_id = ?")
        params = [tenant_id]
        if after is not None:
            sql += " AND (g.graded_at, g.submission_id) > (?, ?)"
            params.extend([after[0], after[1]])
        sql += " ORDER BY g.graded_at ASC, g.submission_id ASC LIMIT ?"
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        return [(r[12], Grade(submission_id=r[0], item_ids=json.loads(r[1]), score=r[2],
                              max_score=r[3], reason=r[4], tier=r[5], status=r[6],
                              flags=json.loads(r[7]), model=r[8], provider=r[9],
                              prompt_version=r[10], rubric_version=r[11])) for r in rows]

    def grades_lookup(self, tenant_id, submission_ids):
        ids = list(submission_ids)
        if not ids:
            return {}
        ph = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            "SELECT s.submission_id, g.item_ids, g.score, g.max_score, g.reason, g.tier, "
            "g.status, g.flags, g.model, g.provider, g.prompt_version, g.rubric_version "
            "FROM submissions s LEFT JOIN grades g ON s.submission_id = g.submission_id "
            f"WHERE s.tenant_id = ? AND s.submission_id IN ({ph})",
            [tenant_id] + ids).fetchall()
        out = {}
        for r in rows:
            if r[1] is None:
                out[r[0]] = None
            else:
                out[r[0]] = Grade(submission_id=r[0], item_ids=json.loads(r[1]), score=r[2],
                                  max_score=r[3], reason=r[4], tier=r[5], status=r[6],
                                  flags=json.loads(r[7]), model=r[8], provider=r[9],
                                  prompt_version=r[10], rubric_version=r[11])
        return out

    # ---- H10 ----
    def set_tenant_webhook(self, tenant_id, url):
        cur = self.conn.execute("UPDATE tenants SET webhook_url = ? WHERE tenant_id = ?", (url, tenant_id))
        self.conn.commit()
        if cur.rowcount == 0:
            raise KeyError(tenant_id)

    def get_tenant_webhook(self, tenant_id):
        row = self.conn.execute("SELECT webhook_url FROM tenants WHERE tenant_id = ?", (tenant_id,)).fetchone()
        return row[0] if row else None

    def enqueue_webhook_event(self, tenant_id, payload, now_iso):
        is_student_event = '"student_exam_completed"' in (payload or "")
        if not is_student_event:
            row = self.conn.execute(
                "SELECT 1 FROM webhook_outbox WHERE tenant_id = ? AND delivered_at IS NULL AND attempts = 0 "
                "AND payload NOT LIKE '%\"student_exam_completed\"%'",
                (tenant_id,)).fetchone()
            if row is not None:
                return None
        cur = self.conn.execute(
            "INSERT INTO webhook_outbox (tenant_id, payload, attempts, next_attempt_at, dead) "
            "VALUES (?, ?, 0, ?, 0)", (tenant_id, payload, now_iso))
        self.conn.commit()
        return cur.lastrowid

    def webhook_due(self, now_iso, limit=100):
        rows = self.conn.execute(
            "SELECT id, tenant_id, payload, attempts FROM webhook_outbox "
            "WHERE delivered_at IS NULL AND dead = 0 AND next_attempt_at <= ? "
            "ORDER BY next_attempt_at, id LIMIT ?", (now_iso, int(limit))).fetchall()
        return [{"id": r[0], "tenant_id": r[1], "payload": r[2], "attempts": r[3]} for r in rows]

    def webhook_mark_delivered(self, event_id, now_iso):
        self.conn.execute("UPDATE webhook_outbox SET delivered_at = ? WHERE id = ?", (now_iso, event_id))
        self.conn.commit()

    def webhook_mark_failed(self, event_id, attempts, next_attempt_at, last_error, dead):
        self.conn.execute(
            "UPDATE webhook_outbox SET attempts = ?, next_attempt_at = ?, last_error = ?, dead = ? WHERE id = ?",
            (attempts, next_attempt_at, last_error, 1 if dead else 0, event_id))
        self.conn.commit()

    # ---- GAPISP v2.0 Task 3: Exam Box configs ----
    def upsert_exam_box(self, config):
        from .exam_box import ExamBoxConfig
        cfg = config if isinstance(config, ExamBoxConfig) else ExamBoxConfig.model_validate(config)
        cfg = cfg.with_updated_timestamp()
        self.conn.execute(
            "INSERT INTO exam_boxes (tenant_id, exam_id, config_json, updated_at) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(tenant_id, exam_id) DO UPDATE SET "
            "config_json = excluded.config_json, updated_at = excluded.updated_at",
            (cfg.tenant_id, cfg.exam_id, cfg.model_dump_json(), cfg.updated_at),
        )
        self.conn.commit()
        return cfg

    def get_exam_box(self, tenant_id: str, exam_id: str):
        from .exam_box import ExamBoxConfig
        row = self.conn.execute(
            "SELECT config_json, updated_at FROM exam_boxes WHERE tenant_id = ? AND exam_id = ?",
            (tenant_id, exam_id),
        ).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        data["updated_at"] = row[1]
        return ExamBoxConfig.model_validate(data)

    def list_exam_boxes(self, tenant_id: str | None = None):
        from .exam_box import ExamBoxConfig
        if tenant_id is not None:
            rows = self.conn.execute(
                "SELECT config_json, updated_at FROM exam_boxes WHERE tenant_id = ? ORDER BY exam_id",
                (tenant_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT config_json, updated_at FROM exam_boxes ORDER BY tenant_id, exam_id",
            ).fetchall()
        out = []
        for raw, updated_at in rows:
            data = json.loads(raw)
            data["updated_at"] = updated_at
            out.append(ExamBoxConfig.model_validate(data))
        return out

    def delete_exam_box(self, tenant_id: str, exam_id: str) -> bool:
        cur = self.conn.execute(
            "DELETE FROM exam_boxes WHERE tenant_id = ? AND exam_id = ?",
            (tenant_id, exam_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    # ---- GAPISP v2.0 Task 4: questions registry ----
    def save_question(self, tenant_id: str, question):
        from .schema import Question as _Q
        if not isinstance(question, _Q):
            question = _Q.model_validate(question)
        self.conn.execute(
            "INSERT INTO questions (tenant_id, question_id, exam_id, rubric_version, question_json, updated_at) "
            "VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(tenant_id, question_id) DO UPDATE SET "
            "exam_id = excluded.exam_id, "
            "rubric_version = excluded.rubric_version, "
            "question_json = excluded.question_json, "
            "updated_at = CURRENT_TIMESTAMP",
            (tenant_id, question.question_id, question.exam_id,
             question.rubric_version,
             json.dumps(question.model_dump(mode="json"), ensure_ascii=False)),
        )
        self.conn.commit()
        return question

    def get_question(self, tenant_id: str, question_id: str):
        from .schema import Question as _Q
        row = self.conn.execute(
            "SELECT question_json FROM questions WHERE tenant_id = ? AND question_id = ?",
            (tenant_id, question_id),
        ).fetchone()
        if row is None:
            return None
        return _Q.model_validate(json.loads(row[0]))

    def list_questions(self, tenant_id: str | None = None, exam_id: str | None = None):
        from .schema import Question as _Q
        sql = "SELECT question_json, tenant_id FROM questions WHERE 1=1"
        params = []
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        if exam_id is not None:
            sql += " AND exam_id = ?"
            params.append(exam_id)
        sql += " ORDER BY question_id"
        rows = self.conn.execute(sql, params).fetchall()
        return [_Q.model_validate(json.loads(r[0])).model_copy(update={"tenant_id": r[1]}) for r in rows]

    # ------------------------------------------------- Task 9: overrides ----
    def set_submission_hash_form(self, submission_id: str, hash_form: str) -> None:
        self.conn.execute(
            "UPDATE submissions SET hash_form = ? WHERE submission_id = ?",
            (hash_form, submission_id),
        )
        self.conn.commit()

    def set_submission_hash_forms(self, mapping: dict) -> int:
        if not mapping:
            return 0
        count = 0
        for sid, hf in mapping.items():
            cur = self.conn.execute(
                "UPDATE submissions SET hash_form = ? WHERE submission_id = ?",
                (hf, sid),
            )
            count += cur.rowcount
        self.conn.commit()
        return count

    def save_override(self, record: dict) -> int:
        import json as _json
        old_ids = record.get("old_item_ids")
        cur = self.conn.execute(
            "INSERT INTO overrides (tenant_id, exam_id, question_id, rubric_version, "
            "answer_hash, cache_key, old_item_ids, new_item_ids, teacher_id, reason, "
            "backfill_status, backfill_progress, backfill_total) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (record["tenant_id"], record["exam_id"], record["question_id"],
             record["rubric_version"], record["answer_hash"], record["cache_key"],
             _json.dumps(old_ids, ensure_ascii=False) if old_ids is not None else None,
             _json.dumps(record["new_item_ids"], ensure_ascii=False),
             record["teacher_id"], record["reason"],
             record.get("backfill_status", "pending"),
             record.get("backfill_progress", 0),
             record.get("backfill_total")),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_override(self, override_id: int):
        import json as _json
        row = self.conn.execute(
            "SELECT override_id, tenant_id, exam_id, question_id, rubric_version, "
            "answer_hash, cache_key, old_item_ids, new_item_ids, teacher_id, reason, "
            "created_at, backfill_status, backfill_progress, backfill_total, "
            "backfill_completed_at FROM overrides WHERE override_id = ?",
            (override_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "override_id": row[0], "tenant_id": row[1], "exam_id": row[2],
            "question_id": row[3], "rubric_version": row[4], "answer_hash": row[5],
            "cache_key": row[6],
            "old_item_ids": _json.loads(row[7]) if row[7] is not None else None,
            "new_item_ids": _json.loads(row[8]),
            "teacher_id": row[9], "reason": row[10], "created_at": row[11],
            "backfill_status": row[12], "backfill_progress": row[13],
            "backfill_total": row[14], "backfill_completed_at": row[15],
        }

    def list_overrides(self, tenant_id=None, question_id=None, status=None) -> list:
        import json as _json
        sql = ("SELECT override_id, tenant_id, exam_id, question_id, rubric_version, "
               "answer_hash, cache_key, old_item_ids, new_item_ids, teacher_id, reason, "
               "created_at, backfill_status, backfill_progress, backfill_total, "
               "backfill_completed_at FROM overrides WHERE 1=1")
        params = []
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        if question_id is not None:
            sql += " AND question_id = ?"
            params.append(question_id)
        if status is not None:
            sql += " AND backfill_status = ?"
            params.append(status)
        sql += " ORDER BY override_id ASC"
        rows = self.conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            out.append({
                "override_id": r[0], "tenant_id": r[1], "exam_id": r[2],
                "question_id": r[3], "rubric_version": r[4], "answer_hash": r[5],
                "cache_key": r[6],
                "old_item_ids": _json.loads(r[7]) if r[7] is not None else None,
                "new_item_ids": _json.loads(r[8]),
                "teacher_id": r[9], "reason": r[10], "created_at": r[11],
                "backfill_status": r[12], "backfill_progress": r[13],
                "backfill_total": r[14], "backfill_completed_at": r[15],
            })
        return out

    def update_override_progress(self, override_id: int, *, status: str, progress: int,
                                  total=None, completed_at=None) -> None:
        if completed_at is not None and total is not None:
            self.conn.execute(
                "UPDATE overrides SET backfill_status = ?, backfill_progress = ?, "
                "backfill_total = ?, backfill_completed_at = ? WHERE override_id = ?",
                (status, progress, total, completed_at, override_id),
            )
        elif total is not None:
            self.conn.execute(
                "UPDATE overrides SET backfill_status = ?, backfill_progress = ?, "
                "backfill_total = ? WHERE override_id = ?",
                (status, progress, total, override_id),
            )
        else:
            self.conn.execute(
                "UPDATE overrides SET backfill_status = ?, backfill_progress = ? "
                "WHERE override_id = ?",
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
               "WHERE s.tenant_id = ? AND s.question_id = ? "
               "AND g.rubric_version = ? AND s.hash_form = ?")
        params = [tenant_id, question_id, rubric_version, hash_form]
        if after_submission_id is not None:
            sql += " AND g.submission_id > ?"
            params.append(after_submission_id)
        sql += " ORDER BY g.submission_id ASC LIMIT ?"
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        return [r[0] for r in rows]

    def backfill_grades_batch(self, submission_ids: list, *, new_item_ids: list,
                               new_score: float, new_reason: str) -> int:
        if not submission_ids:
            return 0
        import json as _json
        ph = ",".join("?" for _ in submission_ids)
        item_ids_json = _json.dumps(list(new_item_ids), ensure_ascii=False)
        flags_json = _json.dumps(["teacher_override"], ensure_ascii=False)
        cur = self.conn.execute(
            "UPDATE grades SET item_ids = ?, score = ?, reason = ?, flags = ?, tier = ?, status = ? "
            "WHERE submission_id IN (%s)" % ph,
            [item_ids_json, new_score, new_reason, flags_json, 0, "auto"] + list(submission_ids),
        )
        self.conn.execute(
            "UPDATE submissions SET status = ? WHERE submission_id IN (%s)" % ph,
            ["auto"] + list(submission_ids),
        )
        self.conn.commit()
        return cur.rowcount

    # ------------------------------------------------- Task 6A: admin ----
    def get_system_state(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM system_state WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_system_state(self, key: str, value: str) -> None:
        now_iso = _utc_now_iso()
        self.conn.execute(
            "INSERT INTO system_state (key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (key, value, now_iso),
        )
        self.conn.commit()

    def is_global_paused(self) -> bool:
        val = self.get_system_state("global_paused")
        return val is not None and val.lower() == "true"

    def set_global_paused(self, paused: bool) -> None:
        now_iso = _utc_now_iso()
        self.conn.execute(
            "INSERT INTO system_state (key, value, updated_at) VALUES ('global_paused', ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            ("true" if paused else "false", now_iso),
        )
        self.conn.commit()

    def append_audit_entry(self, *, actor: str, action: str, target_type: str, target_id: str,
                           tenant_id: str | None = None, before: dict | None = None,
                           after: dict | None = None, notes: str | None = None) -> int:
        now_iso = _utc_now_iso()
        cur = self.conn.execute(
            "INSERT INTO admin_audit_log "
            "(actor, action, target_type, target_id, tenant_id, before_json, after_json, notes, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                actor, action, target_type, target_id, tenant_id,
                json.dumps(before, ensure_ascii=False) if before is not None else None,
                json.dumps(after, ensure_ascii=False) if after is not None else None,
                notes, now_iso,
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def list_audit_entries(self, *, tenant_id: str | None = None, action: str | None = None,
                           target_type: str | None = None, since: str | None = None,
                           limit: int = 100, after_id: int | None = None) -> list[dict]:
        sql = (
            "SELECT id, actor, action, target_type, target_id, tenant_id, "
            "before_json, after_json, notes, created_at FROM admin_audit_log WHERE 1=1"
        )
        params: list = []
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        if action is not None:
            sql += " AND action = ?"
            params.append(action)
        if target_type is not None:
            sql += " AND target_type = ?"
            params.append(target_type)
        if after_id is not None:
            sql += " AND id < ?"
            params.append(int(after_id))
        sql += " ORDER BY id DESC"
        since_dt = _parse_ts_utc(since) if since else None
        if since_dt is None:
            sql += " LIMIT ?"
            params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            if since_dt is not None:
                cdt = _parse_ts_utc(r[9])
                if cdt is None or cdt < since_dt:
                    continue
            out.append({
                "id": r[0],
                "actor": r[1],
                "action": r[2],
                "target_type": r[3],
                "target_id": r[4],
                "tenant_id": r[5],
                "before": json.loads(r[6]) if r[6] is not None else None,
                "after": json.loads(r[7]) if r[7] is not None else None,
                "notes": r[8],
                "created_at": r[9],
            })
            if len(out) >= limit:
                break
        return out

    def upsert_provider_health(self, provider: str, *, breaker_state: str,
                               consecutive_failures: int,
                               last_error_message: str | None = None) -> None:
        now_iso = _utc_now_iso()
        is_error = (breaker_state == "open") or (last_error_message is not None)
        err_at = now_iso if is_error else None
        self.conn.execute(
            "INSERT INTO provider_health "
            "(provider, breaker_state, consecutive_failures, last_error_at, last_error_message, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(provider) DO UPDATE SET "
            "breaker_state = excluded.breaker_state, "
            "consecutive_failures = excluded.consecutive_failures, "
            "last_error_at = COALESCE(excluded.last_error_at, provider_health.last_error_at), "
            "last_error_message = COALESCE(excluded.last_error_message, provider_health.last_error_message), "
            "updated_at = excluded.updated_at",
            (provider, breaker_state, int(consecutive_failures), err_at, last_error_message, now_iso),
        )
        self.conn.commit()

    def get_provider_health(self, provider: str | None = None) -> list[dict]:
        if provider is not None:
            rows = self.conn.execute(
                "SELECT provider, breaker_state, consecutive_failures, last_error_at, last_error_message, updated_at "
                "FROM provider_health WHERE provider = ?",
                (provider,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT provider, breaker_state, consecutive_failures, last_error_at, last_error_message, updated_at "
                "FROM provider_health ORDER BY provider ASC",
            ).fetchall()
        return [
            {
                "provider": r[0],
                "breaker_state": r[1],
                "consecutive_failures": r[2],
                "last_error_at": r[3],
                "last_error_message": r[4],
                "updated_at": r[5],
            }
            for r in rows
        ]

    def queue_health_summary(self, now_iso: str | None = None) -> dict:
        now_dt = _parse_ts_utc(now_iso) if now_iso else datetime.now(timezone.utc)
        cutoff_1m = now_dt - timedelta(seconds=60)
        cutoff_1h = now_dt - timedelta(hours=1)

        pending_total = int(self.conn.execute(
            "SELECT COUNT(*) FROM submissions WHERE status = 'pending'"
        ).fetchone()[0])
        graded_total = int(self.conn.execute("SELECT COUNT(*) FROM grades").fetchone()[0])
        review_total = int(self.conn.execute(
            "SELECT COUNT(*) FROM grades WHERE status = 'review'"
        ).fetchone()[0])

        pq_rows = self.conn.execute(
            "SELECT question_id, COUNT(*) AS cnt FROM submissions "
            "WHERE status = 'pending' GROUP BY question_id ORDER BY cnt DESC, question_id ASC"
        ).fetchall()
        pt_rows = self.conn.execute(
            "SELECT tenant_id, COUNT(*) AS cnt FROM submissions "
            "WHERE status = 'pending' GROUP BY tenant_id ORDER BY cnt DESC, tenant_id ASC"
        ).fetchall()

        tier_rows = self.conn.execute(
            "SELECT tier, COUNT(*) FROM grades GROUP BY tier"
        ).fetchall()
        graded_by_tier = {"0": 0, "1": 0, "2": 0, "3": 0}
        for t, cnt in tier_rows:
            tk = str(t)
            if tk in graded_by_tier:
                graded_by_tier[tk] = int(cnt)

        rec_rows = self.conn.execute("SELECT received_at FROM submissions").fetchall()
        recent_1m = 0
        for (ts,) in rec_rows:
            dt = _parse_ts_utc(ts)
            if dt is not None and dt >= cutoff_1m:
                recent_1m += 1

        lat_rows = self.conn.execute(
            "SELECT g.graded_at, s.received_at "
            "FROM grades g JOIN submissions s ON g.submission_id = s.submission_id"
        ).fetchall()
        latencies: list[float] = []
        for g_ts, r_ts in lat_rows:
            g_dt = _parse_ts_utc(g_ts)
            r_dt = _parse_ts_utc(r_ts)
            if g_dt is not None and r_dt is not None and g_dt >= cutoff_1h:
                latencies.append(max(0.0, (g_dt - r_dt).total_seconds()))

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
            "WHERE s.tenant_id = ?"
        )
        params: list = [tenant_id]
        if question_id is not None:
            sql += " AND s.question_id = ?"
            params.append(question_id)
        if allowed_qids is not None:
            ph = ",".join("?" for _ in allowed_qids)
            sql += f" AND s.question_id IN ({ph})"
            params.extend(sorted(allowed_qids))
        rows = self.conn.execute(sql, params).fetchall()
        total = queued = graded = in_review = failed = 0
        by_q: dict[str, dict] = {}
        for _sid, qid, status, flags_json in rows:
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
                flags = json.loads(flags_json) if flags_json is not None else []
                if set(flags) & FAILED_FLAGS:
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
        rows = self.conn.execute(
            "SELECT g.score, g.max_score FROM grades g "
            "JOIN submissions s ON g.submission_id = s.submission_id "
            "WHERE s.tenant_id = ? AND s.question_id = ? "
            "AND g.status IN ('auto', 'review') AND g.score IS NOT NULL AND g.max_score > 0",
            (tenant_id, question_id),
        ).fetchall()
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
            "WHERE s.tenant_id = ? AND s.status = 'review'"
        )
        params: list = [tenant_id]
        if question_id is not None:
            sql += " AND s.question_id = ?"
            params.append(question_id)
        if allowed_qids is not None:
            ph = ",".join("?" for _ in allowed_qids)
            sql += f" AND s.question_id IN ({ph})"
            params.extend(sorted(allowed_qids))
        if after_submission_id is not None:
            sql += " AND s.submission_id > ?"
            params.append(after_submission_id)
        sql += " ORDER BY s.submission_id ASC LIMIT ?"
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            grade_dict = None
            if r[5] is not None:
                grade_dict = Grade(
                    submission_id=r[5], item_ids=json.loads(r[6]), score=r[7], max_score=r[8],
                    reason=r[9], tier=r[10], status=r[11], flags=json.loads(r[12]),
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
        r = self.conn.execute(
            "SELECT s.submission_id, s.student_id, s.question_id, s.answer, s.hash_form, "
            "g.submission_id, g.item_ids, g.score, g.max_score, g.reason, g.tier, "
            "g.status, g.flags, g.model, g.provider, g.prompt_version, g.rubric_version "
            "FROM submissions s LEFT JOIN grades g ON s.submission_id = g.submission_id "
            "WHERE s.submission_id = ?",
            (submission_id,),
        ).fetchone()
        if r is None:
            return None
        grade_dict = None
        if r[5] is not None:
            grade_dict = Grade(
                submission_id=r[5], item_ids=json.loads(r[6]), score=r[7], max_score=r[8],
                reason=r[9], tier=r[10], status=r[11], flags=json.loads(r[12]),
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
        placeholders = ",".join("?" for _ in qids)
        rows = self.conn.execute(
            "SELECT g.graded_at, s.question_id, g.submission_id, g.item_ids, g.score, "
            "g.max_score, g.reason, g.tier, g.status, g.flags, g.model, g.provider, "
            "g.prompt_version, g.rubric_version "
            "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
            f"WHERE s.tenant_id = ? AND s.student_id = ? AND s.question_id IN ({placeholders}) "
            "ORDER BY s.question_id, s.submission_id",
            (tenant_id, student_id, *qids),
        ).fetchall()
        out: list[tuple[str, str, Grade]] = []
        for r in rows:
            out.append((
                str(r[0]),
                r[1],
                Grade(
                    submission_id=r[2], item_ids=json.loads(r[3]), score=r[4], max_score=r[5],
                    reason=r[6], tier=r[7], status=r[8], flags=json.loads(r[9]),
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
        placeholders = ",".join("?" for _ in qids)
        if student_id is not None:
            sql = (
                "SELECT g.graded_at, s.student_id, s.question_id, g.submission_id, g.item_ids, g.score, "
                "g.max_score, g.reason, g.tier, g.status, g.flags, g.model, g.provider, "
                "g.prompt_version, g.rubric_version "
                "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
                f"WHERE s.tenant_id = ? AND s.student_id = ? AND s.question_id IN ({placeholders}) "
                "ORDER BY s.student_id, s.question_id, s.submission_id"
            )
            params = (tenant_id, student_id, *qids)
        else:
            sql = (
                "SELECT g.graded_at, s.student_id, s.question_id, g.submission_id, g.item_ids, g.score, "
                "g.max_score, g.reason, g.tier, g.status, g.flags, g.model, g.provider, "
                "g.prompt_version, g.rubric_version "
                "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
                f"WHERE s.tenant_id = ? AND s.question_id IN ({placeholders}) "
                "ORDER BY s.student_id, s.question_id, s.submission_id"
            )
            params = (tenant_id, *qids)
        rows = self.conn.execute(sql, params).fetchall()
        out: list[tuple[str, str, str, Grade]] = []
        for r in rows:
            out.append((
                str(r[0]),
                r[1],
                r[2],
                Grade(
                    submission_id=r[3], item_ids=json.loads(r[4]), score=r[5], max_score=r[6],
                    reason=r[7], tier=r[8], status=r[9], flags=json.loads(r[10]),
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
        rows = self.conn.execute(
            "SELECT s.submission_id, s.student_id, s.question_id, s.answer, "
            "g.item_ids, g.score, g.max_score, g.reason, g.tier, g.status, "
            "g.flags, g.model, g.provider, g.prompt_version, g.rubric_version "
            "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
            "WHERE s.tenant_id = ? AND s.question_id = ? "
            "ORDER BY s.submission_id LIMIT ?",
            (tenant_id, question_id, lim),
        ).fetchall()
        out: list[tuple[Submission, Grade]] = []
        for r in rows:
            sub = Submission(submission_id=r[0], student_id=r[1], question_id=r[2], answer=r[3])
            g = Grade(
                submission_id=r[0], item_ids=json.loads(r[4]), score=r[5], max_score=r[6],
                reason=r[7], tier=r[8], status=r[9], flags=json.loads(r[10]),
                model=r[11], provider=r[12], prompt_version=r[13], rubric_version=r[14],
            )
            out.append((sub, g))
        return out

    # ------------------------------------------------- Task 8: queue ----
    def claim_submissions(self, submission_ids: list[str], worker_id: str, ttl_seconds: int) -> int:
        if not submission_ids:
            return 0
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        expires_iso = (now_dt + timedelta(seconds=int(ttl_seconds))).isoformat()
        self.conn.execute("DELETE FROM queue_claims WHERE expires_at <= ?", (now_iso,))
        claimed = 0
        for sid in submission_ids:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO queue_claims (submission_id, worker_id, claimed_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (sid, worker_id, now_iso, expires_iso),
            )
            claimed += cur.rowcount
        self.conn.commit()
        return claimed

    def get_claimed_ids(self, submission_ids: list[str], worker_id: str) -> set[str]:
        if not submission_ids:
            return set()
        ph = ",".join("?" for _ in submission_ids)
        rows = self.conn.execute(
            f"SELECT submission_id FROM queue_claims WHERE worker_id = ? AND submission_id IN ({ph})",
            [worker_id] + list(submission_ids),
        ).fetchall()
        return {r[0] for r in rows}

    def release_claims(self, submission_ids: list[str], worker_id: str) -> int:
        if not submission_ids:
            return 0
        ph = ",".join("?" for _ in submission_ids)
        cur = self.conn.execute(
            f"DELETE FROM queue_claims WHERE worker_id = ? AND submission_id IN ({ph})",
            [worker_id] + list(submission_ids),
        )
        self.conn.commit()
        return int(cur.rowcount)

    def expire_claims(self) -> int:
        now_iso = _utc_now_iso()
        cur = self.conn.execute("DELETE FROM queue_claims WHERE expires_at <= ?", (now_iso,))
        self.conn.commit()
        return int(cur.rowcount)

    def move_to_dead_letter(self, submission_id: str, question_id: str, tenant_id: str | None,
                            attempts: int, last_flags: list[str], reason: str) -> None:
        now_iso = _utc_now_iso()
        self.conn.execute(
            "INSERT INTO dead_letter_submissions "
            "(submission_id, question_id, tenant_id, attempts, last_flags, reason, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                submission_id,
                question_id,
                tenant_id,
                int(attempts),
                json.dumps(list(last_flags), ensure_ascii=False),
                reason,
                now_iso,
            ),
        )
        self.conn.commit()

    def list_dead_letter(self, tenant_id: str | None = None, limit: int = 100) -> list[dict]:
        sql = (
            "SELECT id, submission_id, question_id, tenant_id, attempts, last_flags, reason, created_at "
            "FROM dead_letter_submissions WHERE 1=1"
        )
        params: list = []
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        return [
            {
                "id": int(r[0]),
                "submission_id": r[1],
                "question_id": r[2],
                "tenant_id": r[3],
                "attempts": int(r[4]),
                "last_flags": json.loads(r[5]) if r[5] is not None else [],
                "reason": r[6],
                "created_at": r[7],
            }
            for r in rows
        ]

    def get_dead_letter_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM dead_letter_submissions").fetchone()
        return int(row[0]) if row else 0

    # --------------------------------------- Task 11: result links ----
    def save_student_result_token(self, *, token_hash: str, submission_id: str, tenant_id: str,
                                  student_id: str, exam_id: str, question_id: str,
                                  issued_at: str, expires_at: str) -> None:
        self.conn.execute(
            "INSERT INTO student_result_tokens "
            "(token_hash, submission_id, tenant_id, student_id, exam_id, question_id, issued_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (token_hash, submission_id, tenant_id, student_id, exam_id, question_id, issued_at, expires_at),
        )
        self.conn.commit()

    def get_student_result_token(self, token_hash: str) -> dict | None:
        r = self.conn.execute(
            "SELECT token_hash, submission_id, tenant_id, student_id, exam_id, question_id, "
            "issued_at, expires_at, revoked_at, used_count, last_used_at "
            "FROM student_result_tokens WHERE token_hash = ?",
            (token_hash,),
        ).fetchone()
        if r is None:
            return None
        return {
            "token_hash": r[0],
            "submission_id": r[1],
            "tenant_id": r[2],
            "student_id": r[3],
            "exam_id": r[4],
            "question_id": r[5],
            "issued_at": r[6],
            "expires_at": r[7],
            "revoked_at": r[8],
            "used_count": int(r[9]),
            "last_used_at": r[10],
        }

    def increment_student_result_token_usage(self, token_hash: str, now_iso: str) -> None:
        self.conn.execute(
            "UPDATE student_result_tokens SET used_count = used_count + 1, last_used_at = ? "
            "WHERE token_hash = ?",
            (now_iso, token_hash),
        )
        self.conn.commit()

    def revoke_student_result_token(self, token_hash: str, now_iso: str) -> bool:
        cur = self.conn.execute(
            "UPDATE student_result_tokens SET revoked_at = ? "
            "WHERE token_hash = ? AND revoked_at IS NULL",
            (now_iso, token_hash),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def list_student_result_tokens(self, tenant_id: str | None = None,
                                   submission_id: str | None = None,
                                   limit: int = 100) -> list[dict]:
        sql = (
            "SELECT token_hash, submission_id, tenant_id, student_id, exam_id, question_id, "
            "issued_at, expires_at, revoked_at, used_count, last_used_at "
            "FROM student_result_tokens WHERE 1=1"
        )
        params: list = []
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        if submission_id is not None:
            sql += " AND submission_id = ?"
            params.append(submission_id)
        sql += " ORDER BY issued_at DESC LIMIT ?"
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        return [
            {
                "token_hash": r[0],
                "submission_id": r[1],
                "tenant_id": r[2],
                "student_id": r[3],
                "exam_id": r[4],
                "question_id": r[5],
                "issued_at": r[6],
                "expires_at": r[7],
                "revoked_at": r[8],
                "used_count": int(r[9]),
                "last_used_at": r[10],
            }
            for r in rows
        ]

    def cleanup_expired_student_result_tokens(self, now_iso: str) -> int:
        now_dt = _parse_ts_utc(now_iso)
        rows = self.conn.execute(
            "SELECT token_hash, expires_at FROM student_result_tokens"
        ).fetchall()
        expired = []
        for th, exp in rows:
            exp_dt = _parse_ts_utc(exp)
            if exp_dt is not None and now_dt is not None and exp_dt <= now_dt:
                expired.append(th)
        if not expired:
            return 0
        ph = ",".join("?" for _ in expired)
        cur = self.conn.execute(
            f"DELETE FROM student_result_tokens WHERE token_hash IN ({ph})",
            expired,
        )
        self.conn.commit()
        return int(cur.rowcount)

    # --------------------------------------- Task 11: exam token usage ----
    def get_exam_token_usage(self, tenant_id: str, exam_id: str, day: str) -> int:
        row = self.conn.execute(
            "SELECT tokens_used FROM exam_token_usage "
            "WHERE tenant_id = ? AND exam_id = ? AND day = ?",
            (tenant_id, exam_id, day),
        ).fetchone()
        return int(row[0]) if row else 0

    def add_exam_token_usage(
        self, tenant_id: str, exam_id: str, day: str, tokens: int, *,
        prompt_tokens: int = 0, cached_prompt_tokens: int = 0,
        completion_tokens: int = 0, reasoning_tokens: int = 0,
    ) -> int:
        now_iso = _utc_now_iso()
        self.conn.execute(
            "INSERT INTO exam_token_usage "
            "(tenant_id, exam_id, day, tokens_used, prompt_tokens, cached_prompt_tokens, "
            "completion_tokens, reasoning_tokens, last_updated) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(tenant_id, exam_id, day) DO UPDATE SET "
            "tokens_used = exam_token_usage.tokens_used + excluded.tokens_used, "
            "prompt_tokens = exam_token_usage.prompt_tokens + excluded.prompt_tokens, "
            "cached_prompt_tokens = exam_token_usage.cached_prompt_tokens + excluded.cached_prompt_tokens, "
            "completion_tokens = exam_token_usage.completion_tokens + excluded.completion_tokens, "
            "reasoning_tokens = exam_token_usage.reasoning_tokens + excluded.reasoning_tokens, "
            "last_updated = excluded.last_updated",
            (
                tenant_id, exam_id, day, int(tokens),
                int(prompt_tokens), int(cached_prompt_tokens),
                int(completion_tokens), int(reasoning_tokens),
                now_iso,
            ),
        )
        self.conn.commit()
        return self.get_exam_token_usage(tenant_id, exam_id, day)

    def get_exam_token_breakdown(self, tenant_id: str, exam_id: str, day: str | None = None) -> dict:
        if day is not None:
            row = self.conn.execute(
                "SELECT COALESCE(SUM(tokens_used), 0), COALESCE(SUM(prompt_tokens), 0), "
                "COALESCE(SUM(cached_prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), "
                "COALESCE(SUM(reasoning_tokens), 0) "
                "FROM exam_token_usage WHERE tenant_id = ? AND exam_id = ? AND day = ?",
                (tenant_id, exam_id, day),
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT COALESCE(SUM(tokens_used), 0), COALESCE(SUM(prompt_tokens), 0), "
                "COALESCE(SUM(cached_prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), "
                "COALESCE(SUM(reasoning_tokens), 0) "
                "FROM exam_token_usage WHERE tenant_id = ? AND exam_id = ?",
                (tenant_id, exam_id),
            ).fetchone()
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
            "FROM exam_token_usage WHERE 1=1"
        )
        params: list = []
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        if exam_id is not None:
            sql += " AND exam_id = ?"
            params.append(exam_id)
        sql += " ORDER BY tenant_id, exam_id, day DESC"
        rows = self.conn.execute(sql, params).fetchall()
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
        now_iso = _utc_now_iso()
        self.conn.execute(
            "INSERT INTO exam_token_usage "
            "(tenant_id, exam_id, day, tokens_used, prompt_tokens, cached_prompt_tokens, "
            "completion_tokens, reasoning_tokens, last_updated) "
            "VALUES (?, ?, ?, 0, 0, 0, 0, 0, ?) "
            "ON CONFLICT(tenant_id, exam_id, day) DO UPDATE SET "
            "tokens_used = 0, prompt_tokens = 0, cached_prompt_tokens = 0, "
            "completion_tokens = 0, reasoning_tokens = 0, last_updated = excluded.last_updated",
            (tenant_id, exam_id, day, now_iso),
        )
        self.conn.commit()

# -------------------------------------------------- factory (P2-17) ------

def open_store(url_or_path: str, *, per_thread: bool = False, connect_fn=None):
    """Open a SubmissionStore from a path or URL.

    Postgres URL (postgresql:// or postgres://) -> PgStore, migrations applied.
    Anything else -> SqliteStore, migrations applied (per_thread is ignored).

    per_thread=True (API): PgStore keeps one connection per request thread,
    created lazily from the URL; close() closes them all. The worker keeps the
    default per_thread=False (one shared connection, also used by PgCacheStore).
    connect_fn(dsn) overrides psycopg.connect so tests need no Postgres.
    """
    if url_or_path.startswith(("postgresql://", "postgres://")):
        from .pg_store import PgStore, apply_pg_migrations
        if connect_fn is not None:
            conn = connect_fn(url_or_path)
        else:
            import psycopg
            conn = psycopg.connect(url_or_path, autocommit=False)
        apply_pg_migrations(conn)
        return PgStore(conn, dsn=url_or_path, per_thread=per_thread,
                       connect_fn=connect_fn)
    s = SqliteStore(url_or_path)
    apply_migrations(s.conn)
    return s


def open_cache(store):
    """Return the CacheStore matching the SubmissionStore type.

    PgStore -> PgCacheStore(conn)
    SqliteStore -> SqliteCacheStore(conn)
    Anything else (InMemorySubmissionStore, etc.) -> InMemoryCache()
    """
    from .cache import InMemoryCache
    try:
        from .pg_store import PgStore, PgCacheStore
        if isinstance(store, PgStore):
            return PgCacheStore(store.conn)
    except ImportError:
        pass
    if isinstance(store, SqliteStore):
        from .cache_store import SqliteCacheStore
        return SqliteCacheStore(store.conn)
    return InMemoryCache()

