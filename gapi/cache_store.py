"""Phase 2 task 5 - persistent cache store.

SqliteCacheStore implements the CacheStore protocol from gapi/cache.py on top
of a DB-API connection. Same invariants as InMemoryCache:

  * get() checks hash_form by exact string compare; a mismatch is a miss.
  * put() refuses review grades outright with ValueError.
  * put() keeps the incumbent on a hash_form collision (does not evict).
  * __len__ returns the number of stored rows.

The cache_entries table is part of SCHEMA_STATEMENTS in gapi/store.py, so
apply_migrations() creates it alongside submissions and grades. A Postgres
implementation would use the same three SQL statements.
"""

from __future__ import annotations

from .cache import CacheRow
from .schema import Grade


class SqliteCacheStore:
    """CacheStore backed by a sqlite3 connection (stdlib only)."""

    def __init__(self, conn) -> None:
        self.conn = conn

    def get(self, key: str, hash_form: str) -> Grade | None:
        row = self.conn.execute(
            "SELECT hash_form, grade_json FROM cache_entries WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        stored_hash, grade_json = row
        if stored_hash != hash_form:
            return None
        return Grade.model_validate_json(grade_json)

    def put(self, key: str, hash_form: str, grade: Grade) -> None:
        if grade.status != "auto":
            raise ValueError("review grades must not be written to the cache")

        existing = self.conn.execute(
            "SELECT hash_form FROM cache_entries WHERE key = ?",
            (key,),
        ).fetchone()
        if existing is not None and existing[0] != hash_form:
            # Keep the incumbent, same as InMemoryCache.
            return

        self.conn.execute(
            "INSERT OR REPLACE INTO cache_entries (key, hash_form, grade_json) "
            "VALUES (?, ?, ?)",
            (key, hash_form, grade.model_dump_json()),
        )
        self.conn.commit()

    def __len__(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
        return int(row[0]) if row else 0

    def put_many(self, items):
        items = list(items)
        if not items:
            return
        try:
            for key, hash_form, grade in items:
                if grade.status != "auto":
                    raise ValueError("review grades must not be written to the cache")
                existing = self.conn.execute(
                    "SELECT hash_form FROM cache_entries WHERE key = ?", (key,),
                ).fetchone()
                if existing is not None and existing[0] != hash_form:
                    continue
                self.conn.execute(
                    "INSERT OR REPLACE INTO cache_entries (key, hash_form, grade_json) "
                    "VALUES (?, ?, ?)", (key, hash_form, grade.model_dump_json()),
                )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise