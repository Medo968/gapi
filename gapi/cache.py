"""Phase 1 cache (T3): an in-memory dict behind a CacheStore protocol.

F7: every row stores hash_form, and a key hit only counts if the stored text
matches the requested text exactly. get() therefore REQUIRES hash_form, so an
implementation cannot drop the string compare without changing the signature.

Section 3 routing: review results are never written to the cache. put() refuses
them outright rather than trusting every caller to remember.

A cached Grade still carries the submission_id that produced it. Serving it to
another submission MUST go through restamp() first (T8).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .schema import Grade

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CacheRow:
    hash_form: str
    grade: Grade


@runtime_checkable
class CacheStore(Protocol):
    def get(self, key: str, hash_form: str) -> Grade | None:
        """Return the grade only if the stored hash_form matches exactly."""
        ...

    def put(self, key: str, hash_form: str, grade: Grade) -> None:
        ...

    def __len__(self) -> int:
        ...


def restamp(grade: Grade, submission_id: str) -> Grade:
    """Copy a cached grade onto the submission that is asking for it."""
    return grade.model_copy(update={"submission_id": submission_id})


class InMemoryCache:
    """Not thread safe and not bounded. Phase 1 is a single offline process."""

    def __init__(self) -> None:
        self._rows: dict[str, CacheRow] = {}
        self.hits = 0
        self.misses = 0
        self.collisions = 0
        self.writes = 0
        self.refused_review = 0
        self.refused_collision = 0

    def get(self, key: str, hash_form: str) -> Grade | None:
        row = self._rows.get(key)
        if row is None:
            self.misses += 1
            return None
        if row.hash_form != hash_form:
            self.collisions += 1
            logger.warning("cache collision rejected by string compare: key=%s", key)
            return None
        self.hits += 1
        return row.grade

    def put(self, key: str, hash_form: str, grade: Grade) -> None:
        if grade.status != "auto":
            self.refused_review += 1
            raise ValueError("review grades must not be written to the cache")

        existing = self._rows.get(key)
        if existing is not None and existing.hash_form != hash_form:
            # Keep the incumbent. Evicting it would just move the miss around.
            self.refused_collision += 1
            logger.warning("cache collision on write, keeping incumbent: key=%s", key)
            return

        self._rows[key] = CacheRow(hash_form=hash_form, grade=grade)
        self.writes += 1

    def __len__(self) -> int:
        return len(self._rows)

    def clear(self) -> None:
        self._rows.clear()

    def stats(self) -> dict[str, int]:
        return {
            "size": len(self._rows),
            "hits": self.hits,
            "misses": self.misses,
            "collisions": self.collisions,
            "writes": self.writes,
            "refused_review": self.refused_review,
            "refused_collision": self.refused_collision,
        }
