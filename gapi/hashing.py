"""Cache key derivation (T3). Fixes F6 and F3.

    key = SHA-256 of the UTF-8 JSON array
          [exam_id, question_id, rubric_version, grading_config_version,
           content_version, hash_form]

    Cache entries written before the scope parameter existed used the 6-part
    hash (scope=None). Task 3 added scope to the hash input for exam-box-driven
    pipelines (tenant_id for tenant_isolated, "GLOBAL" for global_exam). Old
    entries therefore become unreachable from exam-box code — a safe
    fail-safe, not a bug. Legacy Pipeline instances constructed without an
    exam_box still compute scope=None and still hit old entries. No data
    migration is required. To reclaim space during an upgrade:
    DELETE FROM cache_entries; (the cache is a hot-path optimisation and
    rebuilds naturally).

    content_version (C7) hashes the question text, rubric item texts/points, and
    normalized calibration answers, so editing content without bumping
    rubric_version still invalidates the cache.

    grading_config_version = SHA-256 of the UTF-8 JSON array
          [model, provider, prompt_version, profile, fold_letters]

Serialization is fixed and must not drift: json.dumps(parts, ensure_ascii=False,
separators=(",", ":")) encoded as UTF-8. A JSON array is used instead of a joined
string so no combination of field values can imitate another one; quotes and
backslashes are escaped by the encoder.

Because profile and fold_letters live in the config version, two questions that
normalize differently can never share a cache row.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .normalize import normalize
from .schema import Question


def _digest(parts: list[Any]) -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    # surrogatepass keeps malformed input from crashing a batch; distinct
    # strings still produce distinct bytes, so the key stays injective.
    return hashlib.sha256(payload.encode("utf-8", errors="surrogatepass")).hexdigest()


def grading_config_version(
    model: str,
    provider: str,
    prompt_version: str,
    profile: str,
    fold_letters: bool,
) -> str:
    """F6: everything that can change a grade is part of the key."""
    return _digest([model, provider, prompt_version, profile, bool(fold_letters)])


def cache_key(
    exam_id: str,
    question_id: str,
    rubric_version: str,
    grading_config_version: str,
    content_version: str,
    hash_form: str,
    *,
    scope: str | None = None,
) -> str:
    if scope is None:
        return _digest([exam_id, question_id, rubric_version, grading_config_version, content_version, hash_form])
    return _digest([scope, exam_id, question_id, rubric_version, grading_config_version, content_version, hash_form])


def question_cache_key(
    question: Question,
    hash_form: str,
    *,
    model: str,
    provider: str,
    prompt_version: str,
    scope: str | None = None,
) -> str:
    """Preferred entry point: profile and fold flag are read off the question,
    so a caller cannot pass a config that disagrees with the normalization.
    The question content version is folded in so editing question text, rubric
    text/points, or calibration answers without bumping rubric_version changes
    the key.

    When ``scope`` is provided (tenant_id or literal ``GLOBAL``), it is folded
    into the hash key for cross-tenant cache isolation (GAPISP v2.0 Task 5).
    """
    config_version = grading_config_version(
        model, provider, prompt_version, question.profile, question.fold_letters
    )
    content_version = question_content_version(question)
    return cache_key(
        question.exam_id,
        question.question_id,
        question.rubric_version,
        config_version,
        content_version,
        hash_form,
        scope=scope,
    )


def question_content_version(question: Question) -> str:
    """Hash the question text, rubric items (id/text/points), and normalized
    calibration answers (hash_form + item_ids). Sorted so reordering is a no-op.

    Result: editing any of these without bumping rubric_version changes the key.
    """
    parts = [
        question.text,
        sorted(
            [(item.id, item.text_ar, item.text_en, item.points, item.polarity) for item in question.items],
            key=lambda x: x[0],
        ),
    ]
    cal_rows = []
    for cal in question.calibration:
        _, hash_form = normalize(cal.answer, question)
        cal_rows.append((hash_form, tuple(sorted(cal.item_ids))))
    parts.append(sorted(cal_rows))
    return _digest(parts)