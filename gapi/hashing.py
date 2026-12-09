"""Cache key derivation (T3). Fixes F6 and F3.

    key = SHA-256 of the UTF-8 JSON array
          [exam_id, question_id, rubric_version, grading_config_version, hash_form]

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
    hash_form: str,
) -> str:
    return _digest([exam_id, question_id, rubric_version, grading_config_version, hash_form])


def question_cache_key(
    question: Question,
    hash_form: str,
    *,
    model: str,
    provider: str,
    prompt_version: str,
) -> str:
    """Preferred entry point: profile and fold flag are read off the question,
    so a caller cannot pass a config that disagrees with the normalization."""
    config_version = grading_config_version(
        model, provider, prompt_version, question.profile, question.fold_letters
    )
    return cache_key(
        question.exam_id,
        question.question_id,
        question.rubric_version,
        config_version,
        hash_form,
    )
