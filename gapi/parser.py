"""Reply parsing (T6).

Contract grammar, verbatim:

    ^(\\d+)\\|(-|R\\d+(,R\\d+)*)(\\|L)?$

Two different failure classes, deliberately kept apart:

  * A line that MATCHES the grammar but fails semantics (unknown index, unknown
    item, duplicate index, duplicate item) invalidates that line only. The other
    answers in the batch keep their grades.

  * A line that DOES NOT match the grammar (prose, code fence, blank line in the
    middle, stray space) marks the whole reply dirty. Nothing from a dirty reply
    is used and every answer is retried.

Transport leniency only: CRLF/CR are folded to LF and trailing blank lines are
dropped. Leading blank lines, interior blank lines and any surrounding space on
a line are NOT tolerated, because those are format violations.

A duplicate index invalidates every occurrence, not just the later one: keeping
the first of two contradictory grades would silently pick a winner.

This module decides nothing about tiers or review. It reports what is usable and
what must be retried; T8 acts on it.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .schema import Question

LINE_RE = re.compile(r"^(\d+)\|(-|[RP]\d+(,[RP]\d+)*)(\|L)?$")

NO_ITEMS = "-"


@dataclass(frozen=True, slots=True)
class ParsedReply:
    items: dict[int, tuple[str, ...]]
    low_confidence: frozenset[int]
    invalid_indices: frozenset[int]
    dirty: bool
    dirty_lines: tuple[int, ...]
    missing: frozenset[int]
    retry: tuple[int, ...]
    errors: tuple[str, ...]


def parse_reply(reply: str, question: Question, batch_size: int) -> ParsedReply:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    expected = frozenset(range(1, batch_size + 1))
    known = set(question.item_ids)
    order = {item_id: n for n, item_id in enumerate(question.item_ids)}

    text = reply.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    while lines and lines[-1] == "":
        lines.pop()

    errors: list[str] = []
    dirty_lines: list[int] = []
    matched: list[tuple[int, str, bool]] = []

    for lineno, line in enumerate(lines, start=1):
        m = LINE_RE.match(line)
        if m is None:
            dirty_lines.append(lineno)
            errors.append(f"line {lineno}: does not match the reply grammar")
            continue
        matched.append((int(m.group(1)), m.group(2), m.group(4) is not None))

    dirty = bool(dirty_lines)
    counts = Counter(index for index, _, _ in matched)

    items: dict[int, tuple[str, ...]] = {}
    low_confidence: set[int] = set()
    invalid_indices: set[int] = set()

    for index, token, flagged in matched:
        problems: list[str] = []
        if index not in expected:
            problems.append("unknown index")
        if counts[index] > 1:
            problems.append("duplicate index")

        ids: tuple[str, ...] = () if token == NO_ITEMS else tuple(token.split(","))
        if len(set(ids)) != len(ids):
            problems.append("duplicate item")
        if any(i not in known for i in ids):
            problems.append("unknown item")

        if problems:
            invalid_indices.add(index)
            errors.append(f"index {index}: " + ", ".join(problems))
            continue

        items[index] = tuple(sorted(ids, key=order.__getitem__))
        if flagged:
            low_confidence.add(index)

    if dirty:
        # Nothing from a malformed reply is trusted.
        items = {}
        low_confidence = set()
        missing = expected
    else:
        missing = expected - set(items)

    return ParsedReply(
        items=items,
        low_confidence=frozenset(low_confidence),
        invalid_indices=frozenset(invalid_indices),
        dirty=dirty,
        dirty_lines=tuple(dirty_lines),
        missing=frozenset(missing),
        retry=tuple(sorted(missing)),
        errors=tuple(errors),
    )
