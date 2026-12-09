"""Review routing (T8). Section 3, "Routing to review".

A flagged answer keeps its provisional items but gets status="review", and the
pipeline never writes review results to the cache.

Triggers: the model's |L flag, failed validation, an injection word match, a
score within a configured distance of the pass mark, or unusual length.

length_min defaults to 0 so an empty answer is not flagged as "unusual": empty
is a deterministic zero (F8), not a review case. A single "<" or "=" in math is
likewise a legitimate whole answer and must not be flagged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .schema import Question

DEFAULT_INJECTION_PATH = Path(__file__).resolve().parents[1] / "config" / "injection_words.json"


@dataclass(frozen=True, slots=True)
class RoutingConfig:
    pass_mark: float | None = None
    pass_mark_distance: float = 0.0
    length_min: int = 0
    length_max: int = 2000
    injection_words: tuple[str, ...] = ()


def load_injection_words(path: str | Path = DEFAULT_INJECTION_PATH) -> tuple[str, ...]:
    data = json.loads(Path(path).read_text("utf-8-sig"))
    words: set[str] = set()
    for lang in ("ar", "en"):
        for word in data.get(lang, []):
            cleaned = word.strip().casefold()
            if cleaned:
                words.add(cleaned)
    return tuple(sorted(words))


def route(
    question: Question,
    grader_form: str,
    score: float,
    *,
    low_confidence: bool = False,
    validation_failed: bool = False,
    config: RoutingConfig | None = None,
) -> tuple[str, tuple[str, ...]]:
    cfg = config if config is not None else RoutingConfig()
    flags: list[str] = []

    if low_confidence:
        flags.append("low_confidence")
    if validation_failed:
        flags.append("validation_failed")

    lowered = grader_form.casefold()
    if any(word in lowered for word in cfg.injection_words):
        flags.append("injection")

    if cfg.pass_mark is not None and abs(score - cfg.pass_mark) <= cfg.pass_mark_distance:
        flags.append("near_pass_mark")

    length = len(grader_form)
    if length < cfg.length_min or length > cfg.length_max:
        flags.append("unusual_length")

    return ("review" if flags else "auto"), tuple(flags)
