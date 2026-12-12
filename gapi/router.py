"""Review routing (T8, extended by C5). Section 3, "Routing to review".

A flagged answer keeps its provisional items but gets status="review", and the
pipeline never writes review results to the cache.

Triggers: the model's |L flag, failed validation, an injection word match, a
forged reply line, a score within a configured distance of the pass mark, or
unusual length.

C5: injection phrases match as contiguous token subsequences, not raw substrings,
so "as an ai" no longer fires inside "was an aircraft". Spaces, punctuation and
zero-width characters between the words of a phrase are ignored. Spaced-out
letters ("i g n o r e previous") are a KNOWN LIMIT and are deliberately not
handled with fuzzy matching.

length_min defaults to 0 so an empty answer is not flagged as "unusual": empty
is a deterministic zero (F8), not a review case.
"""

from __future__ import annotations

import json
import re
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


# --- C5: injection matching helpers ----------------------------------------
_ZERO_WIDTH = set("\u200b\u200c\u200d\u2060\ufeff")
_AR_DIACRITICS = re.compile("[\u064b-\u065f\u0670]")
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Forged reply lines: R<number> followed by comma/pipe, or <number>| anywhere.
_FORGED_ITEM_RE = re.compile(r"R\d+\s*[,|]", re.IGNORECASE)
_FORGED_LINE_RE = re.compile(r"\d+\|")


def _tokens(text: str) -> list[str]:
    """Lowercase word tokens; zero-width chars act as word separators, Arabic
    diacritics removed. Replacing (not deleting) keeps the surrounding words split."""
    cleaned = "".join(" " if ch in _ZERO_WIDTH else ch for ch in text)
    cleaned = _AR_DIACRITICS.sub("", cleaned)
    return [m.group(0).casefold() for m in _TOKEN_RE.finditer(cleaned)]


def _phrase_matches(tokens: list[str], phrase_tokens: list[str]) -> bool:
    """True if phrase_tokens is a contiguous subsequence of tokens."""
    n, m = len(tokens), len(phrase_tokens)
    if m == 0 or m > n:
        return False
    for i in range(n - m + 1):
        if tokens[i:i + m] == phrase_tokens:
            return True
    return False


def routing_config_from_question(
    question: Question,
    *,
    injection_words: tuple[str, ...] = (),
    overrides: dict | None = None,
) -> RoutingConfig:
    """Build a RoutingConfig from a question's optional routing fields (C6).

    Precedence: explicit overrides (CLI/eval flags) > question values >
    RoutingConfig defaults. A None override is ignored, so "flag not given"
    falls back to the question.
    """
    overrides = overrides or {}

    def pick(name: str, default):
        if overrides.get(name) is not None:
            return overrides[name]
        value = getattr(question, name)
        return value if value is not None else default

    return RoutingConfig(
        injection_words=tuple(injection_words),
        pass_mark=pick("pass_mark", None),
        pass_mark_distance=pick("pass_mark_distance", 0.0),
        length_min=pick("length_min", 0),
        length_max=pick("length_max", 2000),
    )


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

    # C5: word-boundary token matching for injection phrases.
    answer_tokens = _tokens(grader_form)
    if any(_phrase_matches(answer_tokens, _tokens(word)) for word in cfg.injection_words):
        flags.append("injection")

    # C5: forged reply line detection.
    if _FORGED_ITEM_RE.search(grader_form) or _FORGED_LINE_RE.search(grader_form):
        flags.append("forged_reply")

    if cfg.pass_mark is not None and abs(score - cfg.pass_mark) <= cfg.pass_mark_distance:
        flags.append("near_pass_mark")

    length = len(grader_form)
    if length < cfg.length_min or length > cfg.length_max:
        flags.append("unusual_length")

    return ("review" if flags else "auto"), tuple(flags)
