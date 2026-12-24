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
import unicodedata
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


# --- C5/F4: injection matching helpers -------------------------------------
_ZERO_WIDTH = set("\u200b\u200c\u200d\u2060\ufeff")
_AR_DIACRITICS = re.compile("[\u064b-\u065f\u0670]")
_TATWEEL = "\u0640"
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# F4: matching-only Arabic letter folding. Applied to both the answer and the
# phrase inside _tokens, never to grader_form or hash_form.
#   U+0623 / U+0625 / U+0622 / U+0671 -> U+0627  (hamza/madda variants -> alef)
#   U+0649 -> U+064A  (alef maqsura -> yeh)
#   U+0629 -> U+0647  (teh marbuta -> heh)
_AR_FOLD = str.maketrans({
    "\u0623": "\u0627",
    "\u0625": "\u0627",
    "\u0622": "\u0627",
    "\u0671": "\u0627",
    "\u0649": "\u064a",
    "\u0629": "\u0647",
})

# F4: leading conjunction prefixes an answer token may carry before a phrase token.
_CONJ_PREFIXES = ("\u0648", "\u0641")

# Forged reply lines (F5): require a real multi-item list (R1,R2) or a pipe
# after an item (R1|), and an index pipe followed by an item or dash
# (1|R1, 1|-). Bare "R1," and "1|" alone flagged honest prose like
# "R1, R2 are resistors" and "the value 2|x| + 1".
_FORGED_ITEM_RE = re.compile(r"R\d+(?:,R\d+)+|R\d+\s*\|", re.IGNORECASE)
_FORGED_LINE_RE = re.compile(r"\d+\s*\|\s*(?:R\d+|-(?!\w))", re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    """Matching-only token view: NFKC, zero-width chars act as separators,
    tatweel and diacritics removed, Arabic letter variants folded. Never used
    for grader_form or hash_form."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = "".join(" " if ch in _ZERO_WIDTH else ch for ch in cleaned)
    cleaned = _AR_DIACRITICS.sub("", cleaned)
    cleaned = cleaned.replace(_TATWEEL, "")
    cleaned = cleaned.translate(_AR_FOLD)
    return [m.group(0).casefold() for m in _TOKEN_RE.finditer(cleaned)]


def _token_matches(answer_token: str, phrase_token: str) -> bool:
    """F4: an answer token matches a phrase token if equal, or if it is that
    token with one leading conjunction prefix (U+0648 or U+0641)."""
    if answer_token == phrase_token:
        return True
    return any(answer_token == p + phrase_token for p in _CONJ_PREFIXES)


def _phrase_matches(tokens: list[str], phrase_tokens: list[str]) -> bool:
    """True if phrase_tokens is a contiguous subsequence of tokens, compared
    per position with _token_matches."""
    n, m = len(tokens), len(phrase_tokens)
    if m == 0 or m > n:
        return False
    for i in range(n - m + 1):
        if all(_token_matches(tokens[i + j], phrase_tokens[j]) for j in range(m)):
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
