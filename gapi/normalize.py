"""Answer normalization (T2). Section 3 table, with fixes F1-F5 and F8.

    normalize(answer, question) -> (grader_form, hash_form)

grader_form is what the rubric and the prompt see. hash_form is what the cache
key is built from (T3). They are identical except in the `text` profile, where
hash_form also drops punctuation that is not between two digits.

Letter folding (F3) is a per-question flag, default OFF, and when ON it applies
to BOTH forms. That is the point of the fix: the cache must never serve a grade
for an answer the grader would have read differently.

Spaces are never removed, only collapsed (F4). Only U+27E6 and U+27E7 are
stripped (F5), so %, <, = and every other bracket survive.

Step order matters: whitespace is collapsed BEFORE control characters are
dropped, so a newline becomes a space instead of gluing two words together.
"""

from __future__ import annotations

import re
import unicodedata

from .schema import Question

_FORMS = {"text": "NFKC", "strict": "NFC", "math": "NFC"}

DELIMITERS = "\u27e6\u27e7"
_DELIMITER_TABLE = {ord(c): None for c in DELIMITERS}

TATWEEL = "\u0640"

# Tashkeel removed in `text` only. U+0653..U+0655 (maddah / hamza above / hamza
# below) are deliberately NOT here: stripping them would fold hamza through the
# back door, which F2 and F3 forbid unless fold_letters is on.
_TASHKEEL_RANGES = (
    (0x064B, 0x0652),
    (0x0656, 0x065F),
    (0x0670, 0x0670),
    (0x06D6, 0x06ED),
)

# Arabic-Indic and Extended (Persian) digits to ASCII, arabic decimal separator
# to a dot. Applied in `text` and `math`, never in `strict`.
_DIGIT_TABLE: dict[int, str] = {}
for _base in (0x0660, 0x06F0):
    for _i in range(10):
        _DIGIT_TABLE[_base + _i] = str(_i)
_DIGIT_TABLE[0x066B] = "."

# Exactly the five mappings in the contract. Nothing else is folded.
_FOLD_TABLE = {
    0x0623: "\u0627",  # أ -> ا
    0x0625: "\u0627",  # إ -> ا
    0x0622: "\u0627",  # آ -> ا
    0x0649: "\u064A",  # ى -> ي
    0x0629: "\u0647",  # ة -> ه
}

# The eleven punctuation characters listed for hash_form in section 3.
HASH_PUNCTUATION = frozenset(",\u060c.'\";\u061b:!?\u061f")

# Zero-width / bidi formatting characters. Not category Cc, but invisible, and
# routinely pasted into Arabic answers from RTL editors.
_INVISIBLE = frozenset(
    "\u061c\u200b\u200c\u200d\u200e\u200f"
    "\u202a\u202b\u202c\u202d\u202e"
    "\u2066\u2067\u2068\u2069\ufeff"
)

_WS = re.compile(r"\s+")


def _is_tashkeel(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _TASHKEEL_RANGES)


def _drop_control(s: str) -> str:
    return "".join(
        ch for ch in s if ch not in _INVISIBLE and unicodedata.category(ch) != "Cc"
    )


def _strip_hash_punctuation(s: str) -> str:
    """Remove listed punctuation unless it touches an ASCII digit on either side.

    AMENDMENT to section 3, authorized by Medo. The original guard was "between
    two digits", which left a leading or trailing decimal point unprotected:
    ".5" hashed to "5", so a student answering 0.5 could receive the cached grade
    for 5 as an auto grade. Widening to either side keeps numeric values distinct
    while preserving prose dedup ("h2o." -> "h2o"). Interior punctuation between
    letters still folds; that residual risk is accepted.
    """
    out: list[str] = []
    n = len(s)
    for i, ch in enumerate(s):
        if ch in HASH_PUNCTUATION:
            prev = s[i - 1] if i > 0 else ""
            nxt = s[i + 1] if i + 1 < n else ""
            if not (("0" <= prev <= "9") or ("0" <= nxt <= "9")):
                continue
        out.append(ch)
    return "".join(out)


def normalize(
    answer: str,
    question: Question,
    *,
    unify_taa_marbuta_in_hash: bool = False,
    subject_mode: str | None = None,
) -> tuple[str, str]:
    profile = question.profile
    if subject_mode == "math_science" and profile == "text":
        # Preserve digits, minus, decimal point, %, <, >, =, subscripts in both forms
        profile = "math"
    form = _FORMS[profile]

    s = unicodedata.normalize(form, answer)
    s = s.translate(_DELIMITER_TABLE)
    s = _WS.sub(" ", s)
    s = _drop_control(s)

    if profile == "text":
        s = "".join(ch for ch in s if ch != TATWEEL and not _is_tashkeel(ch))
    if profile in ("text", "math"):
        s = s.translate(_DIGIT_TABLE)
    if profile == "text":
        s = s.lower()
    if question.fold_letters:
        s = s.translate(_FOLD_TABLE)

    # Second pass keeps the result stable if a deletion made two characters
    # composable. Cache keys must not drift when an answer is re-normalized.
    s = unicodedata.normalize(form, s)
    grader_form = _WS.sub(" ", s).strip()

    if profile == "text":
        hash_form = _WS.sub(" ", _strip_hash_punctuation(grader_form)).strip()
    else:
        hash_form = grader_form

    if unify_taa_marbuta_in_hash:
        # Applied ONLY to hash_form, never to grader_form.
        hash_form = hash_form.replace("\u0629", "\u0647")

    return grader_form, hash_form
