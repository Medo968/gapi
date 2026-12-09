"""T2 — normalization table (section 3) plus fixes F1-F5, F8.

Written before the implementation. All data is SYNTHETIC plumbing data (rule 6).
Diacritics and subscripts are written as \\u escapes on purpose, so a terminal
that mangles Unicode cannot produce a silent false pass.
"""

from __future__ import annotations

import pytest

from gapi.normalize import normalize

pytestmark = pytest.mark.synthetic

H2O_SUB = "H\u2082O"          # H₂O
X_SQ = "x\u00b2"              # x²
MUHAMMAD = "\u0645\u064f\u062d\u064e\u0645\u064e\u0651\u062f\u064c"   # مُحَمَّدٌ
MUHAMMAD_BARE = "\u0645\u062d\u0645\u062f"                            # محمد
MUHAMMAD_TATWEEL = "\u0645\u062d\u0645\u0640\u0640\u062f"             # محمــد
AR_35 = "\u0663\u066b\u0665"  # ٣٫٥
AR_12 = "\u0661\u0662"        # ١٢
LAM_ALEF_PRES = "\ufefb"      # ﻻ presentation form
LAM_ALEF = "\u0644\u0627"     # لا
ALEF_HAMZA = "\u0623\u062d\u0645\u062f"   # أحمد
ALEF_BARE = "\u0627\u062d\u0645\u062f"    # احمد
TEH_MARBUTA = "\u0645\u062f\u0631\u0633\u0629"  # مدرسة
HEH = "\u0645\u062f\u0631\u0633\u0647"          # مدرسه
ALEF_MAQSURA = "\u0639\u0644\u0649"             # على
YEH = "\u0639\u0644\u064a"                      # علي

# (profile, raw, expected grader_form, expected hash_form)
CASES = [
    # --- text: NFKC, tashkeel/tatweel gone, digits ASCII, lowercase -----------
    ("text", H2O_SUB, "h2o", "h2o"),
    ("text", X_SQ, "x2", "x2"),
    ("text", "  a   b  ", "a b", "a b"),
    ("text", "a\n\nb", "a b", "a b"),
    ("text", "a\tb", "a b", "a b"),
    ("text", "\u27e63.5\u27e7", "3.5", "3.5"),
    ("text", "3.5", "3.5", "3.5"),
    ("text", "35", "35", "35"),
    ("text", "-2", "-2", "-2"),
    ("text", AR_35, "3.5", "3.5"),
    ("text", AR_12, "12", "12"),
    ("text", "NaCl", "nacl", "nacl"),
    ("text", MUHAMMAD, MUHAMMAD_BARE, MUHAMMAD_BARE),
    ("text", MUHAMMAD_TATWEEL, MUHAMMAD_BARE, MUHAMMAD_BARE),
    ("text", LAM_ALEF_PRES, LAM_ALEF, LAM_ALEF),
    ("text", "مرحبا، العالم!", "مرحبا، العالم!", "مرحبا العالم"),
    ("text", "Hello, world.", "hello, world.", "hello world"),
    ("text", "1,000", "1,000", "1,000"),
    ("text", "50%", "50%", "50%"),
    ("text", "a\x00b", "ab", "ab"),
    ("text", "\u200fمصر\u200f", "مصر", "مصر"),
    ("text", ALEF_HAMZA, ALEF_HAMZA, ALEF_HAMZA),
    ("text", TEH_MARBUTA, TEH_MARBUTA, TEH_MARBUTA),
    ("text", "don't", "don't", "dont"),
    ("text", "«مصر»", "«مصر»", "«مصر»"),
    ("text", "[x]", "[x]", "[x]"),
    ("text", "x < y", "x < y", "x < y"),
    ("text", "", "", ""),
    ("text", "   ", "", ""),
    # --- strict: NFC, nothing else touched ----------------------------------
    ("strict", H2O_SUB, H2O_SUB, H2O_SUB),
    ("strict", MUHAMMAD, MUHAMMAD, MUHAMMAD),
    ("strict", MUHAMMAD_TATWEEL, MUHAMMAD_TATWEEL, MUHAMMAD_TATWEEL),
    ("strict", AR_35, AR_35, AR_35),
    ("strict", "NaCl", "NaCl", "NaCl"),
    ("strict", "Hello, world.", "Hello, world.", "Hello, world."),
    ("strict", "\u27e6x\u27e7", "x", "x"),
    ("strict", "a\n b", "a b", "a b"),
    ("strict", "3.5", "3.5", "3.5"),
    ("strict", "-2", "-2", "-2"),
    ("strict", "\u0663", "\u0663", "\u0663"),
    ("strict", "", "", ""),
    # --- math: NFC + digits, no lowercase, no tashkeel removal --------------
    ("math", H2O_SUB, H2O_SUB, H2O_SUB),
    ("math", X_SQ, X_SQ, X_SQ),
    ("math", AR_35, "3.5", "3.5"),
    ("math", "NaCl", "NaCl", "NaCl"),
    ("math", "3.5", "3.5", "3.5"),
    ("math", "35", "35", "35"),
    ("math", "-2", "-2", "-2"),
    ("math", "<", "<", "<"),
    ("math", "=", "=", "="),
    ("math", "50%", "50%", "50%"),
    ("math", "a b", "a b", "a b"),
    ("math", MUHAMMAD, MUHAMMAD, MUHAMMAD),
    ("math", "\u27e6" + H2O_SUB + "\u27e7", H2O_SUB, H2O_SUB),
    ("math", "x\n=\n2", "x = 2", "x = 2"),
    ("math", "", "", ""),
]


@pytest.mark.parametrize("profile,raw,grader,hash_", CASES)
def test_normalization_table(make_question, profile, raw, grader, hash_):
    assert normalize(raw, make_question(profile)) == (grader, hash_)


@pytest.mark.parametrize("profile,raw,grader,hash_", CASES)
def test_grader_form_is_idempotent(make_question, profile, raw, grader, hash_):
    q = make_question(profile)
    assert normalize(normalize(raw, q)[0], q)[0] == grader


# ------------------------------------------------- the six named requirements --
@pytest.mark.parametrize("profile", ["text", "strict", "math"])
def test_decimal_never_collapses_to_integer(make_question, profile):
    q = make_question(profile)
    assert normalize("3.5", q) != normalize("35", q)


@pytest.mark.parametrize("profile", ["text", "strict", "math"])
def test_negative_never_collapses_to_positive(make_question, profile):
    q = make_question(profile)
    assert normalize("-2", q) != normalize("2", q)


@pytest.mark.parametrize("profile", ["strict", "math"])
def test_subscript_survives_nfc_profiles(make_question, profile):
    assert normalize(H2O_SUB, make_question(profile))[0] == H2O_SUB


def test_subscript_is_folded_only_in_text(make_question):
    assert normalize(H2O_SUB, make_question("text"))[0] == "h2o"


@pytest.mark.parametrize("profile", ["strict", "math"])
def test_tashkeel_survives(make_question, profile):
    assert normalize(MUHAMMAD, make_question(profile))[0] == MUHAMMAD


def test_tashkeel_removed_in_text(make_question):
    assert normalize(MUHAMMAD, make_question("text"))[0] == MUHAMMAD_BARE


def test_two_arabic_variants_match_in_text(make_question):
    q = make_question("text")
    assert normalize(MUHAMMAD, q) == normalize(MUHAMMAD_BARE, q)
    assert normalize(MUHAMMAD_TATWEEL, q) == normalize(MUHAMMAD_BARE, q)
    assert normalize(LAM_ALEF_PRES, q) == normalize(LAM_ALEF, q)


# ------------------------------------------------------------- F3 folding -----
@pytest.mark.parametrize("a,b", [(ALEF_HAMZA, ALEF_BARE), (TEH_MARBUTA, HEH), (ALEF_MAQSURA, YEH)])
def test_folding_off_keeps_variants_distinct_in_both_forms(make_question, a, b):
    q = make_question("text", fold_letters=False)
    ga, ha = normalize(a, q)
    gb, hb = normalize(b, q)
    assert ga != gb, "grader forms must stay distinct"
    assert ha != hb, "hash forms must stay distinct (F3)"


@pytest.mark.parametrize("profile", ["text", "strict", "math"])
@pytest.mark.parametrize("a,b", [(ALEF_HAMZA, ALEF_BARE), (TEH_MARBUTA, HEH), (ALEF_MAQSURA, YEH)])
def test_folding_on_applies_to_both_forms(make_question, profile, a, b):
    q = make_question(profile, fold_letters=True)
    assert normalize(a, q) == normalize(b, q), "F3: grader and hash must fold together"


def test_folding_on_hamza_variants_collapse(make_question):
    q = make_question("text", fold_letters=True)
    forms = ["\u0623\u062d\u0645\u062f", "\u0625\u062d\u0645\u062f", "\u0622\u062d\u0645\u062f", ALEF_BARE]
    assert len({normalize(f, q) for f in forms}) == 1


def test_folding_off_is_the_default(make_question):
    assert make_question("text").fold_letters is False


# ------------------------------------------------------- F4 / F5 / F8 guards --
@pytest.mark.parametrize("profile", ["text", "strict", "math"])
def test_spaces_are_never_removed(make_question, profile):
    q = make_question(profile)
    assert normalize("a b", q)[0] == "a b"
    assert normalize("a b", q) != normalize("ab", q)


@pytest.mark.parametrize("profile", ["text", "strict", "math"])
def test_only_the_two_delimiters_are_stripped(make_question, profile):
    q = make_question(profile)
    assert normalize("\u27e6x\u27e7", q)[0] == "x"
    for raw in ("[x]", "(x)", "{x}", "<x>", "%x%"):
        assert normalize(raw, q)[0] == raw


@pytest.mark.parametrize("profile", ["text", "strict", "math"])
@pytest.mark.parametrize("symbol", ["<", ">", "=", "%", "+", "-"])
def test_meaningful_symbols_survive(make_question, profile, symbol):
    assert normalize(symbol, make_question(profile))[0] == symbol


@pytest.mark.parametrize("profile", ["text", "strict", "math"])
def test_empty_is_empty_everywhere(make_question, profile):
    assert normalize("", make_question(profile)) == ("", "")


# ---------------------------------------------------------- hash_form rules --
@pytest.mark.parametrize("profile", ["strict", "math"])
def test_hash_equals_grader_outside_text(make_question, profile):
    q = make_question(profile)
    for raw in ("Hello, world!", "3.5", "مرحبا، العالم!", "a; b: c?"):
        g, h = normalize(raw, q)
        assert g == h


@pytest.mark.parametrize(
    "raw,expected",
    [("3.5", "3.5"), ("1,000", "1,000"), ("0.5", "0.5"), ("٣٫٥", "3.5"), ("v1.2", "v1.2")],
)
def test_punctuation_between_digits_is_kept(make_question, raw, expected):
    assert normalize(raw, make_question("text"))[1] == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("a,b", "ab"),
        ("a.b", "ab"),
        ("a;b", "ab"),
        ("a:b", "ab"),
        ("a!b", "ab"),
        ("a?b", "ab"),
        ("a،b", "ab"),
        ("a؛b", "ab"),
        ("a؟b", "ab"),
        ('a"b', "ab"),
        ("a'b", "ab"),
        (".5", ".5"),
        ("5.", "5."),
    ],
)
def test_punctuation_elsewhere_is_removed_from_hash_only(make_question, raw, expected):
    g, h = normalize(raw, make_question("text"))
    assert h == expected
    assert g == raw, "grader_form keeps the punctuation"


def test_hash_punctuation_removal_recollapses_spaces(make_question):
    assert normalize("a . b , c", make_question("text"))[1] == "a b c"


# --- NFC canonical ordering of combining marks (regression) ------------------
# Shadda (CCC 33) written before fatha (CCC 30). NFC must reorder them. The
# marks survive in strict/math; only their order changes.
MUHAMMAD_NONCANONICAL = "\u0645\u064f\u062d\u064e\u0645\u0651\u064e\u062f\u064c"


def _mark_count(s):
    import unicodedata

    return sum(1 for c in s if unicodedata.category(c) == "Mn")


@pytest.mark.parametrize("profile", ["strict", "math"])
def test_nfc_reorders_marks_but_keeps_them(make_question, profile):
    out, _ = normalize(MUHAMMAD_NONCANONICAL, make_question(profile))
    assert out == MUHAMMAD
    assert out != MUHAMMAD_NONCANONICAL
    assert len(out) == len(MUHAMMAD_NONCANONICAL)


@pytest.mark.parametrize("profile", ["strict", "math"])
def test_tashkeel_count_is_preserved(make_question, profile):
    raw = MUHAMMAD_NONCANONICAL
    out, _ = normalize(raw, make_question(profile))
    assert _mark_count(raw) == 5
    assert _mark_count(out) == 5


def test_noncanonical_marks_still_removed_in_text(make_question):
    assert normalize(MUHAMMAD_NONCANONICAL, make_question("text"))[0] == MUHAMMAD_BARE


def test_mark_order_does_not_split_the_cache_key(make_question):
    q = make_question("strict")
    assert normalize(MUHAMMAD, q) == normalize(MUHAMMAD_NONCANONICAL, q)


@pytest.mark.parametrize("a,b", [(".5", "5"), ("5.", "5"), (".5", "0.5")])
def test_digit_adjacent_punctuation_keeps_values_distinct(make_question, a, b):
    """Section 3 amendment: punctuation touching a digit is never stripped."""
    q = make_question("text")
    assert normalize(a, q)[1] != normalize(b, q)[1]


def test_arabic_bare_decimal_separator_keeps_values_distinct(make_question):
    q = make_question("text")
    assert normalize("\u066b\u0665", q)[1] != normalize("\u0665", q)[1]


def test_prose_punctuation_still_folds(make_question):
    q = make_question("text")
    assert normalize("h2o.", q)[1] == normalize("h2o", q)[1]