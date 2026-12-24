"""T6 — reply parsing.

Contract regex: ^(\\d+)\\|(-|R\\d+(,R\\d+)*)(\\|L)?$
Unknown index / unknown item / duplicate index / duplicate item -> line invalid.
Any non-matching line -> the WHOLE reply is dirty.

Written before the implementation. SYNTHETIC plumbing data only (rule 6).
"""

from __future__ import annotations

import re

import pytest

from gapi.normalize import normalize
from gapi.parser import LINE_RE, ParsedReply, parse_reply
from gapi.prompts import build_payload
from gapi.scoring import score_answer

pytestmark = pytest.mark.synthetic

# Every one of these must mark the whole reply dirty.
DIRTY_REPLIES = [
    "Sure! Here are the grades:\n1|R1",
    "1|R1\nHope that helps!",
    "1|R1\n\n2|R2",
    "\n1|R1",
    "```\n1|R1\n```",
    "```json\n1|R1\n```",
    "1|R1\n```",
    " 1|R1",
    "1|R1 ",
    "1|R1\t",
    "R1",
    "1:R1",
    "1-R1",
    "1|R1|X",
    "1|r1",
    "1|R1,",
    "1|R1,,R2",
    "1|",
    "1|R1|L|L",
    "1|R1 |L",
    "1| R1",
    "1||R1",
    "|R1",
    "1|R1;R2",
    "1|R1 R2",
    "1|R1,R2,",
]


def test_line_regex_is_exactly_the_contract_regex():
    assert LINE_RE.pattern == r"^(\d+)\|(-|[RP]\d+(,[RP]\d+)*)(\|L)?$"


# ------------------------------------------------------------------- valid ----
def test_single_line(make_question):
    r = parse_reply("1|R1", make_question("text"), 1)
    assert r.dirty is False
    assert r.items == {1: ("R1",)}
    assert r.retry == ()


def test_multiple_lines(make_question):
    r = parse_reply("1|R1\n2|R1,R2", make_question("text"), 2)
    assert r.items == {1: ("R1",), 2: ("R1", "R2")}
    assert r.retry == ()


def test_dash_means_no_items(make_question):
    r = parse_reply("1|-", make_question("text"), 1)
    assert r.items == {1: ()}
    assert r.dirty is False


def test_low_confidence_flag(make_question):
    r = parse_reply("1|R1|L", make_question("text"), 1)
    assert r.items == {1: ("R1",)}
    assert r.low_confidence == frozenset({1})


def test_dash_with_low_confidence_flag(make_question):
    r = parse_reply("1|-|L", make_question("text"), 1)
    assert r.items == {1: ()}
    assert r.low_confidence == frozenset({1})


def test_line_order_does_not_matter(make_question):
    r = parse_reply("2|R2\n1|R1", make_question("text"), 2)
    assert r.items == {1: ("R1",), 2: ("R2",)}


def test_items_are_canonicalised_to_rubric_order(make_question):
    assert parse_reply("1|R2,R1", make_question("text"), 1).items == {1: ("R1", "R2")}


@pytest.mark.parametrize("reply", ["1|R1\n", "1|R1\n\n", "1|R1\r\n", "1|R1\r"])
def test_transport_whitespace_at_the_end_is_tolerated(make_question, reply):
    r = parse_reply(reply, make_question("text"), 1)
    assert r.dirty is False
    assert r.items == {1: ("R1",)}


def test_parsed_reply_is_frozen(make_question):
    r = parse_reply("1|R1", make_question("text"), 1)
    assert isinstance(r, ParsedReply)
    with pytest.raises(Exception):
        r.dirty = True


# -------------------------------------------------------- invalid single line --
@pytest.mark.parametrize("token", ["R9", "R0", "R01", "R1,R9", "R1,R1", "R2,R2"])
def test_unknown_or_duplicate_item_invalidates_only_that_line(make_question, token):
    r = parse_reply(f"1|{token}\n2|R2", make_question("text"), 2)
    assert r.dirty is False
    assert r.items == {2: ("R2",)}
    assert r.retry == (1,)
    assert 1 in r.invalid_indices


@pytest.mark.parametrize("index", ["0", "9", "99"])
def test_unknown_index_invalidates_that_line(make_question, index):
    r = parse_reply(f"{index}|R1", make_question("text"), 1)
    assert r.dirty is False
    assert r.items == {}
    assert int(index) in r.invalid_indices
    assert r.retry == (1,)


def test_duplicate_index_invalidates_every_occurrence(make_question):
    r = parse_reply("1|R1\n1|R2", make_question("text"), 1)
    assert r.dirty is False
    assert r.items == {}
    assert r.retry == (1,)
    assert any("duplicate index" in e for e in r.errors)


def test_duplicate_index_does_not_poison_other_answers(make_question):
    r = parse_reply("1|R1\n1|R2\n2|R2", make_question("text"), 2)
    assert r.items == {2: ("R2",)}
    assert r.retry == (1,)


def test_unicode_digit_item_is_an_unknown_item(make_question):
    r = parse_reply("1|R\u0661", make_question("text"), 1)
    assert r.dirty is False
    assert r.invalid_indices == frozenset({1})


def test_unicode_digit_index_is_accepted_by_the_contract_regex(make_question):
    """Python \\d is Unicode-aware; documents the literal-regex consequence."""
    r = parse_reply("\u0661|R1", make_question("text"), 1)
    assert r.dirty is False
    assert r.items == {1: ("R1",)}


# ------------------------------------------------------------- dirty replies --
@pytest.mark.parametrize("reply", DIRTY_REPLIES)
def test_any_non_matching_line_makes_the_reply_dirty(make_question, reply):
    r = parse_reply(reply, make_question("text"), 2)
    assert r.dirty is True, reply
    assert r.items == {}, "a dirty reply yields nothing usable"
    assert r.retry == (1, 2), "a dirty reply retries everything"
    assert r.dirty_lines


def test_dirty_reply_keeps_no_low_confidence_flags(make_question):
    r = parse_reply("1|R1|L\nprose", make_question("text"), 1)
    assert r.low_confidence == frozenset()


# ----------------------------------------------------------- retry semantics --
def test_missing_answers_are_retried_alone(make_question):
    r = parse_reply("1|R1", make_question("text"), 3)
    assert r.dirty is False
    assert r.missing == frozenset({2, 3})
    assert r.retry == (2, 3)


def test_invalid_answer_is_retried_alone(make_question):
    r = parse_reply("1|R9\n2|R2", make_question("text"), 2)
    assert r.retry == (1,)


def test_empty_reply_is_all_missing_not_dirty(make_question):
    r = parse_reply("", make_question("text"), 2)
    assert r.dirty is False
    assert r.retry == (1, 2)


def test_full_coverage_needs_no_retry(make_question):
    r = parse_reply("1|R1\n2|-", make_question("text"), 2)
    assert r.retry == ()
    assert r.missing == frozenset()


def test_low_confidence_recorded_only_for_valid_lines(make_question):
    r = parse_reply("1|R1|L\n2|R9|L", make_question("text"), 2)
    assert r.low_confidence == frozenset({1})


@pytest.mark.parametrize("n", [0, -1])
def test_batch_size_must_be_positive(make_question, n):
    with pytest.raises(ValueError):
        parse_reply("1|R1", make_question("text"), n)


def test_errors_never_echo_reply_text(make_question):
    r = parse_reply("SECRET-STUDENT-TEXT\n1|R1", make_question("text"), 1)
    assert r.errors
    assert all("SECRET-STUDENT-TEXT" not in e for e in r.errors)


# ------------------------------------------------------------- integration ----
def test_round_trip_prompt_parse_score(make_question):
    q = make_question("text")
    answers = [normalize(a, q)[0] for a in ("first answer", "second answer")]
    payload = build_payload(q, answers)
    assert re.search(r"2\|<(ans_[0-9a-f]+)>second answer</\1>\n$", payload)

    r = parse_reply("1|R1\n2|-", q, 2)
    assert r.retry == ()
    assert score_answer(q, answers[0], r.items[1]).score == 1.0
    assert score_answer(q, answers[1], r.items[2]).score == 0.0


def test_forty_answer_batch_parses(make_question):
    q = make_question("text")
    reply = "\n".join(f"{n}|R1" for n in range(1, 41))
    r = parse_reply(reply, q, 40)
    assert r.dirty is False
    assert len(r.items) == 40
    assert r.retry == ()


def test_bare_dash_is_valid_and_only_the_missing_answer_is_retried(make_question):
    """1|- is legal grammar: no items earned for answer 1, answer 2 still missing."""
    r = parse_reply("1|-", make_question("text"), 2)
    assert r.dirty is False
    assert r.items == {1: ()}
    assert r.missing == frozenset({2})
    assert r.retry == (2,)
    assert r.errors == ()
