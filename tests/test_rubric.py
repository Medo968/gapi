"""T1 — question loading and the two sample questions.

The samples are SYNTHETIC plumbing fixtures (rule 6), not teacher gold.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gapi.rubric import RubricError, load_question, question_from_dict

pytestmark = pytest.mark.synthetic

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def _raw(name="question_en.json"):
    return json.loads((SAMPLES / name).read_text("utf-8"))


def _write(tmp_path, data, name="q.json"):
    p = tmp_path / name
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


# ------------------------------------------------------------------- samples --
@pytest.mark.parametrize(
    "name,lang,profile,max_score",
    [("question_ar.json", "ar", "math", 2.0), ("question_en.json", "en", "text", 3.5)],
)
def test_sample_questions_load(name, lang, profile, max_score):
    q = load_question(SAMPLES / name)
    assert q.lang == lang
    assert q.profile == profile
    assert q.fold_letters is False
    assert len(q.calibration) == 25
    assert q.max_score == pytest.approx(max_score)


def test_arabic_sample_survived_encoding():
    q = load_question(SAMPLES / "question_ar.json")
    assert any("\u0600" <= ch <= "\u06ff" for ch in q.text), "Arabic block missing"
    assert any("H\u2082O" in i.text_ar for i in q.items), "subscript two lost in transit"


def test_samples_carry_no_student_identifiers():
    for name in ("question_ar.json", "question_en.json"):
        raw = (SAMPLES / name).read_text("utf-8")
        for banned in ("student_id", "student_name", "submission_id"):
            assert banned not in raw


def test_sample_calibration_ids_are_all_known():
    for name in ("question_ar.json", "question_en.json"):
        q = load_question(SAMPLES / name)
        known = set(q.item_ids)
        for cal in q.calibration:
            assert set(cal.item_ids) <= known


# -------------------------------------------------------------- failure paths --
def test_missing_file_reports_path(tmp_path):
    missing = tmp_path / "nope.json"
    with pytest.raises(RubricError, match="cannot read"):
        load_question(missing)


def test_invalid_json_reports_path(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(RubricError, match="invalid JSON") as exc:
        load_question(p)
    assert str(p) in str(exc.value)


def test_file_with_duplicate_ids_rejected(tmp_path):
    data = _raw()
    data["items"][1]["id"] = data["items"][0]["id"]
    p = _write(tmp_path, data)
    with pytest.raises(RubricError, match="duplicate rubric item ids"):
        load_question(p)


def test_file_with_non_positive_points_rejected(tmp_path):
    data = _raw()
    data["items"][0]["points"] = 0
    p = _write(tmp_path, data)
    with pytest.raises(RubricError) as exc:
        load_question(p)
    assert str(p) in str(exc.value)


def test_file_with_unknown_calibration_item_rejected(tmp_path):
    data = _raw()
    data["calibration"][0]["item_ids"] = ["R99"]
    p = _write(tmp_path, data)
    with pytest.raises(RubricError, match="unknown rubric items"):
        load_question(p)


@pytest.mark.parametrize("n", [24, 26])
def test_file_with_wrong_calibration_count_rejected(tmp_path, n):
    data = _raw()
    data["calibration"] = data["calibration"][:n] if n < 25 else data["calibration"] + [
        data["calibration"][0]
    ]
    p = _write(tmp_path, data)
    with pytest.raises(RubricError, match="exactly 25"):
        load_question(p)


def test_file_with_typed_calibration_score_rejected(tmp_path):
    data = _raw()
    data["calibration"][0]["score"] = 3.5
    p = _write(tmp_path, data)
    with pytest.raises(RubricError, match="score"):
        load_question(p)


def test_question_from_dict_wraps_error_with_source():
    with pytest.raises(RubricError, match="inline"):
        question_from_dict({}, source="inline")


def test_bom_tolerated(tmp_path):
    p = tmp_path / "bom.json"
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps(_raw()).encode("utf-8"))
    assert load_question(p).lang == "en"
