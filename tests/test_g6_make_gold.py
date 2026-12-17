"""G6 - teacher gold tooling: CSV export/import with formula-injection guard.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.metrics import load_gold

pytestmark = pytest.mark.synthetic

ROOT = Path(__file__).resolve().parents[1]


def _answers(tmp_path, rows):
    p = tmp_path / "answers.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                 encoding="utf-8")
    return p


def _qid():
    return "SAMPLE-AR-Q1"


# ---- export ----

def test_export_writes_bom_csv_with_rubric_columns(tmp_path, make_question):
    from evals.make_gold import export_csv
    q = make_question("text", question_id=_qid())
    ans = _answers(tmp_path, [
        {"submission_id": "S1", "student_id": "STU-1", "answer": "alpha"},
        {"submission_id": "S2", "student_id": "STU-2", "answer": "beta"},
    ])
    out = tmp_path / "gold.csv"
    export_csv(q, str(ans), str(out), split="dev")

    raw = out.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "must be UTF-8 with BOM"

    text = raw.decode("utf-8-sig")
    lines = text.splitlines()
    header = lines[0].split(",")
    assert header == ["question_id", "answer", "R1", "R2", "split"]
    assert len(lines) == 3, "header + 2 rows"


def test_export_has_no_student_ids_or_names(tmp_path, make_question):
    from evals.make_gold import export_csv
    q = make_question("text", question_id=_qid())
    ans = _answers(tmp_path, [
        {"submission_id": "SUB-SECRET-XYZ", "student_id": "STUDENT-NAME-ABCD",
         "answer": "visible answer"},
    ])
    out = tmp_path / "gold.csv"
    export_csv(q, str(ans), str(out), split="dev")
    text = out.read_text(encoding="utf-8-sig")
    assert "SUB-SECRET-XYZ" not in text
    assert "STUDENT-NAME-ABCD" not in text
    assert "visible answer" in text


@pytest.mark.parametrize("dangerous", ["=1+1", "+cmd", "-1", "@SUM(A1)"])
def test_export_prefixes_formula_leading_answers(tmp_path, make_question, dangerous):
    from evals.make_gold import export_csv
    q = make_question("text", question_id=_qid())
    ans = _answers(tmp_path, [
        {"submission_id": "S1", "student_id": "STU", "answer": dangerous},
    ])
    out = tmp_path / "gold.csv"
    export_csv(q, str(ans), str(out), split="dev")
    text = out.read_text(encoding="utf-8-sig")
    assert f"'{dangerous}" in text, f"answer {dangerous!r} was not prefixed with a quote"


def test_export_leaves_normal_answer_unprefixed(tmp_path, make_question):
    from evals.make_gold import export_csv
    q = make_question("text", question_id=_qid())
    ans = _answers(tmp_path, [
        {"submission_id": "S1", "student_id": "STU", "answer": "H2O"},
    ])
    out = tmp_path / "gold.csv"
    export_csv(q, str(ans), str(out), split="dev")
    text = out.read_text(encoding="utf-8-sig")
    assert "\nH2O," in text or ",H2O," in text
    assert "'H2O" not in text


def test_export_rubric_cells_default_to_zero(tmp_path, make_question):
    from evals.make_gold import export_csv
    q = make_question("text", question_id=_qid())
    ans = _answers(tmp_path, [
        {"submission_id": "S1", "student_id": "STU", "answer": "x"},
    ])
    out = tmp_path / "gold.csv"
    export_csv(q, str(ans), str(out), split="dev")
    lines = out.read_text(encoding="utf-8-sig").splitlines()
    cells = lines[1].split(",")
    # question_id, answer, R1, R2, split
    assert cells[2] == "0"
    assert cells[3] == "0"
    assert cells[-1] == "dev"


# ---- import ----

def _write_filled(tmp_path, rows, header="question_id,answer,R1,R2,split"):
    p = tmp_path / "filled.csv"
    p.write_text("\ufeff" + header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return p


def test_import_writes_gold_jsonl_that_load_gold_accepts(tmp_path, make_question):
    from evals.make_gold import import_csv
    q = make_question("text", question_id=_qid())
    csv = _write_filled(tmp_path, [
        f"{_qid()},alpha,1,0,dev",
        f"{_qid()},beta,1,1,dev",
    ])
    out = tmp_path / "gold.jsonl"
    import_csv(q, str(csv), str(out))

    rows = load_gold(out, q)
    assert len(rows) == 2
    assert rows[0]["teacher_item_ids"] == ["R1"]
    assert rows[1]["teacher_item_ids"] == ["R1", "R2"]
    assert rows[0]["split"] == "dev"


def test_import_blank_cell_is_an_error(tmp_path, make_question):
    from evals.make_gold import import_csv, MakeGoldError
    q = make_question("text", question_id=_qid())
    csv = _write_filled(tmp_path, [
        f"{_qid()},alpha,1,,dev",
    ])
    with pytest.raises(MakeGoldError) as exc:
        import_csv(q, str(csv), str(tmp_path / "gold.jsonl"))
    msg = str(exc.value)
    assert "row" in msg.lower()
    assert "2" in msg, f"row number should be reported: {msg}"


@pytest.mark.parametrize("cell", ["yes", "2", "R1", "x", "-", "true"])
def test_import_non_binary_cell_is_an_error(tmp_path, make_question, cell):
    from evals.make_gold import import_csv, MakeGoldError
    q = make_question("text", question_id=_qid())
    csv = _write_filled(tmp_path, [
        f"{_qid()},alpha,{cell},0,dev",
    ])
    with pytest.raises(MakeGoldError) as exc:
        import_csv(q, str(csv), str(tmp_path / "gold.jsonl"))
    assert "row" in str(exc.value).lower()


def test_import_removes_only_the_formula_prefix(tmp_path, make_question):
    from evals.make_gold import import_csv
    q = make_question("text", question_id=_qid())
    csv = _write_filled(tmp_path, [
        f"{_qid()},'=1+1,1,0,dev",
        f"{_qid()},'@SUM(A1),0,0,dev",
    ])
    out = tmp_path / "gold.jsonl"
    import_csv(q, str(csv), str(out))
    rows = load_gold(out, q)
    assert rows[0]["answer"] == "=1+1"
    assert rows[1]["answer"] == "@SUM(A1)"


def test_import_keeps_legitimate_leading_apostrophe(tmp_path, make_question):
    from evals.make_gold import import_csv
    q = make_question("text", question_id=_qid())
    csv = _write_filled(tmp_path, [
        f"{_qid()},'the teacher said so,1,0,dev",
    ])
    out = tmp_path / "gold.jsonl"
    import_csv(q, str(csv), str(out))
    rows = load_gold(out, q)
    assert rows[0]["answer"] == "'the teacher said so"


def test_round_trip_export_then_import_after_filling(tmp_path, make_question):
    from evals.make_gold import export_csv, import_csv
    q = make_question("text", question_id=_qid())
    ans = _answers(tmp_path, [
        {"submission_id": "S1", "student_id": "STU", "answer": "=cmd"},
        {"submission_id": "S2", "student_id": "STU", "answer": "normal"},
    ])
    csv = tmp_path / "gold.csv"
    export_csv(q, str(ans), str(csv), split="dev")

    # teacher fills R1=1, R2=0 for both rows by rewriting the last two cells
    lines = csv.read_text(encoding="utf-8-sig").splitlines()
    out_lines = [lines[0]]
    for line in lines[1:]:
        cells = line.split(",")
        # question_id, answer, R1, R2, split
        cells[2] = "1"
        cells[3] = "0"
        out_lines.append(",".join(cells))
    csv.write_text("\ufeff" + "\n".join(out_lines) + "\n", encoding="utf-8")

    gold = tmp_path / "gold.jsonl"
    import_csv(q, str(csv), str(gold))
    rows = load_gold(gold, q)
    assert len(rows) == 2
    assert rows[0]["answer"] == "=cmd"
    assert rows[1]["answer"] == "normal"
    assert all(r["teacher_item_ids"] == ["R1"] for r in rows)
