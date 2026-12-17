"""G6 - teacher gold tooling: CSV export/import with formula-injection guard.

SYNTHETIC only (rule 9). No student names or IDs are written to either file.

    python -m evals.make_gold --export --question samples/question_ar.json \\
        --answers out/answers.jsonl --out out/gold.csv --split dev

    python -m evals.make_gold --import --question samples/question_ar.json \\
        --csv out/gold.csv --out out/gold.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from evals.metrics import GoldError, validate_gold_row
from gapi.rubric import load_question

_FORMULA_LEAD = ("=", "+", "-", "@")


class MakeGoldError(ValueError):
    """A row violates the teacher-gold CSV format."""


def _escape_answer(answer: str) -> str:
    """Export side: prefix a spreadsheet-formula-leading answer with one quote."""
    if answer and answer[0] in _FORMULA_LEAD:
        return "'" + answer
    return answer


def _unescape_answer(cell: str) -> str:
    """Import side: remove one leading quote ONLY when the next char is a
    formula lead. A legitimate leading apostrophe (e.g. 'the teacher said so)
    is kept because 't' is not a formula lead."""
    if len(cell) >= 2 and cell[0] == "'" and cell[1] in _FORMULA_LEAD:
        return cell[1:]
    return cell


def _expected_header(question) -> list[str]:
    return ["question_id", "answer", *question.item_ids, "split"]


def export_csv(question, answers_path: str, out_path: str, *, split: str = "dev") -> None:
    """Write a UTF-8-with-BOM CSV for teachers to fill in.

    Only the answer text is exported: no submission_id, no student_id.
    Rubric cells default to "0"; the teacher marks "1" for each earned item.
    """
    src = Path(answers_path)
    try:
        raw_lines = src.read_text("utf-8-sig").splitlines()
    except OSError as exc:
        raise MakeGoldError(f"cannot read answers file {answers_path}: {exc}") from exc

    answers: list[str] = []
    for lineno, line in enumerate(raw_lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise MakeGoldError(f"answers line {lineno}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict) or "answer" not in row:
            raise MakeGoldError(f"answers line {lineno}: missing 'answer' field")
        if not isinstance(row["answer"], str):
            raise MakeGoldError(f"answers line {lineno}: answer must be a string")
        answers.append(row["answer"])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = _expected_header(question)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for answer in answers:
            cells = [question.question_id, _escape_answer(answer)]
            cells.extend(["0"] * len(question.item_ids))
            cells.append(split)
            writer.writerow(cells)


def import_csv(question, csv_path: str, out_path: str) -> None:
    """Read a teacher-filled CSV and write gold JSONL that passes load_gold.

    Rubric cells must be exactly "0" or "1". A blank cell or any other value
    is an error naming the row number (header is row 1; first data row is 2).
    """
    src = Path(csv_path)
    try:
        fh = src.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise MakeGoldError(f"cannot read CSV {csv_path}: {exc}") from exc

    rows_out: list[dict] = []
    try:
        with fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                raise MakeGoldError("row 1: empty CSV, no header") from None
            expected = _expected_header(question)
            if header != expected:
                raise MakeGoldError(
                    f"row 1: header must be {expected!r}, got {header!r}"
                )
            for row_no, cells in enumerate(reader, start=2):
                if not cells or all(not c.strip() for c in cells):
                    continue
                if len(cells) != len(expected):
                    raise MakeGoldError(
                        f"row {row_no}: expected {len(expected)} cells, got {len(cells)}"
                    )
                qid, answer_cell, *rubric_cells, split = cells
                if qid != question.question_id:
                    raise MakeGoldError(
                        f"row {row_no}: question_id {qid!r} != {question.question_id!r}"
                    )
                earned: list[str] = []
                for item_id, cell in zip(question.item_ids, rubric_cells):
                    if cell not in ("0", "1"):
                        raise MakeGoldError(
                            f"row {row_no}: rubric cell {item_id!r} must be 0 or 1, got {cell!r}"
                        )
                    if cell == "1":
                        earned.append(item_id)
                row_dict = {
                    "question_id": qid,
                    "answer": _unescape_answer(answer_cell),
                    "teacher_item_ids": earned,
                    "split": split,
                }
                try:
                    row_dict = validate_gold_row(row_dict, question, row_no)
                except GoldError as exc:
                    raise MakeGoldError(f"row {row_no}: {exc}") from exc
                rows_out.append(row_dict)
    except OSError as exc:
        raise MakeGoldError(f"cannot read CSV {csv_path}: {exc}") from exc

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_out)
    out.write_text(body + ("\n" if body else ""), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_gold", description="Teacher gold tooling (G6)"
    )
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--export", action="store_true")
    g.add_argument("--import", dest="do_import", action="store_true")
    parser.add_argument("--question", required=True)
    parser.add_argument("--answers", default=None)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args(argv)

    try:
        question = load_question(args.question)
        if args.export:
            if not args.answers:
                raise MakeGoldError("--answers is required with --export")
            export_csv(question, args.answers, args.out, split=args.split)
        else:
            if not args.csv:
                raise MakeGoldError("--csv is required with --import")
            import_csv(question, args.csv, args.out)
    except MakeGoldError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
