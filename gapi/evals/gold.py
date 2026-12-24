"""Gold-set loader, evaluator, and CLI (GAPISP v2.0 Task 1).

Runs the real grading pipeline (normalize -> dedup -> route -> grade -> score)
against teacher-graded held-out gold files in ``evals/gold/`` and enforces the
configurable accuracy gate (default 97%).

Non-negotiable rule: synthetic placeholder data is plumbing evidence only.
Unless ``--allow-synthetic`` (or ``allow_synthetic=True``) is explicitly passed,
this evaluator refuses to report a PASS when any gold entry is marked synthetic.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gapi.llm import LLMClient, MockClient
from gapi.pipeline import Pipeline, PipelineConfig
from gapi.rubric import load_questions
from gapi.schema import Question, Submission
from gapi.scoring import score_items

DEFAULT_GOLD_DIR = Path(__file__).resolve().parents[2] / "evals" / "gold"
DEFAULT_QUESTIONS_DIR = Path(__file__).resolve().parents[2] / "samples"
DEFAULT_THRESHOLD = 0.97

QuestionType = Literal["short_factual", "essay"]


class GoldSetError(ValueError):
    """Raised when a gold-set file or entry is invalid."""


class GoldEntry(BaseModel):
    """One teacher-graded held-out answer in a gold-set JSON/JSONL file."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    question_id: str = Field(min_length=1)
    rubric_version: str = Field(min_length=1)
    answer_text: str
    expected_item_ids: list[str]
    expected_score: float = Field(ge=0, allow_inf_nan=False)
    max_score: float = Field(gt=0, allow_inf_nan=False)
    subject: str | None = None
    question_type: QuestionType = "short_factual"
    tolerance: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    grader_metadata: dict[str, Any] = Field(default_factory=dict)
    synthetic: bool = False
    split: Literal["dev", "test"] = "test"

    @field_validator("expected_item_ids")
    @classmethod
    def _unique_ids(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError(f"duplicate expected_item_ids: {v}")
        return v


@dataclass(frozen=True, slots=True)
class FailureDetail:
    question_id: str
    index: int
    expected_item_ids: tuple[str, ...]
    actual_item_ids: tuple[str, ...]
    expected_score: float
    actual_score: float
    tolerance: float
    status: str


@dataclass(frozen=True, slots=True)
class QuestionResult:
    question_id: str
    subject: str
    n: int
    exact_matches: int
    within_tolerance: int
    failures: tuple[FailureDetail, ...] = field(default_factory=tuple)

    @property
    def exact_match_pct(self) -> float:
        return (self.exact_matches / self.n * 100.0) if self.n else 0.0

    @property
    def within_tolerance_pct(self) -> float:
        return (self.within_tolerance / self.n * 100.0) if self.n else 0.0


@dataclass(frozen=True, slots=True)
class SubjectResult:
    subject: str
    n: int
    exact_matches: int
    within_tolerance: int
    failure_count: int

    @property
    def exact_match_pct(self) -> float:
        return (self.exact_matches / self.n * 100.0) if self.n else 0.0

    @property
    def within_tolerance_pct(self) -> float:
        return (self.within_tolerance / self.n * 100.0) if self.n else 0.0


@dataclass(frozen=True, slots=True)
class GoldReport:
    threshold: float
    synthetic: bool
    allow_synthetic: bool
    total_n: int
    total_exact: int
    total_within: int
    total_failures: int
    verdict: Literal["PASS", "PASS_SYNTHETIC", "FAIL", "REFUSED_SYNTHETIC"]
    per_question: tuple[QuestionResult, ...]
    per_subject: tuple[SubjectResult, ...]

    @property
    def exact_match_rate(self) -> float:
        return (self.total_exact / self.total_n) if self.total_n else 0.0

    @property
    def within_tolerance_rate(self) -> float:
        return (self.total_within / self.total_n) if self.total_n else 0.0

    @property
    def passed(self) -> bool:
        return self.verdict in ("PASS", "PASS_SYNTHETIC")


def _parse_entry(raw: Any, source: str, lineno: int) -> GoldEntry:
    if not isinstance(raw, dict):
        raise GoldSetError(f"{source}:{lineno}: expected a JSON object")
    try:
        return GoldEntry.model_validate(raw)
    except Exception as exc:
        raise GoldSetError(f"{source}:{lineno}: {exc}") from exc


def load_gold_file(path: str | Path) -> list[GoldEntry]:
    """Load gold entries from a single ``.jsonl`` or ``.json`` file."""
    p = Path(path)
    if not p.exists():
        raise GoldSetError(f"gold file does not exist: {p}")
    text = p.read_text(encoding="utf-8-sig")
    entries: list[GoldEntry] = []

    if p.suffix.lower() == ".jsonl":
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise GoldSetError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
            entries.append(_parse_entry(raw, str(p), lineno))
    elif p.suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GoldSetError(f"{p}: invalid JSON: {exc}") from exc
        if isinstance(data, list):
            for idx, item in enumerate(data, start=1):
                entries.append(_parse_entry(item, str(p), idx))
        elif isinstance(data, dict) and isinstance(data.get("entries"), list):
            file_synthetic = bool(data.get("synthetic", False))
            for idx, item in enumerate(data["entries"], start=1):
                if isinstance(item, dict) and file_synthetic and "synthetic" not in item:
                    item = {**item, "synthetic": True}
                entries.append(_parse_entry(item, str(p), idx))
        else:
            raise GoldSetError(f"{p}: JSON gold file must be a list or object with 'entries'")
    else:
        raise GoldSetError(f"{p}: unsupported gold file extension (use .json or .jsonl)")

    return entries


def load_gold_dir(gold_dir: str | Path = DEFAULT_GOLD_DIR) -> list[GoldEntry]:
    """Load all ``*.json`` and ``*.jsonl`` files from a gold directory."""
    d = Path(gold_dir)
    if not d.exists() or not d.is_dir():
        raise GoldSetError(f"gold directory does not exist: {d}")
    files = sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in (".json", ".jsonl")
    )
    entries: list[GoldEntry] = []
    for f in files:
        entries.extend(load_gold_file(f))
    if not entries:
        raise GoldSetError(f"no gold entries found in {d}")
    return entries


def is_synthetic_gold(entries: Sequence[GoldEntry]) -> bool:
    return any(
        e.synthetic or bool(e.grader_metadata.get("synthetic", False))
        for e in entries
    )


def tolerance_for_entry(
    entry: GoldEntry,
    question: Question,
    tolerance_by_type: dict[str, float] | None = None,
) -> float:
    """Resolve accuracy tolerance for a gold entry.

    Spec defaults:
    - ``short_factual``: exact match (0.0)
    - ``essay``: ±1 out of 10 (scaled to ``entry.max_score``)
    """
    if entry.tolerance is not None:
        return entry.tolerance
    if tolerance_by_type and entry.question_type in tolerance_by_type:
        return float(tolerance_by_type[entry.question_type])
    if entry.question_type == "essay":
        return round(entry.max_score / 10.0, 6)
    return 0.0


def _validate_entry_against_question(entry: GoldEntry, question: Question) -> None:
    if entry.rubric_version != question.rubric_version:
        raise GoldSetError(
            f"{entry.question_id}: rubric_version mismatch "
            f"(gold={entry.rubric_version!r}, question={question.rubric_version!r})"
        )
    if abs(entry.max_score - question.max_score) > 1e-6:
        raise GoldSetError(
            f"{entry.question_id}: max_score mismatch "
            f"(gold={entry.max_score}, question={question.max_score})"
        )
    unknown = [i for i in entry.expected_item_ids if i not in question.item_ids]
    if unknown:
        raise GoldSetError(
            f"{entry.question_id}: unknown expected_item_ids {unknown}"
        )
    computed = score_items(question, entry.expected_item_ids)
    if abs(computed - entry.expected_score) > 1e-6:
        raise GoldSetError(
            f"{entry.question_id}: expected_score {entry.expected_score} does not match "
            f"rubric score {computed} for items {entry.expected_item_ids}"
        )


def make_echo_client(question: Question, entries: Sequence[GoldEntry]) -> LLMClient:
    """Deterministic offline client for synthetic plumbing tests ONLY.

    Maps each normalized answer back to the gold entry's expected item IDs so
    the full Pipeline (normalize -> dedup -> route -> grade -> score) executes
    end-to-end without spending API credits.
    """
    from gapi.normalize import normalize
    import re

    lookup: dict[str, str] = {}
    for entry in entries:
        grader, _ = normalize(entry.answer_text, question)
        lookup[grader] = ",".join(entry.expected_item_ids) or "-"

    line_re = re.compile(r"^(\d+)\|<(ans_[0-9a-f]+)>(.*?)</\2>$", re.MULTILINE)

    def _respond(prompt: str) -> str:
        out: list[str] = []
        for idx, _tag, body in line_re.findall(prompt):
            out.append(f"{idx}|{lookup.get(body, '-')}")
        return "\n".join(out)

    return MockClient(responder=_respond)


def evaluate_gold(
    entries: Sequence[GoldEntry],
    questions: dict[str, Question],
    client_factory: Callable[[Question, Sequence[GoldEntry]], LLMClient] | None = None,
    *,
    model: str = "mock",
    provider: str = "mock",
    threshold: float = DEFAULT_THRESHOLD,
    allow_synthetic: bool = False,
    tolerance_by_type: dict[str, float] | None = None,
    split: str | None = "test",
) -> GoldReport:
    """Evaluate gold entries through the real ``Pipeline``."""
    if not entries:
        raise GoldSetError("gold set is empty")
    if split is not None and split != "all":
        entries = [e for e in entries if e.split == split]
        if not entries:
            raise GoldSetError(f"no gold entries match split={split!r} (use --split all or --split dev)")
    if not 0.0 <= threshold <= 1.0:
        raise GoldSetError(f"threshold must be between 0.0 and 1.0, got {threshold}")

    synthetic = is_synthetic_gold(entries)
    by_question: dict[str, list[GoldEntry]] = {}
    for entry in entries:
        if entry.question_id not in questions:
            raise GoldSetError(f"unknown question_id in gold set: {entry.question_id!r}")
        _validate_entry_against_question(entry, questions[entry.question_id])
        by_question.setdefault(entry.question_id, []).append(entry)

    factory = client_factory or make_echo_client
    q_results: list[QuestionResult] = []
    subj_agg: dict[str, list[int]] = {}  # subject -> [n, exact, within, failures]

    for qid in sorted(by_question):
        q_entries = by_question[qid]
        question = questions[qid]
        subject = q_entries[0].subject or question.subject or "unspecified"
        subs = [
            Submission(
                submission_id=f"gold-{qid}-{idx}",
                student_id="gold-anon",
                question_id=qid,
                answer=e.answer_text,
            )
            for idx, e in enumerate(q_entries, start=1)
        ]
        client = factory(question, q_entries)
        batch_size = min(20, max(1, len(subs)))
        pipe = Pipeline(
            question,
            client,
            model=model,
            provider=provider,
            config=PipelineConfig(batch_size=batch_size, allow_small=True),
        )
        grades = pipe.grade(subs)

        exact = 0
        within = 0
        failures: list[FailureDetail] = []
        for idx, (entry, grade) in enumerate(zip(q_entries, grades), start=1):
            tol = tolerance_for_entry(entry, question, tolerance_by_type)
            is_exact = set(grade.item_ids) == set(entry.expected_item_ids)
            is_within = abs(grade.score - entry.expected_score) <= tol + 1e-9
            if is_exact:
                exact += 1
            if is_within:
                within += 1
            else:
                failures.append(
                    FailureDetail(
                        question_id=qid,
                        index=idx,
                        expected_item_ids=tuple(entry.expected_item_ids),
                        actual_item_ids=tuple(grade.item_ids),
                        expected_score=entry.expected_score,
                        actual_score=grade.score,
                        tolerance=tol,
                        status=grade.status,
                    )
                )

        qr = QuestionResult(
            question_id=qid,
            subject=subject,
            n=len(q_entries),
            exact_matches=exact,
            within_tolerance=within,
            failures=tuple(failures),
        )
        q_results.append(qr)
        agg = subj_agg.setdefault(subject, [0, 0, 0, 0])
        agg[0] += qr.n
        agg[1] += qr.exact_matches
        agg[2] += qr.within_tolerance
        agg[3] += len(qr.failures)

    subj_results = tuple(
        SubjectResult(
            subject=subj,
            n=vals[0],
            exact_matches=vals[1],
            within_tolerance=vals[2],
            failure_count=vals[3],
        )
        for subj, vals in sorted(subj_agg.items())
    )

    total_n = sum(q.n for q in q_results)
    total_exact = sum(q.exact_matches for q in q_results)
    total_within = sum(q.within_tolerance for q in q_results)
    total_failures = sum(len(q.failures) for q in q_results)
    rate = (total_within / total_n) if total_n else 0.0

    if synthetic and not allow_synthetic:
        verdict: Literal["PASS", "PASS_SYNTHETIC", "FAIL", "REFUSED_SYNTHETIC"] = (
            "REFUSED_SYNTHETIC"
        )
    elif rate >= threshold:
        verdict = "PASS_SYNTHETIC" if synthetic else "PASS"
    else:
        verdict = "FAIL"

    return GoldReport(
        threshold=threshold,
        synthetic=synthetic,
        allow_synthetic=allow_synthetic,
        total_n=total_n,
        total_exact=total_exact,
        total_within=total_within,
        total_failures=total_failures,
        verdict=verdict,
        per_question=tuple(q_results),
        per_subject=subj_results,
    )


def format_report_table(report: GoldReport) -> str:
    """Format the per-question and per-subject accuracy table."""
    lines = [
        f"{'QUESTION':<20} {'N':>5} {'EXACT %':>9} {'WITHIN %':>9} {'FAILURES':>9}",
    ]
    for q in report.per_question:
        lines.append(
            f"{q.question_id:<20} {q.n:>5} {q.exact_match_pct:>8.1f}% "
            f"{q.within_tolerance_pct:>8.1f}% {len(q.failures):>9}"
        )
    lines.append("")
    lines.append(f"{'SUBJECT':<20} {'N':>5} {'EXACT %':>9} {'WITHIN %':>9} {'FAILURES':>9}")
    for s in report.per_subject:
        lines.append(
            f"{s.subject:<20} {s.n:>5} {s.exact_match_pct:>8.1f}% "
            f"{s.within_tolerance_pct:>8.1f}% {s.failure_count:>9}"
        )
    lines.append("")
    lines.append(
        f"TOTAL: N={report.total_n} exact={report.exact_match_rate * 100:.1f}% "
        f"within={report.within_tolerance_rate * 100:.1f}% "
        f"failures={report.total_failures} threshold={report.threshold * 100:.1f}%"
    )
    if report.verdict == "REFUSED_SYNTHETIC":
        lines.append(
            "VERDICT: REFUSED_SYNTHETIC — gold set contains synthetic placeholder "
            "data. Re-run with --allow-synthetic for CI plumbing checks only; "
            "replace with real teacher-graded data before launch."
        )
    elif report.verdict == "PASS_SYNTHETIC":
        lines.append(
            "VERDICT: PASS_SYNTHETIC (plumbing check only — NOT accuracy evidence)"
        )
    else:
        lines.append(f"VERDICT: {report.verdict}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gapi.evals.gold",
        description="Evaluate grading pipeline against a teacher-graded gold set.",
    )
    parser.add_argument(
        "--gold-dir", default=str(DEFAULT_GOLD_DIR),
        help="directory containing gold JSON/JSONL files",
    )
    parser.add_argument(
        "--questions", default=str(DEFAULT_QUESTIONS_DIR),
        help="question JSON file or directory",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help="minimum within-tolerance agreement rate (default 0.97)",
    )
    parser.add_argument(
        "--allow-synthetic", action="store_true",
        help="allow passing on synthetic placeholder gold sets (CI plumbing only)",
    )
    parser.add_argument(
        "--split", default="test",
        help="gold split to evaluate: 'test' (default), 'dev', or 'all'",
    )
    parser.add_argument(
        "--json", action="store_true", dest="as_json",
        help="emit JSON report instead of ASCII table",
    )
    args = parser.parse_args(argv)

    try:
        entries = load_gold_dir(args.gold_dir)
        questions = load_questions(args.questions)
        report = evaluate_gold(
            entries,
            questions,
            threshold=args.threshold,
            allow_synthetic=args.allow_synthetic,
            split=args.split,
        )
    except (GoldSetError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        payload = {
            "verdict": report.verdict,
            "synthetic": report.synthetic,
            "threshold": report.threshold,
            "total_n": report.total_n,
            "exact_match_rate": report.exact_match_rate,
            "within_tolerance_rate": report.within_tolerance_rate,
            "total_failures": report.total_failures,
            "per_question": [
                {
                    "question_id": q.question_id,
                    "subject": q.subject,
                    "n": q.n,
                    "exact_match_pct": round(q.exact_match_pct, 2),
                    "within_tolerance_pct": round(q.within_tolerance_pct, 2),
                    "failures": len(q.failures),
                }
                for q in report.per_question
            ],
            "per_subject": [
                {
                    "subject": s.subject,
                    "n": s.n,
                    "exact_match_pct": round(s.exact_match_pct, 2),
                    "within_tolerance_pct": round(s.within_tolerance_pct, 2),
                    "failures": s.failure_count,
                }
                for s in report.per_subject
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_report_table(report))

    if report.verdict == "REFUSED_SYNTHETIC":
        return 2
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
