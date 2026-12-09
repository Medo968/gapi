"""Command-line interface (T10).

    python -m gapi.cli grade --question samples/question_ar.json \
        --answers out/answers.jsonl --out out/grades.jsonl \
        --provider ollama --model medo-fast:latest

Answers JSONL: {"submission_id", "student_id", "answer"}
Grades JSONL: one Grade per line, same order as the input.

student_id is written to the output and NEVER enters the prompt (T5). A mock run
is labelled on stderr; its grades are plumbing evidence, not accuracy evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cache import InMemoryCache
from .llm import MockClient, OllamaClient, OpenRouterClient
from .pipeline import Pipeline, PipelineConfig
from .router import RoutingConfig, load_injection_words
from .rubric import load_question
from .schema import Submission


class CliError(ValueError):
    pass


def read_answers(path: str, question_id: str) -> list[Submission]:
    try:
        raw_lines = Path(path).read_text("utf-8-sig").splitlines()
    except OSError as exc:
        raise CliError(f"cannot read answers file {path}: {exc}") from exc
    seen: set[str] = set()
    out: list[Submission] = []
    for lineno, line in enumerate(raw_lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CliError(f"answers line {lineno}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise CliError(f"answers line {lineno}: expected a JSON object")
        for field in ("submission_id", "student_id", "answer"):
            if field not in row:
                raise CliError(f"answers line {lineno}: missing field {field!r}")
        if not isinstance(row["answer"], str):
            raise CliError(f"answers line {lineno}: answer must be a string")
        if row["submission_id"] in seen:
            raise CliError(f"answers line {lineno}: duplicate submission_id {row['submission_id']!r}")
        seen.add(row["submission_id"])
        out.append(Submission(
            submission_id=row["submission_id"], student_id=row["student_id"],
            question_id=question_id, answer=row["answer"],
        ))
    if not out:
        raise CliError("no answers to grade")
    return out


def write_grades(grades, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for grade in grades:
            fh.write(json.dumps(grade.model_dump(), ensure_ascii=False) + "\n")


def make_client(args):
    if args.provider == "mock":
        return MockClient(mode=args.mock_mode), "mock", "mock"
    if args.provider == "ollama":
        return OllamaClient(model=args.model, num_ctx=args.num_ctx), args.model, "ollama"
    if args.provider == "openrouter":
        import os
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key or key.startswith("sk-or-..."):
            raise CliError("OPENROUTER_API_KEY is unset or still the placeholder")
        return OpenRouterClient(api_key=key, model=args.model), args.model, "together"
    raise CliError(f"unknown provider {args.provider!r}")


class _UsageRecorder:
    """Wraps any LLMClient and sums token usage without touching pipeline.py."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.cached_tokens = 0

    def complete(self, prompt: str):
        reply = self.inner.complete(prompt)
        self.calls += 1
        self.prompt_tokens += reply.usage.prompt_tokens
        self.completion_tokens += reply.usage.completion_tokens
        self.reasoning_tokens += reply.usage.reasoning_tokens
        self.cached_tokens += reply.usage.cached_prompt_tokens
        return reply


def run(args: argparse.Namespace) -> int:
    question = load_question(args.question)
    subs = read_answers(args.answers, question.question_id)
    client, model, provider = make_client(args)
    recorder = _UsageRecorder(client)

    if args.provider == "mock":
        print("MODE: mock client - plumbing evidence only, not accuracy evidence", file=sys.stderr)

    pipe = Pipeline(
        question, recorder, model=model, provider=provider,
        cache=InMemoryCache(),
        config=PipelineConfig(batch_size=args.batch_size,
                              routing=RoutingConfig(injection_words=load_injection_words())),
    )
    grades = pipe.grade(subs)
    write_grades(grades, args.out)

    st = pipe.stats()
    auto = sum(1 for g in grades if g.status == "auto")
    review = sum(1 for g in grades if g.status == "review")
    print(f"question={question.question_id} provider={provider} model={model}")
    print(f"answers={len(grades)} auto={auto} review={review} "
          f"calls={recorder.calls} unique_keys={st['unique_keys']} retries={pipe.retry_calls}")
    print(f"tokens prompt={recorder.prompt_tokens} completion={recorder.completion_tokens} "
          f"reasoning={recorder.reasoning_tokens} cached={recorder.cached_tokens}")
    if provider == "together":
        fresh = max(0, recorder.prompt_tokens - recorder.cached_tokens)
        cost = fresh * 5e-8 + recorder.cached_tokens * 1.8e-8 + recorder.completion_tokens * 4.8e-7
        print(f"cost_usd={cost:.6f}")
    print(f"wrote {args.out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="gapi.cli", description="GAPI Phase 1 grader")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("grade", help="grade a JSONL of answers against one question")
    g.add_argument("--question", required=True)
    g.add_argument("--answers", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--provider", choices=["mock", "ollama", "openrouter"], default="mock")
    g.add_argument("--model", default="medo-fast:latest")
    g.add_argument("--num-ctx", type=int, default=8192)
    g.add_argument("--batch-size", type=int, default=20)
    g.add_argument("--mock-mode", choices=["dash", "full"], default="dash")
    g.set_defaults(func=run)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except CliError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
