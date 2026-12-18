"""Command-line interface (T10).

    python -m gapi.cli grade --question samples/question_ar.json \
        --answers out/answers.jsonl --out out/grades.jsonl \
        --provider ollama --model medo-fast:latest

Answers JSONL: {"submission_id", "student_id", "answer"}
Grades JSONL: one Grade per line, same order as the input.

student_id is NOT in the Grade output (Grade has no student_id field) and NEVER enters the prompt (T5). A mock run
is labelled on stderr; its grades are plumbing evidence, not accuracy evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cache import InMemoryCache
from .llm import (
    LLMFatalError,
    OLLAMA_URL,
    MockClient,
    OllamaClient,
    OpenRouterClient,
    UsageRecorder,
    resolve_ollama_model,
    resolve_openrouter_model,
    resolve_provider_slug,
)
from .pipeline import Pipeline, PipelineConfig
from .router import RoutingConfig, load_injection_words, routing_config_from_question
from .rubric import load_question
from .schema import Submission
from .pricing import cost_usd, pricing_for_provider
import os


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


def write_grade_incremental(grade, partial_path: str) -> None:
    """Append one grade to the partial file and flush."""
    Path(partial_path).parent.mkdir(parents=True, exist_ok=True)
    with open(partial_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(grade.model_dump(), ensure_ascii=False) + "\n")
        f.flush()


def make_client(args):
    if args.provider == "mock":
        return MockClient(mode=args.mock_mode), "mock", "mock"
    if args.provider == "ollama":
        model = resolve_ollama_model(args.model)
        base_url = os.environ.get("GAPI_OLLAMA_URL") or OLLAMA_URL
        return (OllamaClient(model=model, num_ctx=args.num_ctx, base_url=base_url),
                model, "ollama")
    if args.provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key or key.startswith("sk-or-..."):
            raise CliError("OPENROUTER_API_KEY is unset or still the placeholder")
        slug = resolve_provider_slug()
        model = resolve_openrouter_model(args.model)
        return OpenRouterClient(api_key=key, model=model, provider_only=(slug,)), model, slug
    raise CliError(f"unknown provider {args.provider!r}")




def run(args: argparse.Namespace) -> int:
    # G3: a leftover <out>.partial means an earlier run did not finish cleanly.
    # Refuse to append to it: mixing two runs would corrupt the output. No
    # resume logic is implemented; --overwrite-partial deletes it first.
    partial = args.out + ".partial"
    if Path(partial).exists():
        if getattr(args, "overwrite_partial", False):
            Path(partial).unlink()
        else:
            raise CliError(
                f"stale partial file exists: {partial}. "
                f"Re-run with --overwrite-partial to delete it and start fresh, "
                f"or inspect the file and move it away first."
            )

    question = load_question(args.question)
    subs = read_answers(args.answers, question.question_id)
    client, model, provider = make_client(args)
    recorder = UsageRecorder(client)

    if args.provider == "mock":
        print("MODE: mock client - plumbing evidence only, not accuracy evidence", file=sys.stderr)

    routing = routing_config_from_question(
        question,
        injection_words=load_injection_words(),
        overrides={
            "pass_mark": args.pass_mark,
            "pass_mark_distance": args.pass_mark_distance,
            "length_min": args.length_min,
            "length_max": args.length_max,
        },
    )
    pipe = Pipeline(
        question, recorder, model=model, provider=provider,
        cache=InMemoryCache(),
        config=PipelineConfig(batch_size=args.batch_size, routing=routing),
    )
    partial = args.out + ".partial"
    try:
        grades = pipe.grade(subs, on_grade=lambda g: write_grade_incremental(g, partial))
    except Exception:
        # partial file stays on crash
        raise
    write_grades(grades, args.out)
    Path(partial).unlink(missing_ok=True)

    st = pipe.stats()
    auto = sum(1 for g in grades if g.status == "auto")
    review = sum(1 for g in grades if g.status == "review")
    llm_errors = sum(1 for g in grades if "llm_error" in g.flags)
    print(f"question={question.question_id} provider={provider} model={model}")
    print(f"answers={len(grades)} auto={auto} review={review} llm_errors={llm_errors} "
          f"calls={recorder.calls} unique_keys={st['unique_keys']} retries={pipe.retry_calls}")
    if llm_errors:
        print(f"WARNING: {llm_errors} answer(s) could not be graded because the model "
              f"provider failed; they are written as review with the llm_error flag.",
              file=sys.stderr)
    print(f"tokens prompt={recorder.prompt_tokens} completion={recorder.completion_tokens} "
          f"reasoning={recorder.reasoning_tokens} cached={recorder.cached_tokens}")
    if args.provider == "openrouter" and pricing_for_provider(provider) is not None:
        cost = cost_usd(recorder.prompt_tokens, recorder.completion_tokens, recorder.cached_tokens, pricing_for_provider(provider))
        print(f"cost_usd={cost:.6f}")
    else:
        print("cost_usd=n/a")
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
    g.add_argument("--model", default=None)
    g.add_argument("--num-ctx", type=int, default=8192)
    g.add_argument("--batch-size", type=int, default=20)
    g.add_argument("--mock-mode", choices=["dash", "full"], default="dash")
    g.add_argument("--pass-mark", type=float, default=None, help="override question pass_mark")
    g.add_argument("--pass-mark-distance", type=float, default=None, help="override question pass_mark_distance")
    g.add_argument("--length-min", type=int, default=None, help="override question length_min")
    g.add_argument("--length-max", type=int, default=None, help="override question length_max")
    g.add_argument("--overwrite-partial", action="store_true",
                   help="delete a stale <out>.partial before starting")
    g.set_defaults(func=run)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except LLMFatalError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        print("Provider configuration error (bad key, no credit, or unknown model). "
              "The partial file was kept for inspection.", file=sys.stderr)
        return 3
    except CliError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
