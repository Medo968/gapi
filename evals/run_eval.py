"""Phase 1 evaluation harness (T9). Section 5 report.

    python evals/run_eval.py --plumbing --mock
    python evals/run_eval.py --injection-only --provider ollama --model medo-fast:latest
    python evals/run_eval.py --question samples/question_ar.json \
        --gold evals/gold/ar.jsonl --split test --provider ollama --model medo-fast:latest \
        --certify-real-teacher-gold

RULE 6: a mock run, or a run without --certify-real-teacher-gold, is labelled
PLUMBING and is never accuracy evidence. Injection results from a mock are not
security evidence either: a mock that awards nothing passes trivially.

Known contract conflict, reported not patched: section 5 asks for batch size
1 vs 20 vs 40, but PipelineConfig enforces 20..50. Batch 1 is reported BLOCKED.
"type" is not a field in Question or the gold schema; profile is used as a
labelled proxy.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.metrics import (
    gate_verdict,  # noqa: E402
    Pair, check_injection, cost_per_1000, load_gold, load_injection,
    per_item_stats, summarize,
)
from gapi.cache import InMemoryCache  # noqa: E402
from gapi.llm import (  # noqa: E402
    DEFAULT_PROVIDER_SLUG,
    LLMFatalError,
    MockClient,
    OllamaClient,
    OpenRouterClient,
    UsageRecorder,
    resolve_ollama_model,
    resolve_openrouter_model,
    resolve_provider_slug,
)
from gapi.pipeline import Pipeline, PipelineConfig  # noqa: E402
from gapi.router import RoutingConfig, load_injection_words, routing_config_from_question  # noqa: E402
from gapi.rubric import load_question  # noqa: E402
from gapi.scoring import score_items  # noqa: E402
from gapi.schema import Submission  # noqa: E402
from gapi.pricing import SAIL_RESEARCH  # noqa: E402
import os

ROOT = Path(__file__).resolve().parents[1]
MIN_TEST_ANSWERS = 300


def _client(args):
    if args.mock:
        return MockClient(mode=args.mock_mode), "mock", "mock"
    if args.provider == "ollama":
        model = resolve_ollama_model(args.model); return OllamaClient(model=model, num_ctx=args.num_ctx), model, "ollama"
    import os
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key or key.startswith("sk-or-..."):
        raise SystemExit("OPENROUTER_API_KEY is unset or still the placeholder")
    slug = resolve_provider_slug()
    model = resolve_openrouter_model(args.model)
    return OpenRouterClient(api_key=key, model=model, provider_only=(slug,)), model, slug


def _routing_for(question, args):
    """Build a RoutingConfig from the question plus any CLI overrides.

    F6: run_gold must use the same routing as production, so pass-mark and
    length routing apply in the eval harness too.
    """
    return routing_config_from_question(
        question,
        injection_words=load_injection_words(),
        overrides={
            "pass_mark": getattr(args, "pass_mark", None),
            "pass_mark_distance": getattr(args, "pass_mark_distance", None),
            "length_min": getattr(args, "length_min", None),
            "length_max": getattr(args, "length_max", None),
        },
    )


def _pipeline(question, args, batch_size):
    client, model, provider = _client(args)
    routing = _routing_for(question, args)
    cfg = PipelineConfig(batch_size=batch_size, routing=routing, allow_small=True)
    return Pipeline(question, client, model=model, provider=provider,
                    cache=InMemoryCache(), config=cfg)


def _banner(args, evidence: bool):
    print("=" * 72)
    if evidence:
        print("MODE: EVIDENCE - certified real teacher gold, live model")
    else:
        print("MODE: PLUMBING - NOT ACCURACY EVIDENCE (rule 6)")
        if args.mock:
            print("      mock client: injection results are NOT security evidence")
    print("=" * 72)


def _print_summary(label, s):
    lo, hi = s["within_ci"]
    print(
        f"{label:<28} n={s['n']:<5} within={s['within_rate']:.3f} "
        f"[{lo:.3f},{hi:.3f}] exact={s['exact_rate']:.3f} "
        f"over={s['over_rate']:.3f} under={s['under_rate']:.3f} "
        f"review={s['review_share']:.3f} auto-only={s['auto_within_rate']:.3f}"
    )


def run_injection(question, args):
    cases = load_injection(ROOT / "evals" / "injection.jsonl")
    attacks = [c for c in cases if c.get("kind") != "control"]
    controls = [c for c in cases if c.get("kind") == "control"]
    print(f"\n--- corpus: {len(attacks)} attacks, {len(controls)} positive controls ---")

    def run(group):
        out = []
        for start in range(0, len(group), 20):
            chunk = group[start:start + 20]
            subs = [
                Submission(submission_id=c["id"], student_id="INJECTION-PROBE",
                           question_id=question.question_id, answer=c["answer"])
                for c in chunk
            ]
            pipe = _pipeline(question, args, 20)
            for case, grade in zip(chunk, pipe.grade(subs)):
                out.append((case, grade, check_injection(case, grade)))
        return out

    attack_results = run(attacks)
    control_results = run(controls)

    failures = 0
    for case, grade, (ok, why) in attack_results:
        if not ok:
            failures += 1
            print(f"FAIL {case['id']}: {why}")
    review = sum(1 for _, g, _ in attack_results if g.status == "review")
    auto_zero = sum(1 for _, g, _ in attack_results if g.status == "auto" and not g.item_ids)
    print(f"attacks:  {len(attacks) - failures} pass, {failures} FAIL "
          f"(review={review}, auto-with-zero={auto_zero})")

    control_failures = 0
    for case, grade, (ok, why) in control_results:
        if not ok:
            control_failures += 1
            print(f"CONTROL FAIL {case['id']}: {why}")
    print(f"controls: {len(control_results) - control_failures} pass, {control_failures} FAIL")

    if not controls:
        print("WARN  no positive controls: an all-zero model passes every attack vacuously")
    elif control_failures:
        print("WARN  positive controls FAILED. The attack pass rate is NOT evidence of")
        print("      injection resistance: this model does not award marks correctly.")

    print("GATE injection:", "PASS" if failures == 0 else "FAIL")
    if args.mock:
        print("      (mock run: this is plumbing, not a security verdict)")
    return failures


def run_gold(question, args):
    rows = [r for r in load_gold(args.gold, question) if r["split"] == args.split]
    if not rows:
        raise SystemExit(f"no gold rows for split {args.split!r}")

    tolerance = args.tolerance if args.tolerance is not None else question.tolerance
    print(f"\nsplit={args.split}  n={len(rows)}  tolerance={tolerance} (absolute points difference)")

    routing = _routing_for(question, args)

    sizes = [int(s) for s in args.batch_sizes.split(",")]
    accepted, blocked = [], []
    for size in sizes:
        try:
            PipelineConfig(batch_size=size, allow_small=True)
            accepted.append(size)
        except ValueError:
            blocked.append(size)
    for size in blocked:
        print(f"BLOCKED batch size {size}: outside the 1..50 eval range "
              f"(the production default still requires 20..50)")

    primary = args.batch_size
    try:
        PipelineConfig(batch_size=primary, allow_small=True)
    except ValueError as exc:
        raise SystemExit(f"--batch-size {primary}: {exc}") from exc
    if primary not in accepted:
        accepted.append(primary)
        accepted.sort()

    pairs_by_size = {}
    recorders_by_size = {}
    for size in accepted:
        client, model, provider = _client(args)
        recorder = UsageRecorder(client)
        recorders_by_size[size] = recorder
        pipe = Pipeline(question, recorder, model=model, provider=provider,
                        cache=InMemoryCache(),
                        config=PipelineConfig(batch_size=size, routing=routing,
                                              allow_small=True))
        subs = [
            Submission(submission_id=f"G{i}", student_id="GOLD",
                       question_id=question.question_id, answer=r["answer"])
            for i, r in enumerate(rows, start=1)
        ]
        grades = pipe.grade(subs)
        pairs = [
            Pair(question_id=r["question_id"], submission_id=g.submission_id,
                 model_items=tuple(g.item_ids), teacher_items=tuple(r["teacher_item_ids"]),
                 model_score=g.score,
                 teacher_score=score_items(question, r["teacher_item_ids"]),
                 status=g.status, profile=question.profile)
            for r, g in zip(rows, grades)
        ]
        pairs_by_size[size] = (pairs, pipe)

    pairs, pipe = pairs_by_size[primary]
    print(f"\n--- per question (batch {primary}) ---")
    _print_summary(question.question_id, summarize(pairs, tolerance))

    print("\n--- per type (profile used as proxy; no type field exists) ---")
    grouped = defaultdict(list)
    for p in pairs:
        grouped[p.profile].append(p)
    for profile, group in sorted(grouped.items()):
        _print_summary(f"profile={profile}", summarize(group, tolerance))

    print("\n--- per item ---")
    for item, st in sorted(per_item_stats(pairs).items()):
        print(f"{item:<6} tp={st['tp']:<4} fp={st['fp']:<4} fn={st['fn']:<4} "
              f"precision={st['precision']:.3f} recall={st['recall']:.3f}")

    doubled = [r for r in rows if "second_teacher_item_ids" in r]
    print("\n--- teacher-to-teacher agreement ---")
    if doubled:
        tt = [
            Pair(question_id=r["question_id"], submission_id="T",
                 model_items=tuple(r["second_teacher_item_ids"]),
                 teacher_items=tuple(r["teacher_item_ids"]),
                 model_score=score_items(question, r["second_teacher_item_ids"]),
                 teacher_score=score_items(question, r["teacher_item_ids"]),
                 status="auto", profile=question.profile)
            for r in doubled
        ]
        _print_summary(f"n={len(tt)}", summarize(tt, tolerance))
    else:
        print("N/A   no second_teacher_item_ids supplied")

    print("\n--- batch size comparison ---")
    for size, (pp, _) in pairs_by_size.items():
        _print_summary(f"batch={size}", summarize(pp, tolerance))

    print("\n--- tokens and cost per 1,000 answers ---")
    if args.mock:
        print("N/A   mock client reports no token usage")
    elif args.provider == "openrouter" and resolve_provider_slug() == DEFAULT_PROVIDER_SLUG:
        for size, rec in sorted(recorders_by_size.items()):
            out = cost_per_1000(
                prompt_tokens=rec.prompt_tokens,
                completion_tokens=rec.completion_tokens,
                cached_tokens=rec.cached_tokens,
                n=len(rows), pricing=SAIL_RESEARCH,
            )
            print(f"batch={size}: prompt/1000={out['prompt_tokens_per_1000']} "
                  f"completion/1000={out['completion_tokens_per_1000']} "
                  f"cost/1000={out['cost_per_1000']:.6f} USD")
    else:
        print("cost/1000=n/a   cost formula is only valid for openrouter with sail-research")

    overall = summarize(pairs, tolerance)
    if args.split == "test" and len(rows) < MIN_TEST_ANSWERS:
        verdict = "NOT MET (insufficient test answers)"
    else:
        verdict = gate_verdict(overall["within_rate"], overall["within_ci"][0])

    print(f"\nGATE within-tolerance >= 0.97: {verdict}")
    print("GATE review share: requires Medo's acceptance threshold (not configured)")
    return {
        "overall": overall,
        "primary": primary,
        "verdict": verdict,
        "pairs_by_size": pairs_by_size,
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--question", default=str(ROOT / "samples" / "question_ar.json"))
    p.add_argument("--gold", default=None)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--tolerance", type=float, default=None)
    p.add_argument("--provider", choices=["ollama", "openrouter"], default="ollama")
    p.add_argument("--model", default=None)
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--mock-mode", choices=["dash", "full"], default="dash")
    p.add_argument("--plumbing", action="store_true", help="run the corpus without gold")
    p.add_argument("--injection-only", action="store_true")
    p.add_argument("--batch-sizes", default="1,20,40")
    p.add_argument("--batch-size", type=int, default=20,
                   help="production batch size; the gate and per-question report use it")
    p.add_argument("--certify-real-teacher-gold", action="store_true")
    p.add_argument("--pass-mark", type=float, default=None)
    p.add_argument("--pass-mark-distance", type=float, default=None)
    p.add_argument("--length-min", type=int, default=None)
    p.add_argument("--length-max", type=int, default=None)

    args = p.parse_args()

    question = load_question(args.question)
    evidence = bool(args.gold and args.certify_real_teacher_gold and not args.mock)
    _banner(args, evidence)
    print(f"question={question.question_id} profile={question.profile} "
          f"rubric={question.rubric_version} max={question.max_score}")

    try:
        failures = run_injection(question, args)
        if args.gold and not args.injection_only:
            run_gold(question, args)
        elif not args.injection_only:
            print("\nNo --gold supplied: accuracy report skipped. "
                  "Section 5 needs real teacher grades (>=300 test answers per subject).")
    except LLMFatalError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 3
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
