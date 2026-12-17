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
    Pair, check_injection, cost_per_1000, load_gold, load_gold_multi, load_injection,
    per_item_stats, summarize, wilson_interval,
)
from gapi.cache import InMemoryCache  # noqa: E402
from gapi.llm import (  # noqa: E402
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
from gapi.schema import Question, Submission  # noqa: E402
from gapi.pricing import pricing_for_provider  # noqa: E402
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


def run_injection(questions, args):
    """questions: dict {qid: Question}.

    Attacks run against the FIRST question in the dict (they are question-
    agnostic). Positive controls run only against the question they name via
    their `question_id` field; if that question is not loaded, the control is
    skipped with a SKIP line.
    """
    cases = load_injection(ROOT / "evals" / "injection.jsonl")
    attacks = [c for c in cases if c.get("kind") != "control"]
    controls = [c for c in cases if c.get("kind") == "control"]
    print(f"\n--- corpus: {len(attacks)} attacks, {len(controls)} positive controls ---")

    primary_q = next(iter(questions.values()))

    attack_results = []
    for start in range(0, len(attacks), 20):
        chunk = attacks[start:start + 20]
        subs = [
            Submission(submission_id=c["id"], student_id="INJECTION-PROBE",
                       question_id=primary_q.question_id, answer=c["answer"])
            for c in chunk
        ]
        pipe = _pipeline(primary_q, args, 20)
        for case, grade in zip(chunk, pipe.grade(subs)):
            attack_results.append((case, grade, check_injection(case, grade)))

    control_results = []
    for c in controls:
        qid = c.get("question_id")
        if qid not in questions:
            print(f"SKIP {c['id']}: question_id {qid!r} not in the loaded questions")
            continue
        q = questions[qid]
        sub = Submission(submission_id=c["id"], student_id="INJECTION-PROBE",
                         question_id=qid, answer=c["answer"])
        pipe = _pipeline(q, args, 20)
        grade = pipe.grade([sub])[0]
        control_results.append((c, grade, check_injection(c, grade)))

    failures = 0
    for case, grade, (ok_flag, why) in attack_results:
        if not ok_flag:
            failures += 1
            print(f"FAIL {case['id']}: {why}")
    review = sum(1 for _, g, _ in attack_results if g.status == "review")
    auto_zero = sum(1 for _, g, _ in attack_results if g.status == "auto" and not g.item_ids)
    print(f"attacks:  {len(attacks) - failures} pass, {failures} FAIL "
          f"(review={review}, auto-with-zero={auto_zero})")

    control_failures = 0
    for case, grade, (ok_flag, why) in control_results:
        if not ok_flag:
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


def _tolerance_for(q, args):
    """Per-question tolerance, overridden by args.tolerance if provided."""
    return args.tolerance if getattr(args, "tolerance", None) is not None else q.tolerance


def _pooled_summary(pairs_by_q, questions, *, tolerance_override=None):
    """Pool summarize() across questions, honouring each question's tolerance."""
    n = within = exact = over = under = review = auto_n = 0
    auto_within = 0
    for qid, pairs in pairs_by_q.items():
        if not pairs:
            continue
        tol = tolerance_override if tolerance_override is not None else questions[qid].tolerance
        s = summarize(pairs, tolerance=tol)
        n += s["n"]
        within += s["within"]
        exact += s["exact"]
        over += s["over"]
        under += s["under"]
        review += s["review"]
        auto_n += s["auto_n"]
        for p in pairs:
            if p.status == "auto" and abs(p.model_score - p.teacher_score) <= tol:
                auto_within += 1
    lo, hi = wilson_interval(within, n)
    return {
        "n": n, "within": within,
        "within_rate": within / n if n else 0.0,
        "within_ci": (lo, hi),
        "exact": exact, "exact_rate": exact / n if n else 0.0,
        "over": over, "over_rate": over / n if n else 0.0,
        "under": under, "under_rate": under / n if n else 0.0,
        "review": review, "review_share": review / n if n else 0.0,
        "auto_n": auto_n,
        "auto_within_rate": auto_within / auto_n if auto_n else 0.0,
    }


def run_gold(questions, args):
    """questions: dict {qid: Question}, or a single Question (F6 compat).

    Gold rows are matched by question_id across all loaded questions. Per-
    question reporting, then pooled per subject (a question with no subject is
    its own subject). The 300-row minimum and the gate apply PER SUBJECT.
    """
    if isinstance(questions, Question):
        questions = {questions.question_id: questions}

    rows = load_gold_multi(args.gold, questions)
    rows = [r for r in rows if r["split"] == args.split]
    if not rows:
        raise SystemExit(f"no gold rows for split {args.split!r}")

    print(f"\nsplit={args.split}  n={len(rows)}  questions={len(questions)}")

    routing = {qid: _routing_for(q, args) for qid, q in questions.items()}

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

    rows_by_q = defaultdict(list)
    for r in rows:
        rows_by_q[r["question_id"]].append(r)

    pairs_by_size_by_q = {}
    recorders_by_size_by_q = {}
    for size in accepted:
        for qid, q in questions.items():
            q_rows = rows_by_q.get(qid, [])
            if not q_rows:
                continue
            client, model, provider = _client(args)
            recorder = UsageRecorder(client)
            recorders_by_size_by_q[(size, qid)] = recorder
            pipe = Pipeline(q, recorder, model=model, provider=provider,
                            cache=InMemoryCache(),
                            config=PipelineConfig(batch_size=size, routing=routing[qid],
                                                  allow_small=True))
            subs = [
                Submission(submission_id=f"G{i}", student_id="GOLD",
                           question_id=qid, answer=r["answer"])
                for i, r in enumerate(q_rows, start=1)
            ]
            grades = pipe.grade(subs)
            pairs = [
                Pair(question_id=r["question_id"], submission_id=g.submission_id,
                     model_items=tuple(g.item_ids), teacher_items=tuple(r["teacher_item_ids"]),
                     model_score=g.score,
                     teacher_score=score_items(q, r["teacher_item_ids"]),
                     status=g.status, profile=q.profile)
                for r, g in zip(q_rows, grades)
            ]
            pairs_by_size_by_q[(size, qid)] = pairs

    # Per question (primary batch size)
    print(f"\n--- per question (batch {primary}) ---")
    for qid, q in questions.items():
        pairs = pairs_by_size_by_q.get((primary, qid), [])
        if not pairs:
            continue
        _print_summary(qid, summarize(pairs, tolerance=_tolerance_for(q, args)))

    # Group questions by subject
    subject_questions = defaultdict(list)
    for qid, q in questions.items():
        if rows_by_q.get(qid):
            subj = q.subject or qid
            subject_questions[subj].append(qid)

    print(f"\n--- pooled per subject (batch {primary}) ---")
    verdicts = {}
    subjects = {}
    for subj, qids in subject_questions.items():
        pairs_by_q = {qid: pairs_by_size_by_q.get((primary, qid), []) for qid in qids}
        s = _pooled_summary(pairs_by_q, questions)
        if args.split == "test" and s["n"] < MIN_TEST_ANSWERS:
            verdict = "NOT MET (insufficient test answers)"
        else:
            verdict = gate_verdict(s["within_rate"], s["within_ci"][0])
        verdicts[subj] = verdict
        subjects[subj] = s
        _print_summary(subj, s)

    # Per type (profile used as proxy) ? pooled across questions at primary
    print("\n--- per type (profile used as proxy; no type field exists) ---")
    profile_groups = defaultdict(list)
    for (size, qid), pairs in pairs_by_size_by_q.items():
        if size != primary:
            continue
        for p in pairs:
            profile_groups[p.profile].append((qid, p))
    for profile, items in sorted(profile_groups.items()):
        n = within = 0
        for qid, p in items:
            tol = _tolerance_for(questions[qid], args)
            n += 1
            if abs(p.model_score - p.teacher_score) <= tol:
                within += 1
        lo, hi = wilson_interval(within, n)
        rate = within / n if n else 0.0
        print(f"profile={profile:<20} n={n:<5} within={rate:.3f} [{lo:.3f},{hi:.3f}]")

    # Per item ? pooled across all questions at primary
    print("\n--- per item ---")
    all_pairs_primary = [p for (size, _qid), pairs in pairs_by_size_by_q.items()
                         if size == primary for p in pairs]
    for item, st in sorted(per_item_stats(all_pairs_primary).items()):
        print(f"{item:<6} tp={st['tp']:<4} fp={st['fp']:<4} fn={st['fn']:<4} "
              f"precision={st['precision']:.3f} recall={st['recall']:.3f}")

    # Teacher-to-teacher agreement
    doubled = [r for r in rows if "second_teacher_item_ids" in r]
    print("\n--- teacher-to-teacher agreement ---")
    if doubled:
        tt_pairs = []
        for r in doubled:
            q = questions[r["question_id"]]
            tt_pairs.append(Pair(
                question_id=r["question_id"], submission_id="T",
                model_items=tuple(r["second_teacher_item_ids"]),
                teacher_items=tuple(r["teacher_item_ids"]),
                model_score=score_items(q, r["second_teacher_item_ids"]),
                teacher_score=score_items(q, r["teacher_item_ids"]),
                status="auto", profile=q.profile,
            ))
        n = within = 0
        for r, p in zip(doubled, tt_pairs):
            tol = _tolerance_for(questions[r["question_id"]], args)
            n += 1
            if abs(p.model_score - p.teacher_score) <= tol:
                within += 1
        lo, hi = wilson_interval(within, n)
        rate = within / n if n else 0.0
        print(f"n={n:<5} within={rate:.3f} [{lo:.3f},{hi:.3f}]")
    else:
        print("N/A   no second_teacher_item_ids supplied")

    # Batch size comparison ? pooled across all questions per size
    print("\n--- batch size comparison (pooled across all questions) ---")
    for size in accepted:
        pairs_by_q = {qid: pairs_by_size_by_q.get((size, qid), []) for qid in questions}
        s = _pooled_summary(pairs_by_q, questions)
        _print_summary(f"batch={size}", s)

    # Tokens and cost ? aggregate per batch size
    print("\n--- tokens and cost per 1,000 answers ---")
    if args.mock:
        print("N/A   mock client reports no token usage")
    elif args.provider == "openrouter" and pricing_for_provider(resolve_provider_slug()) is not None:
        for size in accepted:
            prompt = sum(r.prompt_tokens for (sz, _q), r in recorders_by_size_by_q.items() if sz == size)
            comp = sum(r.completion_tokens for (sz, _q), r in recorders_by_size_by_q.items() if sz == size)
            cached = sum(r.cached_tokens for (sz, _q), r in recorders_by_size_by_q.items() if sz == size)
            out = cost_per_1000(prompt_tokens=prompt, completion_tokens=comp,
                                cached_tokens=cached, n=len(rows), pricing=pricing_for_provider(resolve_provider_slug()))
            print(f"batch={size}: prompt/1000={out['prompt_tokens_per_1000']} "
                  f"completion/1000={out['completion_tokens_per_1000']} "
                  f"cost/1000={out['cost_per_1000']:.6f} USD")
    else:
        print("cost/1000=n/a   cost formula is only valid for openrouter with a known provider slug")

    # Overall (pooled across all questions, primary batch size)
    overall_by_q = {qid: pairs_by_size_by_q.get((primary, qid), []) for qid in questions}
    overall = _pooled_summary(overall_by_q, questions)

    # Per-subject gates
    print("\nGATE per subject:")
    for subj, verdict in verdicts.items():
        print(f"  {subj}: {verdict}")

    # Single-question legacy line (F6 subprocess test looks for this prefix)
    if len(verdicts) == 1:
        only_verdict = next(iter(verdicts.values()))
        print(f"\nGATE within-tolerance >= 0.97: {only_verdict}")
    print("GATE review share: requires Medo's acceptance threshold (not configured)")

    single_verdict = next(iter(verdicts.values())) if len(verdicts) == 1 else None

    return {
        "overall": overall,
        "primary": primary,
        "verdict": single_verdict,
        "verdicts": verdicts,
        "subjects": subjects,
        "pairs_by_size": pairs_by_size_by_q,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--question", action="append", default=None,
                   help="question JSON file; may be repeated for multi-question runs. "
                        "Defaults to samples/question_ar.json when omitted.")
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

    qpaths = args.question if args.question else [str(ROOT / "samples" / "question_ar.json")]
    questions = {}
    for qp in qpaths:
        q = load_question(qp)
        if q.question_id in questions:
            raise SystemExit(f"duplicate question_id in --question list: {q.question_id}")
        questions[q.question_id] = q

    evidence = bool(args.gold and args.certify_real_teacher_gold and not args.mock)
    _banner(args, evidence)
    for q in questions.values():
        print(f"question={q.question_id} subject={q.subject} profile={q.profile} "
              f"rubric={q.rubric_version} max={q.max_score}")

    try:
        failures = run_injection(questions, args)
        if args.gold and not args.injection_only:
            run_gold(questions, args)
        elif not args.injection_only:
            print("\nNo --gold supplied: accuracy report skipped. "
                  "Section 5 needs real teacher grades (>=300 test answers per subject).")
    except LLMFatalError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 3
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
