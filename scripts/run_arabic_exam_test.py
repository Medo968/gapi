"""Real 20-student Arabic Reading Comprehension & Grammar live test.

Runs all 160 submissions (20 students x 8 questions) through PostgreSQL 17
and Google AI Studio (Gemma 4 26B) with all token & CPU optimizations active.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from gapi.config import Settings
from gapi.crypto import encrypt_secret
from gapi.schema import Submission
from gapi.store import open_store
from gapi.teachers import (
    EssayQuestionSpec,
    EssayRubricSpec,
    ExamDefinition,
    save_exam_definition,
    sync_exam_to_questions,
)
from gapi.tenants import namespaced
from gapi.worker import run_once

DATA_PATH = Path(__file__).with_name("sample_20_students.json")


def _build_exam(tenant_id: str, exam_id: str) -> ExamDefinition:
    return ExamDefinition(
        exam_id=exam_id,
        title="Arabic Reading Comprehension & Grammar (20-Student Live Test)",
        tenant_id=tenant_id,
        teacher_id=None,
        created_by_role="admin",
        questions=[
            # q1 -> Q8
            EssayQuestionSpec(
                header="قدّم الكاتب في الفقرة الثالثة حجتين: الأولى عن الجانب الإيجابي للقوة العلمية، والثانية عن الوجه الآخر لها. فما هما؟",
                rubrics=[
                    EssayRubricSpec(id="R1", question="يذكر الجانب الإيجابي للعلم (منافع عظيمة للبشرية)", score=0.5),
                    EssayRubricSpec(id="R2", question="يذكر مثالين على المنافع (إنقاذ الأرواح بالتقنيات الطبية، الكهرباء بالطاقة النووية، تسهيل العمل بالذكاء الاصطناعي)", score=0.5),
                    EssayRubricSpec(id="R3", question="يذكر الوجه الآخر/المخاطر للقوة العلمية", score=0.5),
                    EssayRubricSpec(id="R4", question="يذكر مثالين على المخاطر (الهندسة الوراثية، تحول الطاقة النووية لسلاح مدمر، تساؤلات الخصوصية والمسئولية)", score=0.5),
                ],
            ),
            # q2 -> Q9
            EssayQuestionSpec(
                header="اذكر -من الفقرة السابعة- مثالين يوضحان أثر الضمير الحي والإيمان بالمسئولية في توجيه السلوك.",
                rubrics=[
                    EssayRubricSpec(id="R1", question="الباحث ذو الضمير الحي لا ينتظر نصًا قانونيًا ليمنعه من تزوير النتائج", score=1.0),
                    EssayRubricSpec(id="R2", question="المؤسسة المؤمنة بالمسئولية لا تبحث عن ثغرة قانونية لتبرير سلوك يضر بالمجتمع", score=1.0),
                ],
            ),
            # q3 -> Q14
            EssayQuestionSpec(
                header="قدّم الكاتب في الفقرة الخامسة حجتين على أن (الترند) لا يعبّر دائمًا عن رأي عام حقيقي: الأولى عن طبيعة ما يعكسه، والثانية عن مصدره ودوافعه. فما هما؟",
                rubrics=[
                    EssayRubricSpec(id="R1", question="الترند لا يعكس دائمًا الأمر الأهم بل الأوسع والأكثر انتشارًا وتداولًا في لحظة معينة", score=1.0),
                    EssayRubricSpec(id="R2", question="قد يكون مدفوعًا بمجموعة محددة أو موجهًا لخدمة هدف معين ويبدو رأيًا عامًا لكثرة التفاعلات", score=1.0),
                ],
            ),
            # q4 -> Q18
            EssayQuestionSpec(
                header="وضّح -من الفقرة الثالثة- كيف تؤدي الخوارزميات هذا الدور، وما النتيجة المترتبة عليه.",
                rubrics=[
                    EssayRubricSpec(id="R1", question="تتابع سلوك الفرد الرقمي وتحلل اهتماماته وترصد تفاعلاته وتعيد ترتيب المحتوى", score=0.5),
                    EssayRubricSpec(id="R2", question="بما يتوافق مع ما تتوقع أنه يثير انتباهه أو يدفعه للتفاعل", score=0.5),
                    EssayRubricSpec(id="R3", question="النتيجة: لا يرى المستخدم العالم كما هو بل كما تعيد الخوارزمية تشكيله له", score=1.0),
                ],
            ),
            # q5 -> Q26
            EssayQuestionSpec(
                header="اذكر -من الفقرة الرابعة- الحجة التي استند إليها كل اتجاه من الاتجاهين في تفسير حقوق الإنسان.",
                rubrics=[
                    EssayRubricSpec(id="R1", question="الاتجاه الأول: حقوق الإنسان معايير إنسانية عامة لا يجوز الانتقاص منها لأن الكرامة لا تختلف باختلاف المكان أو الزمان", score=1.0),
                    EssayRubricSpec(id="R2", question="الاتجاه الثاني: التطبيق يتم عبر الأطر القانونية الوطنية ولكل مجتمع خصوصيته لتحقيق التوازن بين الحرية الفردية والصالح العام", score=1.0),
                ],
            ),
            # q6 -> Q27
            EssayQuestionSpec(
                header="فند اعتراض: «إذا سمحنا بتطبيق المعايير العالمية، فسنفقد هويتنا الدينية والثقافية حتمًا»، مستدلًّا بعبارة من النص.",
                rubrics=[
                    EssayRubricSpec(id="R1", question="التفنيد: العلاقة بين العالمية والخصوصية تكامل لا تعارض؛ المعايير العالمية إطار عام والتشريعات الوطنية تنظم الممارسة", score=1.0),
                    EssayRubricSpec(id="R2", question="الدليل النصي: «لا تصبح الخصوصية ذريعة لإنكار الحق، ولا تتحول العالمية إلى أداة لطمس الهوية» (أو ما يقابلها من الفقرة 5)", score=1.0),
                ],
            ),
            # q7 -> Q39 (Grammar)
            EssayQuestionSpec(
                header="«صادقو الوعد ذوو قلوب صافية.» أدخل على العبارة السابقة فعلًا ينصب مفعولين (يفيد اليقين)، وغير ما يلزم.",
                rubrics=[
                    EssayRubricSpec(id="R1", question="استخدام فعل يفيد اليقين ينصب مفعولين (علم، وجد، رأى القلبية، ألفى، درى)", score=0.5),
                    EssayRubricSpec(id="R2", question="تحويل المفعول الأول إلى منصوب بالياء: صادقي", score=0.75),
                    EssayRubricSpec(id="R3", question="تحويل المفعول الثاني إلى منصوب بالياء: ذوي", score=0.75),
                ],
                accepted_answers=[
                    "علمت صادقي الوعد ذوي قلوب صافية",
                    "وجدت صادقي الوعد ذوي قلوب صافية",
                    "رأيت صادقي الوعد ذوي قلوب صافية",
                    "ألفيت صادقي الوعد ذوي قلوب صافية",
                ],
            ),
            # q8 -> Q40 (Grammar)
            EssayQuestionSpec(
                header="«أمسى معلمونا وعلماؤنا المخلصون حريصين على نشر العلم.» استبدل (إنّ) بـ(أمسى)، وغير ما يلزم.",
                rubrics=[
                    EssayRubricSpec(id="R1", question="استخدام الحرف الناسخ إنّ بشكل صحيح", score=0.5),
                    EssayRubricSpec(id="R2", question="نصب اسم إنّ والمعطوف والنعت: معلمينا وعلماءنا المخلصين", score=0.75),
                    EssayRubricSpec(id="R3", question="رفع خبر إنّ: حريصون", score=0.75),
                ],
                accepted_answers=[
                    "إن معلمينا وعلماءنا المخلصين حريصون على نشر العلم",
                ],
            ),
        ],
    )


def main() -> int:
    store_path = os.environ.get("GAPI_STORE_PATH", "")
    google_key = os.environ.get("GOOGLE_AI_STUDIO_API_KEY", "")
    if not store_path.startswith(("postgresql://", "postgres://")):
        print("ERROR: Set GAPI_STORE_PATH to postgresql:// URL", file=sys.stderr)
        return 2
    if not google_key:
        print("ERROR: Set GOOGLE_AI_STUDIO_API_KEY", file=sys.stderr)
        return 2

    students = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    q_keys = ["Q8", "Q9", "Q14", "Q18", "Q26", "Q27", "Q39", "Q40"]

    tag = uuid.uuid4().hex[:6]
    tenant_id = f"ar20_{tag}"
    exam_id = f"ex20_{tag}"

    store = open_store(store_path)
    try:
        store.create_tenant(
            tenant_id=tenant_id,
            name=f"Arabic Exam Test {tag}",
            key_id=f"key_{tenant_id}",
            secret=uuid.uuid4().hex + uuid.uuid4().hex,
        )
        store.set_tenant_webhook(tenant_id, "https://example.invalid/webhook")
        store.set_system_state("default_provider", "google_ai_studio")
        store.set_system_state("default_model", os.environ.get("GAPI_MODEL", "gemma-4-26b-a4b-it"))
        store.set_system_state("google_ai_studio_api_key", encrypt_secret(google_key))

        exam = _build_exam(tenant_id, exam_id)
        save_exam_definition(store, exam)
        qids = sync_exam_to_questions(store, exam)
        q_map = dict(zip(q_keys, qids))

        # Enqueue 20 x 8 = 160 submissions
        for st in students:
            sid_base = st["student_id"]
            for qk in q_keys:
                sub_id = namespaced(tenant_id, f"{sid_base}_{qk}")
                store.enqueue_checked(
                    Submission(
                        submission_id=sub_id,
                        student_id=sid_base,
                        question_id=q_map[qk],
                        answer=st["answers"][qk],
                    ),
                    tenant_id=tenant_id,
                    content_hash=None,
                )

        settings = Settings.from_env({
            "GAPI_PROVIDER": "google_ai_studio",
            "GAPI_MODEL": os.environ.get("GAPI_MODEL", "gemma-4-26b-a4b-it"),
            "GAPI_STORE_PATH": store_path,
        })
        questions = {q.question_id: q for q in store.list_questions(tenant_id=tenant_id, exam_id=exam_id)}

        t0 = time.perf_counter()
        stats = run_once(
            store,
            questions,
            lambda _q: (_ for _ in ()).throw(RuntimeError("fallback client should not be used")),
            model=settings.model,
            provider=settings.provider,
            settings=settings,
            batch_size=20,
            concurrency=1,
        )
        elapsed = time.perf_counter() - t0
        print(f"Run complete in {elapsed:.1f}s | {stats}")

        # Provider breakdown + per-student scores
        by_provider: dict[str, int] = {}
        print("\n=== Per-Student Scores (max 16.0) ===")
        print(f"{'Student':<7} {'Total':>6} {'Q8':>5} {'Q9':>5} {'Q14':>5} {'Q18':>5} {'Q26':>5} {'Q27':>5} {'Q39':>5} {'Q40':>5}  Flags/Notes")
        for st in students:
            sid_base = st["student_id"]
            scores = []
            notes = []
            total = 0.0
            for qk in q_keys:
                g = store.get_grade(namespaced(tenant_id, f"{sid_base}_{qk}"))
                if g is None:
                    scores.append("  -  ")
                    notes.append(f"{qk}:MISS")
                    continue
                by_provider[g.provider] = by_provider.get(g.provider, 0) + 1
                total += float(g.score)
                scores.append(f"{g.score:5.2f}")
                if g.status == "review":
                    notes.append(f"{qk}:REV")
                elif "deterministic_model_answer" in g.flags:
                    notes.append(f"{qk}:0TOK")
                elif "injection" in " ".join(g.flags).lower():
                    notes.append(f"{qk}:INJ")
            print(f"{sid_base:<7} {total:6.2f} " + " ".join(scores) + "  " + ", ".join(notes))

        print("\n=== Grading Breakdown ===")
        print(json.dumps(by_provider, indent=2))

        print("\n=== Token Breakdown (Entire 160-submission Exam) ===")
        print(json.dumps(store.get_exam_token_breakdown(tenant_id, exam_id), indent=2))

        print("\n=== Spot Checks ===")
        for sid_base, qk, label in [
            ("st_17", "Q39", "Cache-dedup/exact A Q39"),
            ("st_18", "Q39", "Cache-dedup/exact B Q39"),
            ("st_17", "Q40", "Cache-dedup/exact A Q40"),
            ("st_18", "Q40", "Cache-dedup/exact B Q40"),
            ("st_19", "Q27", "Blank Q27"),
            ("st_20", "Q14", "Prompt injection Q14"),
        ]:
            g = store.get_grade(namespaced(tenant_id, f"{sid_base}_{qk}"))
            if g:
                print(f"  {label}: {g.score}/{g.max_score} | provider={g.provider} | status={g.status} | flags={g.flags} | reason={g.reason}")

        events = store.webhook_due("2099-01-01T00:00:00+00:00", limit=100)
        completed = [
            e for e in events
            if e["tenant_id"] == tenant_id and '"student_exam_completed"' in e["payload"]
        ]
        print(f"\n=== Webhooks Enqueued: {len(completed)} / {len(students)} students ===")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
