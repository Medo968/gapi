"""End-to-end live smoke test: real Postgres + real Google AI Studio (Gemma 4).

Usage (PowerShell):
    $pw = [uri]::EscapeDataString((Read-Host "Postgres password"))
    $env:GAPI_STORE_PATH = "postgresql://postgres:$pw@127.0.0.1:5432/gapisp"
    $env:GAPI_SECRET_KEY = "replace-with-a-long-random-secret"
    $env:GOOGLE_AI_STUDIO_API_KEY = "YOUR_GOOGLE_AI_STUDIO_KEY"
    .\.venv\Scripts\python.exe scripts/smoke_e2e.py
"""

from __future__ import annotations

import json
import os
import sys
import uuid

from gapi.config import Settings
from gapi.crypto import encrypt_secret
from gapi.schema import Submission
from gapi.store import open_store
from gapi.teachers import (
    BoolQuestionSpec,
    EssayQuestionSpec,
    EssayRubricSpec,
    ExamDefinition,
    McqOption,
    McqQuestionSpec,
    save_exam_definition,
    sync_exam_to_questions,
)
from gapi.tenants import namespaced
from gapi.worker import run_once


def main() -> int:
    store_path = os.environ.get("GAPI_STORE_PATH", "")
    google_key = os.environ.get("GOOGLE_AI_STUDIO_API_KEY", "")
    if not store_path.startswith(("postgresql://", "postgres://")):
        print("ERROR: Set GAPI_STORE_PATH to your postgresql:// URL first.", file=sys.stderr)
        return 2
    if not google_key:
        print("ERROR: Set GOOGLE_AI_STUDIO_API_KEY first.", file=sys.stderr)
        return 2

    run_tag = uuid.uuid4().hex[:6]
    tenant_id = f"smoke_{run_tag}"
    exam_id = f"exam_{run_tag}"
    student_id = f"student_{run_tag}"

    store = open_store(store_path)
    try:
        # 1. Tenant + webhook
        store.create_tenant(
            tenant_id=tenant_id,
            name=f"Smoke Teacher {run_tag}",
            key_id=f"key_{tenant_id}",
            secret=uuid.uuid4().hex + uuid.uuid4().hex,
        )
        store.set_tenant_webhook(tenant_id, "https://example.invalid/webhook")

        # 2. Save encrypted Google AI Studio key + provider/model in system_state
        store.set_system_state("default_provider", "google_ai_studio")
        store.set_system_state("default_model", os.environ.get("GAPI_MODEL", "gemma-4-26b-a4b-it"))
        store.set_system_state("google_ai_studio_api_key", encrypt_secret(google_key))

        # 3. Create structured exam (1 MCQ + 1 Bool + 1 Essay) & sync to store
        exam = ExamDefinition(
            exam_id=exam_id,
            title=f"Live Smoke Exam {run_tag}",
            tenant_id=tenant_id,
            teacher_id=None,
            created_by_role="admin",
            questions=[
                McqQuestionSpec(
                    header="What is the capital of Egypt?",
                    options=[
                        McqOption(id="A", text="Cairo"),
                        McqOption(id="B", text="Alexandria"),
                    ],
                    allow_multiple=False,
                    max_choices=1,
                    correct_option_ids=["A"],
                    score=2.0,
                ),
                BoolQuestionSpec(
                    header="The Nile flows north.",
                    correct_answer=True,
                    score=1.0,
                ),
                EssayQuestionSpec(
                    header="Explain why ice floats on liquid water.",
                    rubrics=[
                        EssayRubricSpec(
                            id="R1",
                            question="States that ice is less dense than liquid water",
                            score=1.0,
                        ),
                        EssayRubricSpec(
                            id="R2",
                            question="Mentions hydrogen bonding or crystal structure expanding on freezing",
                            score=1.0,
                        ),
                    ],
                ),
            ],
        )
        save_exam_definition(store, exam)
        qids = sync_exam_to_questions(store, exam)
        print(f"Synced questions for {tenant_id}/{exam_id}: {qids}")

        # 4. Submit all 3 answers for one student
        subs = [
            (qids[0], "A"),
            (qids[1], "true"),
            (qids[2], "Ice is less dense than liquid water because hydrogen bonding makes it expand when freezing."),
        ]
        for idx, (qid, ans) in enumerate(subs, start=1):
            sid = namespaced(tenant_id, f"sub_{run_tag}_{idx}")
            store.enqueue_checked(
                Submission(submission_id=sid, student_id=student_id, question_id=qid, answer=ans),
                tenant_id=tenant_id,
                content_hash=None,
            )

        # 5. Run one real worker pass (reads encrypted key from system_state!)
        settings = Settings.from_env({
            "GAPI_PROVIDER": "google_ai_studio",
            "GAPI_MODEL": os.environ.get("GAPI_MODEL", "gemma-4-26b-a4b-it"),
            "GAPI_STORE_PATH": store_path,
        })
        questions = {q.question_id: q for q in store.list_questions(tenant_id=tenant_id, exam_id=exam_id)}
        stats = run_once(
            store,
            questions,
            lambda _q: (_ for _ in ()).throw(RuntimeError("fallback client should not be used")),
            model=settings.model,
            provider=settings.provider,
            settings=settings,
        )
        print(f"\nWorker stats: {stats}")

        # 6. Print grades
        print("\n=== Grades ===")
        for idx, (qid, _ans) in enumerate(subs, start=1):
            sid = namespaced(tenant_id, f"sub_{run_tag}_{idx}")
            g = store.get_grade(sid)
            if g is None:
                print(f"  {qid}: MISSING GRADE")
            else:
                print(
                    f"  {qid}: {g.score}/{g.max_score} | provider={g.provider} | "
                    f"tier={g.tier} | status={g.status} | flags={g.flags} | reason={g.reason}"
                )

        # 7. Print token breakdown
        print("\n=== Token Breakdown (Essay only; MCQ/Bool = 0 tokens) ===")
        print(json.dumps(store.get_exam_token_breakdown(tenant_id, exam_id), indent=2))

        # 8. Print student_exam_completed webhook
        print("\n=== Webhook Outbox ===")
        events = store.webhook_due("2099-01-01T00:00:00+00:00", limit=50)
        matched = [
            json.loads(e["payload"])
            for e in events
            if e["tenant_id"] == tenant_id and '"student_exam_completed"' in e["payload"]
        ]
        if matched:
            print(json.dumps(matched[0], indent=2))
        else:
            print("  No student_exam_completed webhook found!")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
