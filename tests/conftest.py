"""Phase 1 test config.

Offline by default: any test NOT marked `live` that opens a network socket fails
loudly. Keeps the mock path honest and prevents accidental spend or real student
data leaving the machine.

The fixtures below build SYNTHETIC plumbing data (rule 6). They are never
accuracy evidence and must never be reported as such.
"""

from __future__ import annotations

import socket

import pytest

from gapi.schema import Grade, Question

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def _no_network(request, monkeypatch):
    if request.node.get_closest_marker("live"):
        return

    real_connect = socket.socket.connect

    def guarded(self, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else address
        if isinstance(host, str) and host in _LOOPBACK:
            return real_connect(self, address, *args, **kwargs)
        raise RuntimeError(
            f"Network is disabled in offline tests (tried {address!r}). "
            "Mark the test @pytest.mark.live to allow it."
        )

    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded)


@pytest.fixture
def question_dict():
    """Factory for a contract-valid Question dict. Override any field."""

    def build(**overrides):
        items = overrides.pop(
            "items",
            [
                {"id": "R1", "text_ar": "البند الأول", "text_en": "First item", "points": 1},
                {"id": "R2", "text_ar": "البند الثاني", "text_en": "Second item", "points": 0.5},
            ],
        )
        calibration = overrides.pop(
            "calibration",
            [
                {
                    "answer": f"synthetic answer {i}",
                    "item_ids": ["R1"] if i % 2 else ["R1", "R2"],
                }
                for i in range(1, 26)
            ],
        )
        data = {
            "exam_id": "SYNTHETIC-EXAM",
            "question_id": "SYNTHETIC-Q1",
            "lang": "ar",
            "text": "سؤال تجريبي للتحقق من العقود فقط",
            "rubric_version": "v1",
            "items": items,
            "calibration": calibration,
            "profile": "text",
            "fold_letters": False,
            "tolerance": 0.5,
        }
        data.update(overrides)
        return data

    return build


@pytest.fixture
def make_question(question_dict):
    """Factory for a validated Question object, default profile `text`."""

    def build(profile="text", fold_letters=False, lang="ar", **overrides):
        return Question.model_validate(
            question_dict(profile=profile, fold_letters=fold_letters, lang=lang, **overrides)
        )

    return build


@pytest.fixture
def make_grade():
    """Factory for a validated Grade. SYNTHETIC, produced by no real model."""

    def build(**overrides):
        data = {
            "submission_id": "S1",
            "item_ids": ["R1"],
            "score": 1.0,
            "max_score": 1.5,
            "reason": "synthetic reason",
            "tier": 1,
            "status": "auto",
            "flags": [],
            "model": "mock",
            "provider": "mock",
            "prompt_version": "p1",
            "rubric_version": "v1",
        }
        data.update(overrides)
        return Grade.model_validate(data)

    return build
