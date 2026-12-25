"""AI rubric message parser (Plan A) with deterministic fallback.

Takes a raw rubric message sent by the admin/teacher and parses it into
structured MCQ, Bool, and Essay question specs matching ``ExamDefinition``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .teachers import (
    BoolQuestionSpec,
    EssayQuestionSpec,
    EssayRubricSpec,
    McqOption,
    McqQuestionSpec,
    QuestionSpec,
)

_OPT_RE = re.compile(r"^\s*([A-Za-z]|[0-9]+)[.)]\s+(.+)$")
_CORRECT_RE = re.compile(
    r"^\s*(?:correct|answer|ans|الاجابة|الإجابة)\s*[:=-]\s*(.+)$",
    re.IGNORECASE,
)
_RUBRIC_RE = re.compile(
    r"^\s*(?:[-*•]|//|\d+[.)]|R\d+[:.)]?)\s*(.+?)(?:\s*[:=-]\s*(\d+(?:\.\d+)?)\s*(?:pts?|points?|marks?|درج(?:ة|ات))?|\s*[\[(]\s*(\d+(?:\.\d+)?)\s*(?:pts?|points?|marks?|درج(?:ة|ات))?\s*[\])])?\s*$",
    re.IGNORECASE,
)
_IF_INCLUDES_RE = re.compile(
    r"^\s*(?:if\s+answer\s+(?:includes?|contains?|mentions?)|//)\s+(.+?)\s*[:=-]\s*(\d+(?:\.\d+)?)\s*(?:pts?|points?|marks?)?\s*$",
    re.IGNORECASE,
)
_BOOL_VALUE_RE = re.compile(r"\b(true|false|yes|no|صح|خطأ)\b", re.IGNORECASE)
_SCORE_RE = re.compile(
    r"(?:score|points?|pts?|marks?)\s*[:=]?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_MAX_CHOICES_RE = re.compile(
    r"(?:choose|select|max(?:_choices)?)\s*(?:up to)?\s*(\d+)",
    re.IGNORECASE,
)
_SPLIT_BLOCK_RE = re.compile(r"\n\s*\n+|(?=^\s*(?:Q\d+|Question\s+\d+|سؤال\s*\d+)\s*[:.)-])", re.IGNORECASE | re.MULTILINE)


_SYSTEM_PROMPT = """Convert the user's exam rubric message into a JSON array of questions.
Return ONLY valid JSON (no markdown fences, no prose).
Each element must be one of:
1) {"type":"mcq","header":"...","options":[{"id":"A","text":"..."}],"allow_multiple":false,"max_choices":1,"correct_option_ids":["A"],"score":1}
   (If allow_multiple is true, max_choices must be between 2 and len(options).)
2) {"type":"bool","header":"...","correct_answer":true,"score":1}
3) {"type":"essay","header":"...","rubrics":[{"id":"R1","question":"Did the student ...?","score":1}]}
For essay questions, rewrite each rubric criterion as a clear yes/no (boolean) question.
"""


def _extract_json_array(text: str) -> list[dict[str, Any]] | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("[")
    end = stripped.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(stripped[start : end + 1])
    except Exception:
        return None
    return parsed if isinstance(parsed, list) else None


def _validate_questions(raw_list: list[dict[str, Any]]) -> list[QuestionSpec]:
    out: list[QuestionSpec] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        qtype = str(item.get("type", "")).lower()
        try:
            if qtype == "mcq":
                out.append(McqQuestionSpec.model_validate(item))
            elif qtype == "bool":
                out.append(BoolQuestionSpec.model_validate(item))
            elif qtype == "essay":
                out.append(EssayQuestionSpec.model_validate(item))
        except Exception:
            continue
    return out


def _parse_block_fallback(block: str) -> QuestionSpec | None:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return None

    header = re.sub(r"^(?:Q\d+|Question\s+\d+|سؤال\s*\d+)\s*[:.)-]\s*", "", lines[0], flags=re.IGNORECASE).strip()
    header = re.sub(r"^(?:\[?(?:MCQ|BOOL|TRUE/FALSE|ESSAY)\]?\s*[:.)-]\s*)", "", header, flags=re.IGNORECASE).strip()
    if not header:
        return None

    score = 1.0
    m_score = _SCORE_RE.search(block)
    if m_score:
        try:
            score = max(0.25, float(m_score.group(1)))
        except ValueError:
            pass

    body = lines[1:]
    options: list[McqOption] = []
    correct_raw: str | None = None
    rubric_lines: list[str] = []

    for ln in body:
        m_cor = _CORRECT_RE.match(ln)
        if m_cor:
            correct_raw = m_cor.group(1).strip()
            continue
        m_opt = _OPT_RE.match(ln)
        if m_opt:
            oid = m_opt.group(1).upper()
            otext = m_opt.group(2).strip()
            options.append(McqOption(id=oid, text=otext))
            continue
        rubric_lines.append(ln)

    # Case 1: MCQ (2+ labeled options)
    if len(options) >= 2:
        option_ids = [o.id for o in options]
        correct_ids: list[str] = []
        if correct_raw:
            tokens = re.split(r"[,;/\s]+", correct_raw.upper())
            correct_ids = [t for t in tokens if t in option_ids]
        if not correct_ids:
            correct_ids = [option_ids[0]]
        allow_multiple = len(correct_ids) > 1
        max_choices = 1
        if allow_multiple:
            m_mc = _MAX_CHOICES_RE.search(block)
            if m_mc:
                max_choices = max(2, min(len(options), int(m_mc.group(1))))
            else:
                max_choices = max(2, len(correct_ids))
        return McqQuestionSpec(
            header=header,
            options=options,
            allow_multiple=allow_multiple,
            max_choices=max_choices,
            correct_option_ids=correct_ids,
            score=score,
        )

    # Case 2: Bool (no options and correct answer is true/false/yes/no/صح/خطأ)
    if correct_raw:
        m_bool = _BOOL_VALUE_RE.search(correct_raw)
        if m_bool and not rubric_lines:
            val = m_bool.group(1).lower() in ("true", "yes", "صح")
            return BoolQuestionSpec(header=header, correct_answer=val, score=score)

    if re.search(r"\b(true\s*/\s*false|bool(?:ean)?|صح\s*/\s*خطأ)\b", block, re.IGNORECASE) and not rubric_lines:
        m_bool = _BOOL_VALUE_RE.search(correct_raw or block)
        val = (m_bool.group(1).lower() in ("true", "yes", "صح")) if m_bool else True
        return BoolQuestionSpec(header=header, correct_answer=val, score=score)

    # Case 3: Essay with boolean rubric criteria (including 'if answer includes A : 1' and '// B : 0.5')
    rubrics: list[EssayRubricSpec] = []
    for idx, ln in enumerate(rubric_lines, start=1):
        m_if = _IF_INCLUDES_RE.match(ln)
        if m_if:
            q_text = m_if.group(1).strip()
            r_score = float(m_if.group(2))
            if q_text:
                rubrics.append(
                    EssayRubricSpec(
                        id=f"R{idx}",
                        question=f"Does the answer include {q_text}?",
                        score=max(0.25, r_score),
                    )
                )
            continue
        m_r = _RUBRIC_RE.match(ln)
        if not m_r:
            continue
        q_text = m_r.group(1).strip()
        raw_score = m_r.group(2) or m_r.group(3)
        r_score = float(raw_score) if raw_score else 1.0
        if q_text and not q_text.lower().startswith("score"):
            if not q_text.endswith("?"):
                q_text = f"Did the student address: {q_text}?"
            rubrics.append(EssayRubricSpec(id=f"R{idx}", question=q_text, score=max(0.25, r_score)))

    if rubrics:
        return EssayQuestionSpec(header=header, rubrics=rubrics)

    # Default single-rubric essay fallback if it looks like a free-response question
    return EssayQuestionSpec(
        header=header,
        rubrics=[EssayRubricSpec(id="R1", question=f"Did the student correctly answer: {header}?", score=score)],
    )


def parse_rubric_message(raw_text: str, *, client: Any = None) -> dict[str, Any]:
    """Parse raw rubric text using the LLM client when available, else fallback parser."""
    text = (raw_text or "").strip()
    if not text:
        return {"source": "empty", "questions": []}

    # Try live LLM first (skip MockClient since it only emits grading IDs)
    if client is not None and type(client).__name__ != "MockClient":
        try:
            reply = client.complete(f"{_SYSTEM_PROMPT}\n\nUSER RUBRIC MESSAGE:\n{text}")
            arr = _extract_json_array(getattr(reply, "text", "") or "")
            if arr:
                validated = _validate_questions(arr)
                if validated:
                    return {
                        "source": f"llm:{getattr(reply, 'model', 'unknown')}",
                        "questions": [q.model_dump(mode="json") for q in validated],
                    }
        except Exception:
            pass

    blocks = [b.strip() for b in _SPLIT_BLOCK_RE.split(text) if b.strip()]
    questions: list[QuestionSpec] = []
    for block in blocks:
        parsed = _parse_block_fallback(block)
        if parsed is not None:
            questions.append(parsed)
    return {
        "source": "fallback_parser",
        "questions": [q.model_dump(mode="json") for q in questions],
    }
