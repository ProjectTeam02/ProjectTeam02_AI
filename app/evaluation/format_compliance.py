# 파일 역할: 튜터 답변이 v3 답변 구성을 따르는지 LLM 없이 세는 형식 준수 지표입니다.
"""Format-compliance metrics for tutor answers (no LLM, ratios only).

입력은 모델 비교 결과 JSONL의 행(dict)이고, 출력은 건수와 비율뿐이다.
답변 원문은 반환하지 않는다. 내용의 정확성이나 교수 품질은 재지 않는다.

보류 판정은 응답 계약 필드인 ``grounding_status``(INSUFFICIENT)로 한다.
보류 문구 문자열은 바뀔 수 있으므로(T3) 문자열로 분기하지 않는다.
형식 지표의 분모는 보류되지 않은 답변이다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

_CITATION = re.compile(r"\[(?:출처|source)\s*:[^\]]*\]", re.IGNORECASE)
_CITATION_LINE = re.compile(
    r"^(?:\s*\[(?:출처|source)\s*:[^\]]*\][\s,]*)+$", re.IGNORECASE
)
# 문장 끝: 마침표·물음표·느낌표(연속 허용) 뒤 공백/끝, 또는 줄바꿈.
_SENTENCE_SPLIT = re.compile(r"(?<=[.?!？])\s+|\n+")
_MARKDOWN_LINE = re.compile(r"^\s*(?:#{1,6}\s|[*+]\s|\d+\.\s|\||```|>\s)")
_MARKDOWN_INLINE = re.compile(r"\*\*[^*]+\*\*|__[^_]+__|`[^`]+`")

MIN_SENTENCES = 4
MAX_SENTENCES = 7
_ANSWER_STATUSES = {"ok", "smoke_ok", "mock", "no_evidence"}

METRIC_NAMES = (
    "citation_on_last_line",
    "single_check_question_before_citation",
    "sentence_count_in_range",
    "no_markdown",
    "no_internal_ids_outside_citation",
)


@dataclass(slots=True)
class AnswerFormat:
    citation_on_last_line: bool
    single_check_question_before_citation: bool
    sentence_count_in_range: bool
    no_markdown: bool
    no_internal_ids_outside_citation: bool
    sentence_count: int


def _lines(answer: str) -> list[str]:
    return [line.strip() for line in answer.strip().splitlines() if line.strip()]


def _body(answer: str) -> str:
    """출처 표기를 뗀 본문."""
    return _CITATION.sub("", answer).strip()


def sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text) if part.strip()]


def analyze_answer(answer: str, internal_ids: Iterable[str] = ()) -> AnswerFormat:
    lines = _lines(answer)
    citation_last = bool(lines) and bool(_CITATION_LINE.match(lines[-1]))
    # 출처 표기가 마지막 줄에만 있어야 한다.
    citation_elsewhere = any(_CITATION.search(line) for line in lines[:-1])

    body = _body(answer)
    body_sentences = sentences(body)
    questions = [item for item in body_sentences if item.endswith(("?", "？"))]
    single_question = (
        len(questions) == 1
        and bool(body_sentences)
        and body_sentences[-1].endswith(("?", "？"))
    )

    markdown = any(_MARKDOWN_LINE.match(line) for line in lines) or bool(
        _MARKDOWN_INLINE.search(body)
    )

    body_folded = body.casefold()
    leaked = any(
        identifier.strip() and identifier.strip().casefold() in body_folded
        for identifier in internal_ids
    )
    return AnswerFormat(
        citation_on_last_line=citation_last and not citation_elsewhere,
        single_check_question_before_citation=single_question,
        sentence_count_in_range=MIN_SENTENCES <= len(body_sentences) <= MAX_SENTENCES,
        no_markdown=not markdown,
        no_internal_ids_outside_citation=not leaked,
        sentence_count=len(body_sentences),
    )


def case_internal_ids(case: Mapping[str, Any]) -> list[str]:
    """사례에서 학습자에게 보이면 안 되는 내부 식별자를 모은다."""
    keys = (
        "conceptCode",
        "concept_code",
        "stageId",
        "stage_id",
        "conceptId",
        "concept_id",
        "learning_concept",
        "learningConcept",
    )
    values: list[str] = []
    for key in keys:
        value = case.get(key)
        if isinstance(value, str) and value.strip():
            values.append(value.strip())
    for key in ("conceptCodes", "concept_codes"):
        for value in case.get(key) or []:
            if isinstance(value, str) and value.strip():
                values.append(value.strip())
    # 개념 코드 형태(대문자·숫자·밑줄)만 남긴다. 한글 개념명은 내부 ID가 아니다.
    return [value for value in dict.fromkeys(values) if not re.search("[가-힣]", value)]


def summarize(
    rows: Iterable[Mapping[str, Any]],
    cases_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """결과 행 묶음의 형식 준수 비율. 답변 원문은 포함하지 않는다."""
    cases_by_id = cases_by_id or {}
    total = errors = held = 0
    counts = dict.fromkeys(METRIC_NAMES, 0)
    all_passed = 0
    sentence_counts: list[int] = []
    for row in rows:
        total += 1
        if row.get("status") not in _ANSWER_STATUSES or not row.get("answer"):
            errors += 1
            continue
        if str(row.get("grounding_status", "")).upper() != "GROUNDED":
            held += 1
            continue
        case = cases_by_id.get(str(row.get("case_id")), {})
        result = analyze_answer(str(row["answer"]), case_internal_ids(case))
        sentence_counts.append(result.sentence_count)
        passed = [bool(getattr(result, name)) for name in METRIC_NAMES]
        for name, ok in zip(METRIC_NAMES, passed):
            counts[name] += int(ok)
        all_passed += int(all(passed))
    answered = total - errors
    delivered = answered - held
    return {
        "row_count": total,
        "error_count": errors,
        "answered_count": answered,
        "hold_count": held,
        "hold_rate": round(held / answered, 4) if answered else None,
        "delivered_count": delivered,
        "format": {
            name: (round(counts[name] / delivered, 4) if delivered else None)
            for name in METRIC_NAMES
        },
        "all_format_checks_rate": (
            round(all_passed / delivered, 4) if delivered else None
        ),
        "median_sentence_count": (
            sorted(sentence_counts)[len(sentence_counts) // 2]
            if sentence_counts
            else None
        ),
    }
