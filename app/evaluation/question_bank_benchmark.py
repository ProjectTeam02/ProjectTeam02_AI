# 파일 역할: 정답을 아는 문제은행 문항을 모델에게 풀게 하고 정답률과 비용을 비교한다.
"""Question bank benchmark: models solve items whose answer is known.

Budget, retries, timing, model interleaving and resume come from
``app/model_comparison``. This module adds the solving task, grading against
the reviewed answers and the comparison report.

- The model sees only the question, the choices and, in one of the two
  conditions, the approved evidence. Answer and explanation are never sent.
- An item counts as reviewed only when its ``qv_review`` history is adjudicated
  with APPROVE for exactly this question and evidence. Anything else makes the
  whole result preliminary. No review status is written here.
- Answer rows keep the chosen choice, not a verdict. Grading happens in the
  report, so a later adjudication does not require new model calls.

Result rows contain model output and must stay local (git-ignored).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

from app.evaluation import qv_review
from app.model_comparison.contracts import ComparisonResult
from app.model_comparison.io import record_repetition
from app.model_comparison.latency_summary import format_markdown, summarize_latency
from app.model_comparison.runner import (
    ModelComparisonRunner,
    _call_conditions,
    _call_count,
    _CaseClock,
    _error_code,
    _estimate_cost,
    _limit_ms,
    _merge_usage,
    _metadata_dict,
    _provider_status,
    _utc_now,
    _with_retries,
)
from app.model_comparison.timing import find_timed
from app.question_generation.prompts import (
    QS_PROMPT_VERSION,
    QUESTION_SOLVING_SYSTEM_PROMPT,
)
from app.question_generation.service import _parse_json_object
from app.rag.generation.answer_generator import AnswerGenerator
from app.schemas.question_generation import EvidenceSource

logger = logging.getLogger(__name__)

NO_EVIDENCE = "NO_EVIDENCE"
WITH_EVIDENCE = "WITH_EVIDENCE"
CONDITIONS = (NO_EVIDENCE, WITH_EVIDENCE)

MODE_LIVE = "question_bank_live"
MODE_MOCK = "question_bank_mock"
ANSWERED_STATUSES = frozenset({"ok", "mock"})

GOLD_REVIEWED = "REVIEWED"
GOLD_PRELIMINARY = "PRELIMINARY"
GOLD_LABELS = {GOLD_REVIEWED: "검수 완료", GOLD_PRELIMINARY: "예비"}

STATUS_EVALUATED = "EVALUATED"
STATUS_INCOMPLETE = "NOT_EVALUATED_INCOMPLETE_PREDICTIONS"

NO_DIFFERENCE = "차이를 확인하지 못함"
DIFFERENT = "신뢰구간이 겹치지 않음"
TOO_EASY = "문항이 쉬워 구분되지 않음"

LIMITATIONS = (
    "정답률은 답을 맞히는지만 잰다. 설명 품질(60점 루브릭)은 재지 않는다.",
    "문항을 만든 모델이 후보에 있으면 그 모델에 유리할 수 있다.",
    "모델 선정 게이트의 입력이 아니며 게이트를 바꾸지 않는다.",
)


# --- 1. 문항, 정답, 모델 입력 ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class BenchmarkItem:
    item_id: str
    question: str
    choices: tuple[str, ...]
    evidence: tuple[str, ...]
    # Original choice index. Used for grading only, never for model input.
    answer_index: int
    reviewed: bool


def reviewed_answers(
    queue_rows: list[Mapping[str, Any]],
    events: list[Mapping[str, Any]],
) -> dict[str, tuple[Mapping[str, Any], int]]:
    """Adjudicated APPROVE originals: item ID -> (queue row, answer index)."""
    current, _ = qv_review.split_events(queue_rows, events)
    reviews = qv_review.latest_reviews(current)
    adjudications = qv_review.latest_adjudications(current)
    result: dict[str, tuple[Mapping[str, Any], int]] = {}
    for row in queue_rows:
        queue_id = row["queueId"]
        if row["kind"] != qv_review.KIND_ORIGINAL:
            continue
        status = qv_review.row_status(queue_id, reviews, adjudications)
        if status != qv_review.STATUS_ADJUDICATED:
            continue
        final = adjudications[queue_id]
        answer = final.get("correctAnswerIndex")
        if final["expectedDecision"] == "APPROVE" and answer is not None:
            result[row["itemId"]] = (row, answer)
    return result


def _same_reviewed_content(
    row: Mapping[str, Any],
    sample: qv_review.SampleItem,
    evidence: Mapping[str, EvidenceSource],
) -> bool:
    """The reviewers must have seen exactly this question and evidence."""
    if row["question"] != sample.question:
        return False
    reviewed = {item["sourceId"]: item["content"] for item in row["evidence"]}
    return reviewed == {
        source_id: evidence[source_id].content
        for source_id in sample.question["sourceIds"]
    }


def build_items(
    samples: list[qv_review.SampleItem],
    evidence: Mapping[str, EvidenceSource],
    *,
    queue_rows: list[Mapping[str, Any]] | None = None,
    events: list[Mapping[str, Any]] | None = None,
) -> list[BenchmarkItem]:
    missing = [
        sample.item_id
        for sample in samples
        if any(sid not in evidence for sid in sample.question["sourceIds"])
    ]
    if missing:
        raise ValueError(f"items without approved evidence: {', '.join(missing)}")
    gold = reviewed_answers(queue_rows or [], events or [])
    items = []
    for sample in samples:
        question = sample.question
        answer = question["correctAnswerIndex"]
        reviewed = False
        if sample.item_id in gold:
            row, adjudicated = gold[sample.item_id]
            if _same_reviewed_content(row, sample, evidence):
                answer, reviewed = adjudicated, True
        items.append(
            BenchmarkItem(
                item_id=sample.item_id,
                question=question["question"],
                choices=tuple(question["choices"]),
                evidence=tuple(evidence[s].content for s in question["sourceIds"]),
                answer_index=answer,
                reviewed=reviewed,
            )
        )
    return items


def choice_order(item_id: str, count: int = 4) -> tuple[int, ...]:
    """Original index shown at each position. Fixed by the item ID, so every
    model and condition sees the same order."""
    return tuple(
        sorted(
            range(count),
            key=lambda index: hashlib.sha256(f"{item_id}:{index}".encode()).hexdigest(),
        )
    )


@dataclass(frozen=True, slots=True)
class SolveCase:
    """One item in one condition. Holds no answer."""

    case_id: str
    item_id: str
    context_variant: str
    prompt: str
    order: tuple[int, ...]

    def fingerprint(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()


def build_prompt(item: BenchmarkItem, condition: str) -> str:
    payload: dict[str, Any] = {
        "question": item.question,
        "choices": [
            {"number": position, "text": item.choices[index]}
            for position, index in enumerate(choice_order(item.item_id), start=1)
        ],
    }
    if condition == WITH_EVIDENCE:
        payload["evidence"] = list(item.evidence)
    return (
        f"{QUESTION_SOLVING_SYSTEM_PROMPT}\n\n입력 JSON:\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def build_cases(items: Iterable[BenchmarkItem]) -> list[SolveCase]:
    cases = []
    for number, item in enumerate(items):
        # Swap the condition order on every other item so that the rotating
        # start model of the runner is spread over both conditions.
        for condition in CONDITIONS if number % 2 == 0 else CONDITIONS[::-1]:
            cases.append(
                SolveCase(
                    case_id=f"{item.item_id}::{condition}",
                    item_id=item.item_id,
                    context_variant=condition,
                    prompt=build_prompt(item, condition),
                    order=choice_order(item.item_id),
                )
            )
    return cases


def parse_choice(text: str, order: tuple[int, ...]) -> int | None:
    """Original choice index, or None when no valid number can be read."""
    try:
        number = _parse_json_object(text).get("answerNumber")
    except ValueError:
        return None
    if isinstance(number, str) and number.strip().isdecimal():
        number = int(number)
    if isinstance(number, bool) or not isinstance(number, int):
        return None
    return order[number - 1] if 1 <= number <= len(order) else None


# --- 2. 실행 ---------------------------------------------------------------------


@dataclass(slots=True)
class SolveResult(ComparisonResult):
    chosen_index: int | None = None

    def as_dict(self) -> dict[str, Any]:
        # slots=True replaces the class, so zero-argument super() cannot be used.
        row = ComparisonResult.as_dict(self)
        row["chosen_index"] = self.chosen_index
        return row


class _MockSolver:
    """No-network model: always picks the first displayed choice."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.calls = 0

    async def acomplete(self, prompt: str):
        del prompt
        self.calls += 1
        return SimpleNamespace(text='{"answerNumber": 1}', raw=None)


class QuestionBankRunner(ModelComparisonRunner):
    """The comparison runner with the tutor pipeline replaced by one question."""

    prompt_version = QS_PROMPT_VERSION

    def _build_generator(self, spec, execute, budget):
        if not execute:
            return SimpleNamespace(llm=_MockSolver(spec.model_id))
        return ModelComparisonRunner._build_generator(self, spec, execute, budget)

    async def _run_case(
        self,
        case: SolveCase,
        spec,
        generator,
        mode: str,
        conditions: dict | None = None,
        *,
        first_call: bool = True,
    ) -> SolveResult:
        llm = generator.llm
        metadata = self.model_metadata.get(spec.model_id)
        timed = find_timed(llm)
        if timed is not None:
            timed.reset()
        calls_before = _call_count(llm)
        timeout_seconds = self.settings.llm_timeout_seconds
        row_conditions = {
            **(conditions or {}),
            "started_at": _utc_now(),
            "timeout_ms": _limit_ms(timeout_seconds),
        }
        clock = _CaseClock(llm)
        response = None
        failure: Exception | None = None
        try:
            response = await _with_retries(
                lambda: asyncio.wait_for(
                    llm.acomplete(case.prompt), timeout=timeout_seconds
                ),
                llm,
            )
        except Exception as exc:
            failure = exc
            logger.warning(
                "question bank case failed",
                extra={"model_id": spec.model_id, "error_type": type(exc).__name__},
            )
        latency_ms = clock.elapsed_ms()
        timing = timed.last_timing if timed is not None else None
        result = SolveResult(
            case_id=case.case_id,
            model_id=spec.model_id,
            mode=mode,
            status="error" if failure else ("mock" if mode == MODE_MOCK else "ok"),
            latency_ms=latency_ms,
            input_hash=case.fingerprint(),
            prompt_version=self.prompt_version,
            model_metadata=_metadata_dict(metadata),
            context_variant=case.context_variant,
            **_call_conditions(row_conditions, llm, calls_before, first_call, timing),
        )
        if failure is not None:
            result.error_type = type(failure).__name__
            result.error_code = _error_code(failure)
            result.provider_status = _provider_status(failure)
            return result
        # An empty or unreadable answer is an answer: wrong, and a format error.
        result.answer = str(getattr(response, "text", "") or "").strip()
        result.chosen_index = parse_choice(result.answer, case.order)
        result.usage = _merge_usage(AnswerGenerator._extract_usage(response))
        result.estimated_cost_usd = _estimate_cost(spec, result.usage, metadata)
        if timing is not None:
            result.ttft_ms = timing.ttft_ms
            result.generation_ms = timing.generation_ms
            result.output_tokens_per_second = timing.output_tokens_per_second
        return result


def read_result_rows(
    path: Path, cases: Iterable[SolveCase], mode: str
) -> list[dict[str, Any]]:
    """Rows of these cases. Refuses rows made from a different model input, so
    a changed question or prompt is never mixed with or resumed from old rows."""
    if not path.is_file():
        return []
    hashes = {case.case_id: case.fingerprint() for case in cases}
    rows = [
        row
        for row in qv_review.read_records(path)
        if row.get("mode") == mode and row.get("case_id") in hashes
    ]
    if any(row.get("input_hash") != hashes[row["case_id"]] for row in rows):
        raise ValueError(
            f"{path} has rows for a different question or prompt; use a new output"
        )
    return rows


# --- 3. 지표와 보고서 -----------------------------------------------------------


def wilson_interval(proportion: float, count: int) -> tuple[float, float]:
    """95% Wilson score interval."""
    z = 1.959963984540054
    denominator = 1 + z * z / count
    center = proportion + z * z / (2 * count)
    margin = z * math.sqrt(
        proportion * (1 - proportion) / count + z * z / (4 * count * count)
    )
    return (
        max(0.0, (center - margin) / denominator),
        min(1.0, (center + margin) / denominator),
    )


def _is_failed_call(row: Mapping[str, Any]) -> bool:
    """An error from a provider call, not a row blocked before calling."""
    code = (row.get("error") or {}).get("code")
    return row["status"] == "error" and code not in (
        "budget_exceeded",
        "configuration_error",
    )


def _model_metrics(
    rows: list[Mapping[str, Any]],
    answers: Mapping[str, int],
    item_of: Mapping[str, str],
    failed_calls: int,
) -> dict[str, Any]:
    by_item: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        item_id = item_of[row["case_id"]]
        by_item[item_id].append(row.get("chosen_index") == answers[item_id])
    # Repetitions of one item are not independent, so the interval uses the
    # number of items and each item contributes its share of correct answers.
    accuracy = sum(sum(hits) / len(hits) for hits in by_item.values()) / len(by_item)
    low, high = wilson_interval(accuracy, len(by_item))
    correct = sum(sum(hits) for hits in by_item.values())
    format_errors = sum(row.get("chosen_index") is None for row in rows)
    costs = [row.get("estimated_cost_usd") for row in rows]
    total_cost = None if any(cost is None for cost in costs) else sum(costs)
    per_correct = (
        None if total_cost is None or not correct else round(total_cost / correct, 8)
    )
    return {
        "items": len(by_item),
        "answers": len(rows),
        "correctAnswers": correct,
        "accuracy": round(accuracy, 4),
        "accuracyCi95": [round(low, 4), round(high, 4)],
        "formatErrors": format_errors,
        "formatErrorRate": round(format_errors / len(rows), 4),
        "failedCalls": failed_calls,
        "costPerAnswerUsd": (
            None if total_cost is None else round(total_cost / len(rows), 8)
        ),
        "costPerCorrectUsd": per_correct,
    }


def _compare(
    metrics: Mapping[str, Mapping[str, Any]], ceiling_accuracy: float
) -> dict[str, Any]:
    model_ids = list(metrics)
    pairs = []
    for index, first in enumerate(model_ids):
        for second in model_ids[index + 1 :]:
            a, b = metrics[first]["accuracyCi95"], metrics[second]["accuracyCi95"]
            overlap = a[0] <= b[1] and b[0] <= a[1]
            pairs.append(
                {
                    "models": [first, second],
                    "result": NO_DIFFERENCE if overlap else DIFFERENT,
                }
            )
    too_easy = all(m["accuracy"] >= ceiling_accuracy for m in metrics.values())
    ranking = None
    if (
        len(model_ids) > 1
        and not too_easy
        and all(pair["result"] == DIFFERENT for pair in pairs)
    ):
        ranking = sorted(model_ids, key=lambda m: -metrics[m]["accuracy"])
    if too_easy:
        note = TOO_EASY
    elif ranking is None and pairs:
        note = NO_DIFFERENCE
    else:
        note = None
    return {"pairs": pairs, "ranking": ranking, "note": note}


def evaluate(
    items: list[BenchmarkItem],
    rows: list[Mapping[str, Any]],
    model_ids: list[str],
    *,
    repetitions: int,
    ceiling_accuracy: float,
    min_latency_samples: int,
) -> dict[str, Any]:
    if not items or not model_ids:
        raise ValueError("at least one item and one model are required")
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")
    if not 0 < ceiling_accuracy <= 1:
        raise ValueError("ceiling_accuracy must be in (0, 1]")
    cases = build_cases(items)
    variant_of = {case.case_id: case.context_variant for case in cases}
    item_of = {case.case_id: case.item_id for case in cases}
    reviewed = sum(item.reviewed for item in items)
    gold_status = GOLD_REVIEWED if reviewed == len(items) else GOLD_PRELIMINARY

    latest: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    failed: Counter = Counter()
    failed_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        case_id, model_id = row["case_id"], row["model_id"]
        latest[(model_id, case_id, record_repetition(row))] = row
        if _is_failed_call(row):
            failed[(model_id, variant_of[case_id])] += 1
            if model_id in model_ids:
                failed_rows[variant_of[case_id]].append(row)

    report: dict[str, Any] = {
        "status": STATUS_EVALUATED,
        "goldStatus": gold_status,
        "goldLabel": GOLD_LABELS[gold_status],
        "items": len(items),
        "reviewedItems": reviewed,
        "repetitions": repetitions,
        "promptVersion": QS_PROMPT_VERSION,
        "ceilingAccuracy": ceiling_accuracy,
        "limitations": list(LIMITATIONS),
        "conditions": None,
    }
    selected: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    missing: Counter = Counter()
    for model_id in model_ids:
        for case in cases:
            for repetition in range(1, repetitions + 1):
                row = latest.get((model_id, case.case_id, repetition))
                if row is None or row["status"] not in ANSWERED_STATUSES:
                    missing[model_id] += 1
                else:
                    selected[(case.context_variant, model_id)].append(row)
    if missing:
        report["status"] = STATUS_INCOMPLETE
        report["missingAnswers"] = dict(missing)
        report["failedCalls"] = {
            model_id: sum(n for (m, _), n in failed.items() if m == model_id)
            for model_id in model_ids
        }
        return report

    answers = {item.item_id: item.answer_index for item in items}
    report["conditions"] = {}
    for condition in CONDITIONS:
        metrics = {
            model_id: _model_metrics(
                selected[(condition, model_id)],
                answers,
                item_of,
                failed[(model_id, condition)],
            )
            for model_id in model_ids
        }
        report["conditions"][condition] = {
            "models": metrics,
            "comparison": _compare(metrics, ceiling_accuracy),
            "latency": summarize_latency(
                # Failed calls belong here too: timeouts are samples and errors
                # count in the error rate, even when a later run answered.
                [row for m in model_ids for row in selected[(condition, m)]]
                + failed_rows[condition],
                min_samples=min_latency_samples,
            ),
        }
    return report


def _usd(value: float | None) -> str:
    return "null" if value is None else f"{value:.6f}"


def render_markdown(report: Mapping[str, Any], *, mode: str) -> str:
    """Aggregates only: no question, choice, answer or item ID."""
    lines = ["# 문제은행 문항 풀이 비교", "", "## 한계", ""]
    lines += [f"- {text}" for text in report["limitations"]]
    lines += [
        "",
        "## 상태",
        "",
        f"- 골든셋: **{report['goldLabel']}** "
        f"(문항 {report['items']}건 중 검수 완료 {report['reviewedItems']}건)",
        f"- 반복: {report['repetitions']}회, 프롬프트: `{report['promptVersion']}`",
    ]
    if mode == MODE_MOCK:
        lines.append("- **모의 실행이다. 모델의 성능이 아니다.**")
    if report["status"] != STATUS_EVALUATED:
        lines.append(f"- 평가: `{report['status']}`. 빠진 응답이 있어 비교하지 않는다.")
        lines += [
            f"- `{model_id}`: 빠진 응답 {report['missingAnswers'].get(model_id, 0)}건, "
            f"실패한 호출 {failed}건"
            for model_id, failed in report["failedCalls"].items()
        ]
        return "\n".join(lines) + "\n"

    titles = {NO_EVIDENCE: "근거 없이 풀기", WITH_EVIDENCE: "승인 근거를 주고 풀기"}
    for condition, section in report["conditions"].items():
        comparison = section["comparison"]
        lines += [
            "",
            f"## {titles[condition]} ({report['goldLabel']})",
            "",
            "| 모델 | 문항 수 | 정답률 | 95% 신뢰구간 | 형식 오류율 | 실패한 호출 |"
            " 문항당 비용 (USD) | 정답 한 건당 비용 (USD) |",
            "|---|---:|---:|---|---:|---:|---:|---:|",
        ]
        for model_id, m in section["models"].items():
            low, high = m["accuracyCi95"]
            lines.append(
                f"| `{model_id}` | {m['items']} | {m['accuracy']:.3f} |"
                f" {low:.3f}~{high:.3f} | {m['formatErrorRate']:.3f} |"
                f" {m['failedCalls']} | {_usd(m['costPerAnswerUsd'])} |"
                f" {_usd(m['costPerCorrectUsd'])} |"
            )
        lines.append("")
        if comparison["note"]:
            lines.append(f"비교: {comparison['note']}. 순위를 매기지 않는다.")
        if comparison["ranking"]:
            ranked = " > ".join(f"`{m}`" for m in comparison["ranking"])
            lines.append(f"정답률 순위: {ranked}")
        if comparison["note"] != TOO_EASY:
            lines += [
                f"- `{pair['models'][0]}`, `{pair['models'][1]}`: {pair['result']}"
                for pair in comparison["pairs"]
            ]
        lines += ["", "### 응답 시간", ""]
        if section["latency"]["groups"]:
            lines.append(format_markdown(section["latency"]))
        else:
            lines.append("잰 값이 없다.")
    return "\n".join(lines) + "\n"
