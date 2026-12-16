"""호출 간격, 재시도, 타임아웃이 응답 시간 표본에 주는 영향 (외부 호출 없음)."""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path

import pytest

from app.core.config import Settings
from app.evaluation.question_bank_benchmark import (
    BenchmarkItem,
    QuestionBankRunner,
    SolveCase,
    build_cases,
    evaluate,
)
from app.model_comparison.latency_summary import (
    INSUFFICIENT_LABEL,
    UNATTRIBUTED_TIMEOUT_LABEL,
    UNKNOWN_LIMIT_LABEL,
    distribution,
    format_markdown,
    summarize_latency,
)
from app.model_comparison.runner import ComparisonBudget, ModelComparisonRunner
from app.rag import pipeline as rag_pipeline
from tests.test_model_comparison_conditions import (
    FAST,
    SPECS,
    DelayLLM,
    cases,
    read_rows,
)


class ScriptedLLM(DelayLLM):
    """호출마다 정해진 결과: 숫자면 그만큼 기다린 뒤 답하고, "error"면 실패한다."""

    def __init__(self, model_id, script):
        super().__init__(model_id, [0.0], [])
        self.script = list(script)

    async def astream_complete(self, prompt: str):
        step = self.script[min(self.attempts, len(self.script) - 1)]
        if step == "error":
            self.attempts += 1
            raise RuntimeError("provider failure")
        self.delays = [step]
        return await super().astream_complete(prompt)


def runner(script, *, interval=0.0, retries=0, cls=ModelComparisonRunner, **settings):
    return cls(
        settings=Settings(_env_file=None, **settings),
        model_specs=SPECS[:1],
        llm_builder=lambda spec, s, supported=None: ScriptedLLM(spec.model_id, script),
        budget=ComparisonBudget(max_retries=retries, min_interval_seconds=interval),
    )


@pytest.fixture()
def stage_limits(monkeypatch):
    """파이프라인이 읽는 단계 타임아웃과 재시도 횟수를 정한다."""

    def apply(timeout: float, retries: int = 1):
        settings = Settings(
            _env_file=None, rag_stage_timeout_seconds=timeout, rag_max_retries=retries
        )
        monkeypatch.setattr(rag_pipeline, "get_settings", lambda: settings)

    return apply


async def run_rows(target, path: Path, count: int = 2, case_list=None):
    await target.run(
        case_list or cases(count), str(path), execute=True, run_location="test-box"
    )
    return read_rows(path)


# --- 1. 호출 간격 ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_call_interval_is_not_part_of_latency(tmp_path: Path):
    plain = await run_rows(runner([0.01]), tmp_path / "a.jsonl", 3)
    paced = await run_rows(runner([0.01], interval=0.3), tmp_path / "b.jsonl", 3)
    assert all(row["latency_ms"] < 200 for row in plain + paced)


@pytest.mark.asyncio
async def test_call_interval_does_not_use_up_the_stage_timeout(
    tmp_path: Path, stage_limits
):
    stage_limits(0.2, retries=0)
    rows = await run_rows(runner([0.01], interval=0.4), tmp_path / "a.jsonl", 3)
    assert [row["status"] for row in rows] == ["ok"] * 3


@pytest.mark.asyncio
async def test_interval_still_spaces_calls_and_retries(
    tmp_path: Path, stage_limits, monkeypatch
):
    stage_limits(0.2, retries=1)
    starts: list[float] = []
    original = ComparisonBudget.reserve_call

    def spy(self):
        starts.append(asyncio.get_running_loop().time())
        original(self)

    monkeypatch.setattr(ComparisonBudget, "reserve_call", spy)
    (row,) = await run_rows(
        runner(["error", "error", 0.0], interval=0.3, retries=1),
        tmp_path / "a.jsonl",
        1,
    )
    assert row["status"] == "ok"
    assert row["conditions"]["retry_count"] == 2
    assert len(starts) == 3
    assert all(b - a >= 0.28 for a, b in zip(starts, starts[1:]))
    assert row["latency_ms"] < 200


@pytest.mark.asyncio
async def test_question_bank_interval_is_outside_latency_and_timeout(tmp_path: Path):
    solve_cases = [
        SolveCase(f"I{n}::NO_EVIDENCE", f"I{n}", "NO_EVIDENCE", "p", (0, 1, 2, 3))
        for n in range(3)
    ]
    rows = await run_rows(
        runner([0.01], interval=0.4, cls=QuestionBankRunner, llm_timeout_seconds=0.2),
        tmp_path / "a.jsonl",
        case_list=solve_cases,
    )
    assert [row["status"] for row in rows] == ["ok"] * 3
    assert all(row["latency_ms"] < 200 for row in rows)


@pytest.mark.asyncio
async def test_question_bank_records_timeout_limit(tmp_path: Path):
    case = SolveCase("I::NO_EVIDENCE", "I", "NO_EVIDENCE", "p", (0, 1, 2, 3))
    (row,) = await run_rows(
        runner([1.0], cls=QuestionBankRunner, llm_timeout_seconds=0.1),
        tmp_path / "a.jsonl",
        case_list=[case],
    )
    assert row["status"] == "error"
    assert row["conditions"]["first_attempt_outcome"] == "timeout"
    assert row["conditions"]["timeout_ms"] == 100


# --- 2. 첫 시도의 결과 기록 --------------------------------------------------------


@pytest.mark.asyncio
async def test_first_attempt_timeout_is_recorded_even_when_retry_succeeds(
    tmp_path: Path, stage_limits
):
    stage_limits(0.1, retries=1)
    (row,) = await run_rows(runner([1.0, 0.0]), tmp_path / "a.jsonl", 1)
    assert row["status"] == "ok"
    conditions = row["conditions"]
    assert conditions["retry_count"] == 1
    assert conditions["first_attempt_outcome"] == "timeout"
    assert conditions["timeout_ms"] == 100
    assert conditions["first_attempt_ttft_ms"] is None
    # 첫 시도는 응답을 받지 못했으므로 제공자를 모른다. 재시도의 제공자로 채우지 않는다.
    assert conditions["first_attempt_provider"] is None
    assert conditions["response_provider"] == "ProviderA"


@pytest.mark.asyncio
async def test_first_attempt_outcome_ok_error_and_no_call(tmp_path: Path):
    (ok,) = await run_rows(runner([0.0]), tmp_path / "a.jsonl", 1)
    assert ok["conditions"]["first_attempt_outcome"] == "ok"
    (failed,) = await run_rows(runner(["error"]), tmp_path / "b.jsonl", 1)
    assert failed["status"] == "error"
    assert failed["conditions"]["first_attempt_outcome"] == "error"
    empty = dataclasses.replace(cases(1)[0], corpus=[])
    (none,) = await run_rows(runner([0.0]), tmp_path / "c.jsonl", case_list=[empty])
    assert none["conditions"]["first_attempt_outcome"] is None
    assert none["conditions"]["timeout_ms"] is None


# --- 3. 집계 ---------------------------------------------------------------------


def row(generation=1000.0, *, provider="P", retry=0, outcome="ok", status="ok", **c):
    conditions = {
        "repetition": 1,
        "route": "openrouter",
        "run_location": "x",
        "streamed": True,
        "response_provider": provider,
        "first_call_for_model": False,
        "retry_count": retry,
        "first_attempt_outcome": outcome,
        "first_attempt_provider": provider,
        "first_attempt_ttft_ms": None,
        "timeout_ms": 20000,
        **c,
    }
    return {
        "case_id": "C", "model_id": FAST, "mode": "live", "status": status,
        "prompt_version": "v", "generation_ms": generation, "ttft_ms": 300.0,
        "latency_ms": generation, "conditions": conditions,
    }


def timeout_row(retry=1, **kwargs):
    value = row(None, retry=retry, outcome="timeout", status="error", **kwargs)
    value["error"] = {"type": "GenerationTimeoutError", "code": "timeout"}
    value["ttft_ms"] = None
    return value


def test_retried_rows_leave_the_distribution_and_are_counted():
    rows = [row(1000.0) for _ in range(4)] + [row(9000.0, retry=2, outcome="error")]
    summary = summarize_latency(rows, min_samples=1)
    (group,) = summary["groups"]
    assert group["sample_count"] == 4
    assert group["retried_rows_excluded"] == 1
    assert group["metrics"]["generation_ms"]["max"] == 1000.0
    (stability,) = summary["stability"]
    assert stability["calls"] == 5
    assert stability["retried_rows"] == 1
    assert stability["retry_count"] == 2
    assert stability["retry_rate"] == 0.2


def test_timeout_is_a_lower_bound_sample():
    rows = [row(1000.0 + i) for i in range(9)] + [timeout_row()]
    summary = summarize_latency(rows, min_samples=10)
    (group,) = summary["groups"]
    metric = group["metrics"]["generation_ms"]
    assert group["sample_count"] == metric["n"] == 10
    assert INSUFFICIENT_LABEL not in group["labels"]
    assert metric["median"] == 1004.5
    # p95는 열 번째 값이고 그 표본은 타임아웃이다. 숫자로 내지 않는다.
    assert metric["p95"] is None and metric["max"] is None
    assert metric["at_least"] == {"p95": 20000, "max": 20000}
    assert "20,000 이상" in format_markdown(summary)
    assert summary["stability"][0]["timeout_rate"] == 0.1
    assert summary["stability"][0]["error_rate"] == 0.0


def test_recovered_timeout_counts_as_timeout_sample_not_as_its_retry():
    recovered = row(800.0, retry=1, outcome="timeout")
    summary = summarize_latency([row(), row(), recovered], min_samples=1)
    (group,) = summary["groups"]
    assert group["sample_count"] == 3
    assert group["retried_rows_excluded"] == 0
    assert group["metrics"]["generation_ms"]["min"] == 1000.0
    assert group["metrics"]["generation_ms"]["at_least"]["max"] == 20000


def test_ttft_of_a_timeout_uses_the_first_chunk_when_it_arrived():
    arrived = timeout_row(first_attempt_ttft_ms=500)
    summary = summarize_latency([row(), arrived], min_samples=1)
    ttft = summary["groups"][0]["metrics"]["ttft_ms"]
    assert ttft["n"] == 2 and ttft["max"] == 500 and ttft["at_least"] == {}


def test_provider_errors_are_a_rate_not_samples():
    failed = row(None, outcome="error", status="error", provider=None)
    failed["error"] = {"type": "GenerationError", "code": "generation_error"}
    summary = summarize_latency([row(), row(), row(), failed], min_samples=1)
    (group,) = summary["groups"]
    assert group["sample_count"] == 3
    assert summary["stability"][0]["error_rate"] == 0.25
    assert summary["stability"][0]["timeout_rate"] == 0.0


def test_timeout_with_unknown_provider_is_not_assigned_and_blocks_ranking():
    rows = [row(), row(), timeout_row(provider=None)]
    summary = summarize_latency(rows, min_samples=1)
    by_provider = {g["condition"]["response_provider"]: g for g in summary["groups"]}
    assert by_provider["P"]["sample_count"] == 2
    assert by_provider["P"]["rank"] is None
    assert UNATTRIBUTED_TIMEOUT_LABEL in by_provider["P"]["labels"]
    assert by_provider[None]["sample_count"] == 1


def test_old_timeout_row_without_limit_is_counted_but_never_given_a_value():
    old = timeout_row()
    for key in ("timeout_ms", "first_attempt_outcome"):
        old["conditions"].pop(key)
    summary = summarize_latency([row(), row(), old], min_samples=1)
    (group,) = summary["groups"]
    assert group["sample_count"] == 2
    assert UNKNOWN_LIMIT_LABEL in group["labels"] and group["rank"] is None
    assert summary["stability"][0]["timeouts"] == 1


def test_a_value_above_a_lower_limit_timeout_is_only_a_lower_bound():
    # 한도가 10초인 타임아웃의 실제 값은 15초보다 클 수도 있다.
    result = distribution([1.0, 15.0], timeouts=[10.0])
    assert result["min"] == 1.0
    assert result["median"] is None
    assert result["at_least"] == {"median": 10.0, "p95": 15.0, "max": 15.0}


def test_question_bank_latency_includes_timeouts_answered_by_a_later_run():
    item = BenchmarkItem("I", "Q", ("a", "b", "c", "d"), ("e",), 0, False)
    rows = []
    for case in build_cases([item]):
        answered = {**row(), "case_id": case.case_id, "chosen_index": 0}
        rows += [{**timeout_row(retry=0), "case_id": case.case_id}, answered]
    report = evaluate(
        [item], rows, [FAST],
        repetitions=1, ceiling_accuracy=1.0, min_latency_samples=1,
    )
    for section in report["conditions"].values():
        assert section["models"][FAST]["answers"] == 1
        (group,) = section["latency"]["groups"]
        assert group["sample_count"] == 2 and group["timeout_samples"] == 1
        assert section["latency"]["stability"][0]["timeout_rate"] == 0.5
