"""M1: 응답 시간을 호출 조건과 함께 반복 측정하고 조건별로 집계한다 (외부 호출 없음)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.model_comparison.catalog import MODEL_SPECS
from app.model_comparison.io import JsonlResultStore
from app.model_comparison.latency_summary import (
    INSUFFICIENT_LABEL,
    UNRECORDED_LABEL,
    distribution,
    format_markdown,
    summarize_latency,
)
from app.model_comparison.runner import ComparisonBudget, ModelComparisonRunner
from scripts import compare_tutor_models, summarize_comparison_latency
from tests.test_model_comparison import comparison_case

SPECS = MODEL_SPECS[:2]
FAST, SLOW = SPECS[0].model_id, SPECS[1].model_id
ANSWER = "GDP는 일정 기간 한 나라 안에서 생산된 최종 재화와 서비스의 가치예요."
USAGE = {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140}


class DelayLLM:
    """호출마다 정해진 지연을 주는 가짜 스트리밍 LLM. 호출 순서를 공유 기록에 남긴다."""

    def __init__(self, model_id, delays, call_log, provider="ProviderA", fail_first=0):
        self.model_id = model_id
        self.delays = list(delays)
        self.call_log = call_log
        self.provider = provider
        self.fail_first = fail_first
        self.attempts = 0

    async def acomplete(self, prompt: str):  # pragma: no cover - stream is used
        raise AssertionError("streaming path expected")

    async def astream_complete(self, prompt: str):
        self.attempts += 1
        if self.attempts <= self.fail_first:
            raise RuntimeError("transient provider failure")
        delay = self.delays[(self.attempts - 1) % len(self.delays)]
        self.call_log.append(self.model_id)
        raw_base = {"model": f"{self.model_id}-20261201"}
        if self.provider:
            raw_base["provider"] = self.provider

        async def gen():
            await asyncio.sleep(delay)
            yield SimpleNamespace(delta=ANSWER, text=ANSWER, raw=dict(raw_base))
            yield SimpleNamespace(
                delta="", text=ANSWER, raw={**raw_base, "usage": USAGE}
            )

        return gen()


def cases(count: int = 2):
    return [
        dataclasses.replace(comparison_case(), case_id=f"CASE-{index}")
        for index in range(1, count + 1)
    ]


def make_runner(call_log, *, delays=None, providers=None, fail_first=0, retries=0):
    delays = delays or {FAST: [0.005], SLOW: [0.03]}
    providers = providers or {}

    def builder(spec, settings, supported=None):
        return DelayLLM(
            spec.model_id,
            delays[spec.model_id],
            call_log,
            provider=providers.get(spec.model_id, "ProviderA"),
            fail_first=fail_first,
        )

    return ModelComparisonRunner(
        settings=Settings(_env_file=None),
        model_specs=SPECS,
        llm_builder=builder,
        budget=ComparisonBudget(max_retries=retries),
    )


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.asyncio
async def test_repeat_runs_each_case_per_model_n_times(tmp_path: Path):
    output = tmp_path / "r.jsonl"
    call_log: list[str] = []
    results = await make_runner(call_log).run(
        cases(), str(output), execute=True, repetitions=3, run_location="test-box"
    )

    assert len(results) == 2 * 2 * 3
    keys = {
        (r["case_id"], r["model_id"], r["conditions"]["repetition"])
        for r in read_rows(output)
    }
    assert len(keys) == 12
    assert {k[2] for k in keys} == {1, 2, 3}
    assert call_log.count(FAST) == call_log.count(SLOW) == 6


@pytest.mark.asyncio
async def test_models_are_interleaved_with_rotating_start(tmp_path: Path):
    call_log: list[str] = []
    await make_runner(call_log).run(
        cases(), str(tmp_path / "r.jsonl"), execute=True, repetitions=2,
        run_location="test-box",
    )
    # 사례마다 모든 모델이 한 번씩 돈 뒤 다음 사례로 넘어간다.
    # 시작 모델은 번갈아 바뀐다.
    assert call_log == [
        FAST, SLOW,  # 반복 1, 사례 1
        SLOW, FAST,  # 반복 1, 사례 2
        SLOW, FAST,  # 반복 2, 사례 1
        FAST, SLOW,  # 반복 2, 사례 2
    ]


@pytest.mark.asyncio
async def test_rows_record_call_conditions(tmp_path: Path):
    output = tmp_path / "r.jsonl"
    await make_runner([], providers={SLOW: None}).run(
        cases(1), str(output), execute=True, repetitions=2, run_location="test-box"
    )
    rows = read_rows(output)
    assert all(row["schema_version"] == 2 for row in rows)
    for row in rows:
        c = row["conditions"]
        assert c["run_location"] == "test-box"
        assert c["route"] == "openrouter"
        assert c["requested_model_id"] == row["model_id"]
        assert c["response_model"] == f"{row['model_id']}-20261201"
        assert c["streamed"] is True
        assert c["retry_count"] == 0
        assert c["started_at"].endswith("+00:00")
        assert row["prompt_version"]
        assert row["usage"]["input_tokens"] == 100
        assert row["usage"]["output_tokens"] == 40
    fast = [r for r in rows if r["model_id"] == FAST]
    slow = [r for r in rows if r["model_id"] == SLOW]
    assert [r["conditions"]["response_provider"] for r in fast] == ["ProviderA"] * 2
    # 응답에 제공자 값이 없으면 추측하지 않고 null이다.
    assert [r["conditions"]["response_provider"] for r in slow] == [None, None]
    first = {
        r["model_id"]: [x["conditions"]["first_call_for_model"] for x in rows
                        if x["model_id"] == r["model_id"]]
        for r in rows
    }
    assert first == {FAST: [True, False], SLOW: [True, False]}


@pytest.mark.asyncio
async def test_retry_count_is_recorded(tmp_path: Path):
    output = tmp_path / "r.jsonl"
    await make_runner([], fail_first=1, retries=1).run(
        cases(1), str(output), execute=True, run_location="test-box"
    )
    rows = read_rows(output)
    assert [r["conditions"]["retry_count"] for r in rows] == [1, 1]
    assert all(r["status"] == "ok" for r in rows)


@pytest.mark.asyncio
async def test_no_evidence_row_has_no_call_conditions(tmp_path: Path):
    output = tmp_path / "r.jsonl"
    empty = dataclasses.replace(comparison_case(), case_id="EMPTY", corpus=[])
    await make_runner([]).run([empty], str(output), execute=True, run_location="x")
    for row in read_rows(output):
        assert row["status"] == "no_evidence"
        assert row["conditions"]["first_call_for_model"] is None
        assert row["conditions"]["retry_count"] is None
        assert row["conditions"]["streamed"] is None


@pytest.mark.asyncio
async def test_resume_is_per_repetition(tmp_path: Path):
    output = tmp_path / "r.jsonl"
    await make_runner([]).run(
        cases(), str(output), execute=True, repetitions=2, run_location="x"
    )
    call_log: list[str] = []
    again = await make_runner(call_log).run(
        cases(), str(output), execute=True, repetitions=3, run_location="x"
    )
    assert len(again) == 4
    assert {r.repetition for r in again} == {3}
    assert len(call_log) == 4


def test_store_treats_rows_without_conditions_as_repetition_one(tmp_path: Path):
    path = tmp_path / "legacy.jsonl"
    path.write_text(
        json.dumps({"case_id": "A", "model_id": "m", "mode": "live", "status": "ok"})
        + "\n",
        encoding="utf-8",
    )
    store = JsonlResultStore(path)
    assert store.is_completed("A", "m", "live")
    assert store.is_completed("A", "m", "live", 1)
    assert not store.is_completed("A", "m", "live", 2)


def test_repetitions_must_be_positive(tmp_path: Path):
    with pytest.raises(ValueError):
        asyncio.run(
            make_runner([]).run(cases(1), str(tmp_path / "r.jsonl"), repetitions=0)
        )


# --- 조건별 집계 ---------------------------------------------------------------


async def _measured_rows(tmp_path: Path, name: str, location: str, reps: int = 3):
    output = tmp_path / name
    await make_runner([]).run(
        cases(), str(output), execute=True, repetitions=reps, run_location=location
    )
    return read_rows(output)


@pytest.mark.asyncio
async def test_summary_excludes_first_call_and_ranks_by_median(tmp_path: Path):
    rows = await _measured_rows(tmp_path, "a.jsonl", "box-a")
    summary = summarize_latency(rows, min_samples=5)
    groups = {g["condition"]["model_id"]: g for g in summary["groups"]}

    assert set(groups) == {FAST, SLOW}
    for group in groups.values():
        # 2사례 × 3회 = 6행 중 첫 호출 1행을 뺀 5행
        assert group["sample_count"] == 5
        assert len(group["first_calls"]) == 1
        assert group["metrics"]["generation_ms"]["n"] == 5
        assert group["labels"] == []
        assert group["repetitions"] == [1, 2, 3]
    assert groups[FAST]["rank"] == 1
    assert groups[SLOW]["rank"] == 2
    assert (
        groups[SLOW]["metrics"]["generation_ms"]["median"]
        > groups[FAST]["metrics"]["generation_ms"]["median"]
    )
    gen = groups[SLOW]["metrics"]["generation_ms"]
    assert gen["min"] <= gen["median"] <= gen["p95"] <= gen["max"]


@pytest.mark.asyncio
async def test_summary_marks_insufficient_samples_and_does_not_rank(tmp_path: Path):
    rows = await _measured_rows(tmp_path, "a.jsonl", "box-a")
    summary = summarize_latency(rows, min_samples=6)
    assert all(g["rank"] is None for g in summary["groups"])
    assert all(INSUFFICIENT_LABEL in g["labels"] for g in summary["groups"])
    assert f"5 ({INSUFFICIENT_LABEL})" in format_markdown(summary)


@pytest.mark.asyncio
async def test_summary_never_merges_different_conditions(tmp_path: Path):
    rows = await _measured_rows(tmp_path, "a.jsonl", "box-a")
    rows += await _measured_rows(tmp_path, "b.jsonl", "box-b")
    # 같은 모델이라도 응답한 제공자가 다르면 다른 줄이다.
    switched = json.loads(json.dumps(rows[-1]))
    switched["conditions"]["response_provider"] = "ProviderB"
    switched["conditions"]["first_call_for_model"] = False
    rows.append(switched)

    summary = summarize_latency(rows, min_samples=5)
    conditions = [
        (g["condition"]["model_id"], g["condition"]["run_location"],
         g["condition"]["response_provider"])
        for g in summary["groups"]
    ]
    assert len(conditions) == len(set(conditions)) == 5
    by_location = {}
    for g in summary["groups"]:
        if g["condition"]["response_provider"] == "ProviderA":
            by_location.setdefault(g["condition"]["run_location"], []).append(g["rank"])
    # 순위는 실행 위치마다 따로 매긴다.
    assert sorted(by_location["box-a"]) == [1, 2]
    assert sorted(by_location["box-b"]) == [1, 2]
    lone = [
        g
        for g in summary["groups"]
        if g["condition"]["response_provider"] == "ProviderB"
    ]
    assert lone[0]["sample_count"] == 1 and lone[0]["rank"] is None


def test_rows_without_conditions_are_reported_but_not_ranked():
    legacy = [
        {"case_id": f"C{i}", "model_id": FAST, "mode": "live_smoke",
         "status": "smoke_ok", "prompt_version": "v", "generation_ms": 1000 + i,
         "latency_ms": 1200 + i, "ttft_ms": 500}
        for i in range(10)
    ]
    summary = summarize_latency(legacy, min_samples=3)
    (group,) = summary["groups"]
    assert UNRECORDED_LABEL in group["labels"]
    assert group["rank"] is None
    assert group["sample_count"] == 10


def test_errors_are_counted_outside_the_distribution():
    rows = [
        {"case_id": "A", "model_id": FAST, "mode": "live", "status": "error",
         "prompt_version": "v", "conditions": {"route": "openrouter",
                                                "run_location": "x"}},
        {"case_id": "B", "model_id": FAST, "mode": "live", "status": "no_evidence",
         "prompt_version": "v", "conditions": {"route": "openrouter",
                                                "run_location": "x"}},
    ]
    summary = summarize_latency(rows, min_samples=1)
    assert summary["groups"] == []
    assert summary["non_measured_rows"][0]["status_counts"] == {"error": 1}


def test_distribution_uses_nearest_rank():
    values = [float(v) for v in range(1, 21)]
    result = distribution(values)
    assert result == {
        "n": 20, "median": 10.5, "p95": 19.0, "min": 1.0, "max": 20.0, "at_least": {}
    }
    assert distribution([])["median"] is None


def test_summary_rejects_missing_threshold():
    with pytest.raises(ValueError):
        summarize_latency([], min_samples=0)


# --- CLI ---------------------------------------------------------------------


def test_summary_script_requires_min_samples(tmp_path: Path):
    path = tmp_path / "r.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        summarize_comparison_latency.main([str(path)])
    assert error.value.code == 2


def test_compare_script_requires_run_location_for_live_runs(tmp_path: Path):
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        json.dumps({"case_id": "A", "question": "GDP가 뭐야?", "corpus": []}) + "\n",
        encoding="utf-8",
    )
    args = compare_tutor_models.build_parser().parse_args(
        [str(cases_path), "--execute", "--stage", "live_smoke"]
    )
    with pytest.raises(SystemExit, match="--run-location"):
        asyncio.run(compare_tutor_models.run(args))


def test_compare_script_rejects_non_positive_repeat(tmp_path: Path):
    args = compare_tutor_models.build_parser().parse_args(
        ["cases.jsonl", "--repeat", "0"]
    )
    with pytest.raises(SystemExit, match="--repeat"):
        asyncio.run(compare_tutor_models.run(args))
