"""모델 선정의 live 게이트: 반복 실행, 조건 분리, 백분위 (외부 호출 없음)."""

from __future__ import annotations

import pytest

from app.evaluation.model_selection import analyze_model_selection, render_report
from app.model_comparison.catalog import MODEL_SPECS
from app.model_comparison.latency_summary import nearest_rank

MODELS = [spec.model_id for spec in MODEL_SPECS]
CASES = ["A", "B"]


def live_row(model, case, repetition=1, *, latency=1000, status="ok", **conditions):
    return {
        "case_id": case,
        "model_id": model,
        "mode": "final",
        "status": status,
        "prompt_version": conditions.pop("prompt_version", "v"),
        "latency_ms": latency,
        "ttft_ms": 300 if status == "ok" else None,
        "estimated_cost_usd": 0.001 if status == "ok" else None,
        "conditions": {
            "repetition": repetition,
            "requested_model_id": model,
            "route": "openrouter",
            "response_provider": "P",
            "run_location": "x",
            "streamed": True,
            **conditions,
        },
    }


def full_run(repetitions=1):
    return [
        live_row(model, case, repetition)
        for repetition in range(1, repetitions + 1)
        for case in CASES
        for model in MODELS
    ]


def analyze(rows, **kwargs):
    return analyze_model_selection(
        comparison_rows=rows,
        dataset_rows=[{"caseId": case, "goldStatus": "PENDING"} for case in CASES],
        quality_rows=[],
        human_review_rows=[],
        context_rows=[],
        **kwargs,
    )


def live_gate(rows, **kwargs) -> bool:
    return analyze(rows, **kwargs)["gates"]["liveOperations"]


@pytest.mark.parametrize("repetitions", [1, 3])
def test_complete_runs_pass_whatever_the_repetition_count(repetitions):
    assert live_gate(full_run(repetitions))


def test_repeats_of_one_case_do_not_stand_in_for_a_missing_case():
    # 성공 행 수는 사례 수와 같지만 사례 B는 한 번도 실행되지 않았다.
    rows = [live_row(m, "A", r) for m in MODELS for r in (1, 2)]
    record = analyze(rows)
    assert not record["gates"]["liveOperations"]
    summary = record["models"][MODELS[0]]
    assert summary["livePlannedCount"] == 4
    assert summary["liveCompletedCount"] == 2


def test_one_failed_repetition_blocks_the_gate_until_it_is_rerun():
    rows = full_run(3)
    rows[-1] = live_row(MODELS[-1], "B", 3, status="error")
    assert not live_gate(rows)
    assert live_gate(rows + [live_row(MODELS[-1], "B", 3)])


def test_a_repetition_missing_for_one_model_is_noticed():
    rows = [
        row
        for row in full_run(2)
        if not (row["model_id"] == MODELS[0] and row["conditions"]["repetition"] == 2)
    ]
    assert not live_gate(rows)


def test_planned_repetitions_can_be_stated():
    record = analyze(full_run(2), planned_repetitions=3)
    assert record["plannedRepetitions"] == {"value": 3, "source": "stated"}
    assert not record["gates"]["liveOperations"]
    assert analyze(full_run(2))["plannedRepetitions"] == {
        "value": 2,
        "source": "highest repetition in the live rows",
    }
    with pytest.raises(ValueError):
        analyze(full_run(1), planned_repetitions=0)
    # 실제 행보다 적게 적어서 실패한 반복을 숨길 수 없다.
    with pytest.raises(ValueError):
        analyze(full_run(2), planned_repetitions=1)


def test_cases_outside_the_dataset_do_not_count():
    rows = full_run() + [live_row(m, "OTHER") for m in MODELS]
    assert live_gate(rows)
    assert not live_gate([live_row(m, c) for m in MODELS for c in ("A", "OTHER")])


@pytest.mark.parametrize(
    "changed",
    [
        {"response_provider": "Q"},
        {"run_location": "y"},
        {"route": "other"},
        {"prompt_version": "v2"},
    ],
)
def test_rows_measured_under_different_conditions_are_not_merged(changed):
    rows = [row for row in full_run() if row["model_id"] != MODELS[0]]
    rows += [
        live_row(MODELS[0], "A", latency=1000),
        live_row(MODELS[0], "B", latency=5000, **changed),
    ]
    record = analyze(rows)
    summary = record["models"][MODELS[0]]
    assert summary["latencyP50Ms"] is None and summary["latencyP95Ms"] is None
    assert [g["latencyP50Ms"] for g in summary["latencyByCondition"]] == [1000, 5000]
    assert not record["gates"]["liveOperations"]
    assert "조건 2개" in render_report(record)


def test_rows_without_recorded_conditions_do_not_pass():
    rows = full_run()
    for row in rows:
        row.pop("conditions")
    record = analyze(rows)
    assert record["models"][MODELS[0]]["latencyP50Ms"] == 1000
    assert not record["gates"]["liveOperations"]


def test_percentiles_are_nearest_rank():
    rows = [live_row(MODELS[0], "A", n, latency=n * 100) for n in range(1, 11)]
    summary = analyze(rows)["models"][MODELS[0]]
    values = [n * 100.0 for n in range(1, 11)]
    assert summary["latencyP50Ms"] == nearest_rank(values, 0.5) == 500
    assert summary["latencyP95Ms"] == nearest_rank(values, 0.95) == 1000
