from __future__ import annotations

import json

from app.rag.harness import aggregate_stage_timings
from scripts.summarize_tutor_latency import parse_latency_lines, summarize


def test_stage_timings_map_safe_rag_trace_and_counts_retries():
    assert aggregate_stage_timings(
        [
            {"stage": "query_rewriting", "latency_ms": 4},
            {"stage": "retrieval", "latency_ms": 10},
            {"stage": "retrieval", "latency_ms": 3, "status": "error"},
            {"stage": "context", "latency_ms": 2},
            {"stage": "groundedness_validation", "latency_ms": 1},
            {"stage": "blocked", "latency_ms": 999},
        ]
    ) == {
        "query_rewrite_ms": 4,
        "retrieval_ms": 13,
        "context_build_ms": 2,
        "grounding_ms": 1,
    }


def test_latency_summary_reports_missing_stages_as_unmeasured():
    lines = [
        'INFO tutor_latency '
        + json.dumps(
            {
                "event": "tutor_latency",
                "request_id": "r1",
                "status": "completed",
                "end_to_end_ms": 100,
                "retrieval_ms": 20,
                "stage_statuses": {"retrieval_ms": "ok"},
            }
        ),
        json.dumps(
            {
                "event": "tutor_latency",
                "requestId": "r1",
                "status": "completed",
                "end_to_end_ms": 150,
                "backend_save_ms": 30,
                "stage_statuses": {"backend_save_ms": "ok"},
            }
        ),
        json.dumps(
            {
                "event": "tutor_latency",
                "request_id": "r2",
                "status": "failed",
                "end_to_end_ms": 200,
            }
        ),
    ]
    result = summarize(parse_latency_lines(lines))
    assert result["request_count"] == 2
    assert result["failure_rate"] == 0.5
    assert result["metrics"]["end_to_end_ms"]["p95_ms"] == 200
    assert result["metrics"]["retrieval_ms"]["sample_count"] == 1
    assert result["metrics"]["retrieval_ms"]["failure_rate"] == 0.0
    assert result["metrics"]["end_to_end_ms"]["failure_rate"] is None
    assert result["metrics"]["llm_generation_ms"]["p95_ms"] is None


def _lines(values):
    return [
        json.dumps(
            {
                "event": "tutor_latency",
                "request_id": f"r{index}",
                "status": "completed",
                "end_to_end_ms": value,
            }
        )
        for index, value in enumerate(values)
    ]


def test_latency_summary_reports_distribution_with_nearest_rank():
    result = summarize(parse_latency_lines(_lines(range(1, 21))), label="test-log")
    metric = result["metrics"]["end_to_end_ms"]
    assert metric["sample_count"] == 20
    assert metric["p50_ms"] == 10.5
    assert metric["p95_ms"] == 19
    assert metric["min_ms"] == 1
    assert metric["max_ms"] == 20
    assert metric["insufficient_samples"] is None
    assert result["source_label"] == "test-log"
    assert result["percentile_method"].startswith("nearest-rank")


def test_latency_summary_marks_insufficient_samples_only_when_asked():
    result = summarize(parse_latency_lines(_lines([100, 200, 300])), min_samples=5)
    assert result["metrics"]["end_to_end_ms"]["insufficient_samples"] is True
    assert result["metrics"]["retrieval_ms"]["insufficient_samples"] is True
    enough = summarize(parse_latency_lines(_lines([100, 200, 300])), min_samples=3)
    assert enough["metrics"]["end_to_end_ms"]["insufficient_samples"] is False


def test_latency_summary_reports_stdev_and_p99_only_with_enough_samples():
    few = summarize(parse_latency_lines(_lines(range(1, 100))))
    metric = few["metrics"]["end_to_end_ms"]
    assert metric["p99_ms"] is None and metric["stdev_ms"] == 28.723
    enough = summarize(parse_latency_lines(_lines(range(1, 101))))
    assert enough["metrics"]["end_to_end_ms"]["p99_ms"] == 99
    single = summarize(parse_latency_lines(_lines([5])))
    assert single["metrics"]["end_to_end_ms"]["stdev_ms"] is None
