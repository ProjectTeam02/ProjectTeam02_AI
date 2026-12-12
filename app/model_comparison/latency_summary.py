# 파일 역할: 모델 비교 결과 행의 응답 시간을 호출 조건별로 묶어 표본 수와 분포를 낸다.
"""Condition-aware latency summary for model comparison results (no network).

A latency number is only meaningful together with the conditions it was measured
under and the number of samples behind it. This module therefore

- groups rows by every recorded call condition (model, route, responding
  provider, run location, streaming, prompt version) and never merges groups;
- keeps each model's first call of a run (connection setup) out of the
  distribution and lists it separately;
- marks groups below ``min_samples`` as "표본 부족" and leaves them unranked;
- marks rows written before call conditions were recorded as "조건 미기록";
  they are reported but never ranked.

Percentiles use the nearest-rank method: p95 is the ``ceil(0.95 * n)``-th
smallest value. Nothing is estimated; missing values stay ``None``.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from app.model_comparison.io import record_repetition

SUCCESS_STATUSES = frozenset({"ok", "smoke_ok"})
LATENCY_METRICS = ("generation_ms", "ttft_ms", "latency_ms")
INSUFFICIENT_LABEL = "표본 부족"
UNRECORDED_LABEL = "조건 미기록"


@dataclass(frozen=True, slots=True)
class ConditionKey:
    model_id: str
    route: str | None
    response_provider: str | None
    run_location: str | None
    streamed: bool | None
    prompt_version: str | None


def _conditions(row: dict[str, Any]) -> dict[str, Any] | None:
    value = row.get("conditions")
    return value if isinstance(value, dict) else None


def condition_key(row: dict[str, Any]) -> ConditionKey:
    conditions = _conditions(row) or {}
    return ConditionKey(
        model_id=str(conditions.get("requested_model_id") or row.get("model_id")),
        route=conditions.get("route"),
        response_provider=conditions.get("response_provider"),
        run_location=conditions.get("run_location"),
        streamed=conditions.get("streamed"),
        prompt_version=row.get("prompt_version"),
    )


def nearest_rank(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "p95": None, "min": None, "max": None}
    return {
        "n": len(values),
        "median": statistics.median(values),
        "p95": nearest_rank(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def _number(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _measured(row: dict[str, Any]) -> bool:
    """A successful row whose generation call was timed."""
    return (
        row.get("status") in SUCCESS_STATUSES
        and _number(row, "generation_ms") is not None
    )


def _is_first_call(row: dict[str, Any]) -> bool:
    return (_conditions(row) or {}).get("first_call_for_model") is True


def summarize_latency(
    rows: Iterable[dict[str, Any]],
    *,
    min_samples: int,
    rank_by: str = "generation_ms",
) -> dict[str, Any]:
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    if rank_by not in LATENCY_METRICS:
        raise ValueError(f"rank_by must be one of {', '.join(LATENCY_METRICS)}")

    groups: dict[ConditionKey, list[dict[str, Any]]] = defaultdict(list)
    errors: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        key = condition_key(row)
        if _measured(row):
            groups[key].append(row)
        elif row.get("status") != "no_evidence":
            bucket = (key.model_id, key.route, key.run_location, key.prompt_version)
            errors[bucket][str(row.get("status"))] += 1

    summaries: list[dict[str, Any]] = []
    for key, members in groups.items():
        recorded = all(_conditions(row) is not None for row in members)
        first_calls = [row for row in members if _is_first_call(row)]
        samples = [row for row in members if not _is_first_call(row)]
        metrics = {
            metric: distribution(
                [v for v in (_number(r, metric) for r in samples) if v is not None]
            )
            for metric in LATENCY_METRICS
        }
        speeds = [
            v
            for v in (_number(r, "output_tokens_per_second") for r in samples)
            if v is not None
        ]
        labels = []
        if not recorded:
            labels.append(UNRECORDED_LABEL)
        if len(samples) < min_samples:
            labels.append(INSUFFICIENT_LABEL)
        summaries.append(
            {
                "condition": asdict(key),
                "conditions_recorded": recorded,
                "sample_count": len(samples),
                "repetitions": sorted({record_repetition(r) for r in samples}),
                "first_calls": [
                    {
                        "case_id": row.get("case_id"),
                        "repetition": record_repetition(row),
                        **{m: _number(row, m) for m in LATENCY_METRICS},
                    }
                    for row in first_calls
                ],
                "metrics": metrics,
                "output_tokens_per_second": {
                    "n": len(speeds),
                    "median": statistics.median(speeds) if speeds else None,
                },
                "labels": labels,
                "rank": None,
            }
        )

    _assign_ranks(summaries, rank_by)
    summaries.sort(key=_sort_key)
    return {
        "min_samples": min_samples,
        "rank_by": rank_by,
        "percentile_method": "nearest-rank",
        "first_calls_excluded": True,
        "groups": summaries,
        "non_measured_rows": [
            {
                "model_id": bucket[0],
                "route": bucket[1],
                "run_location": bucket[2],
                "prompt_version": bucket[3],
                "status_counts": dict(counts),
            }
            for bucket, counts in sorted(errors.items(), key=lambda kv: str(kv[0]))
        ],
    }


def _assign_ranks(summaries: list[dict[str, Any]], rank_by: str) -> None:
    """Rank only within one (route, location, streaming, prompt) bucket and only
    groups with recorded conditions and enough samples."""
    buckets: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for item in summaries:
        median = item["metrics"][rank_by]["median"]
        if item["labels"] or median is None:
            continue
        condition = item["condition"]
        buckets[
            (
                condition["route"],
                condition["run_location"],
                condition["streamed"],
                condition["prompt_version"],
            )
        ].append(item)
    for members in buckets.values():
        members.sort(key=lambda item: item["metrics"][rank_by]["median"])
        for rank, item in enumerate(members, start=1):
            item["rank"] = rank


def _sort_key(item: dict[str, Any]) -> tuple:
    condition = item["condition"]
    return (
        str(condition["route"]),
        str(condition["run_location"]),
        str(condition["prompt_version"]),
        item["rank"] is None,
        item["rank"] or 0,
        condition["model_id"],
        str(condition["response_provider"]),
    )


def _fmt(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:,.0f}" if value >= 100 else f"{value:,.1f}"


def format_markdown(summary: dict[str, Any]) -> str:
    rank_by = summary["rank_by"]
    lines = [
        f"표본 기준: {summary['min_samples']}건 이상. 순위 기준: {rank_by} 중간값"
        " (같은 경유 방식·실행 위치·스트리밍·프롬프트 버전 안에서만).",
        "모델별 첫 호출은 분포에서 뺐다. 백분위는 nearest-rank 방식이다.",
        "",
        "| 순위 | 모델 | 경유 | 응답 제공자 | 실행 위치 | 스트리밍 | 프롬프트 | 표본 |"
        " 생성 중간값 / p95 / 최소~최대 (ms) | 첫 토큰 중간값 / p95 (ms) |"
        " 전체 중간값 / p95 (ms) | 출력 토큰/초 중간값 | 첫 호출 생성 (ms) | 비고 |",
        "|---:|---|---|---|---|---|---|---:|---|---|---|---:|---|---|",
    ]
    for item in summary["groups"]:
        c = item["condition"]
        m = item["metrics"]
        gen, ttft, total = m["generation_ms"], m["ttft_ms"], m["latency_ms"]
        note = ", ".join(item["labels"])
        insufficient = INSUFFICIENT_LABEL in item["labels"]
        marker = f" ({INSUFFICIENT_LABEL})" if insufficient else ""
        first = ", ".join(_fmt(f["generation_ms"]) for f in item["first_calls"]) or "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item["rank"]) if item["rank"] is not None else "—",
                    f"`{c['model_id']}`",
                    str(c["route"] or "—"),
                    str(c["response_provider"] or "—"),
                    str(c["run_location"] or "—"),
                    {True: "예", False: "아니오"}.get(c["streamed"], "—"),
                    str(c["prompt_version"] or "—"),
                    f"{item['sample_count']}{marker}",
                    f"{_fmt(gen['median'])} / {_fmt(gen['p95'])} / "
                    f"{_fmt(gen['min'])}~{_fmt(gen['max'])}{marker}",
                    f"{_fmt(ttft['median'])} / {_fmt(ttft['p95'])}{marker}",
                    f"{_fmt(total['median'])} / {_fmt(total['p95'])}{marker}",
                    _fmt(item["output_tokens_per_second"]["median"]),
                    first,
                    note or "",
                ]
            )
            + " |"
        )
    if summary["non_measured_rows"]:
        lines += [
            "",
            "시간을 재지 않은 행 (오류·예산 차단·모의 실행 등."
            " 근거 없음 보류는 세지 않음):",
        ]
        for item in summary["non_measured_rows"]:
            lines.append(
                f"- `{item['model_id']}` / {item['route'] or '—'} / "
                f"{item['run_location'] or '—'}: {item['status_counts']}"
            )
    return "\n".join(lines)
