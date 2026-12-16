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
  they are reported but never ranked;
- leaves retried rows out of the distribution, because their times describe a
  later attempt, and counts them;
- keeps a first attempt that timed out as a sample of "at least the limit".

A statistic that depends on such a sample is not a number: its value is ``None``
and the lower bound is in ``at_least``. Provider errors are never samples; they
are counted in ``stability`` together with timeouts and retries.

Percentiles use the nearest-rank method: p95 is the ``ceil(0.95 * n)``-th
smallest value. Nothing is estimated; missing values stay ``None``.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable

from app.model_comparison.io import record_repetition
from app.model_comparison.routing import ROUTING_PINNED

SUCCESS_STATUSES = frozenset({"ok", "smoke_ok"})
LATENCY_METRICS = ("generation_ms", "ttft_ms", "latency_ms")
INSUFFICIENT_LABEL = "표본 부족"
UNRECORDED_LABEL = "조건 미기록"
UNKNOWN_LIMIT_LABEL = "타임아웃 값 미기록"
UNATTRIBUTED_TIMEOUT_LABEL = "제공자 모르는 타임아웃 있음"
# Error codes of rows that were blocked before any provider call.
_NOT_CALLED_CODES = frozenset({"budget_exceeded", "configuration_error"})


@dataclass(frozen=True, slots=True)
class ConditionKey:
    model_id: str
    route: str | None
    # None for rows written before routing was recorded.
    routing_mode: str | None
    requested_provider: str | None
    cache_mode: str | None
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
        routing_mode=conditions.get("routing_mode"),
        requested_provider=conditions.get("requested_provider"),
        cache_mode=conditions.get("cache_mode"),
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


def distribution(
    values: list[float], timeouts: Iterable[float] = ()
) -> dict[str, Any]:
    """Statistics of measured values and timeouts ("at least this long").

    A statistic at or above the smallest timeout is only known as a lower bound,
    so it is ``None`` here and the bound is in ``at_least``.
    """
    limits = list(timeouts)
    ordered = sorted([*values, *limits])
    count = len(ordered)
    result: dict[str, Any] = {
        "n": count, "median": None, "p95": None, "min": None, "max": None,
        "at_least": {},
    }
    if not ordered:
        return result
    # Measured values equal to the limit sort first: they are exact.
    exact = (
        sum(value <= min(limits) for value in values) if limits else count
    )
    for name, value, rank in (
        ("median", statistics.median(ordered), count // 2 + 1),
        ("p95", nearest_rank(ordered, 0.95), math.ceil(0.95 * count)),
        ("min", ordered[0], 1),
        ("max", ordered[-1], count),
    ):
        if rank <= exact:
            result[name] = value
        else:
            result["at_least"][name] = value
    return result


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


def _retries(row: dict[str, Any]) -> int:
    value = (_conditions(row) or {}).get("retry_count")
    return value if isinstance(value, int) else 0


def _error_code(row: dict[str, Any]) -> str | None:
    error = row.get("error")
    return error.get("code") if isinstance(error, dict) else None


def _first_attempt_timed_out(row: dict[str, Any]) -> bool:
    conditions = _conditions(row) or {}
    outcome = conditions.get("first_attempt_outcome")
    if outcome is not None:
        return outcome == "timeout"
    # Rows from before the first attempt was recorded. They have no limit either,
    # so they only label the group and never become a sample.
    return _error_code(row) == "timeout"


def _was_called(row: dict[str, Any]) -> bool:
    if _measured(row):
        return True
    if (_conditions(row) or {}).get("retry_count") is not None:
        return row.get("status") in {"error", "blocked_budget"}
    # Rows without recorded conditions: only a failed call is certain.
    return (
        row.get("status") == "error"
        and _error_code(row) is not None
        and _error_code(row) not in _NOT_CALLED_CODES
        and _conditions(row) is None
    )


def _timeout_limit(row: dict[str, Any]) -> float | None:
    return _number(_conditions(row) or {}, "timeout_ms")


def _timeout_key(row: dict[str, Any]) -> ConditionKey:
    """Condition of the attempt that timed out, not of its retry."""
    conditions = _conditions(row) or {}
    key = condition_key(row)
    if "first_attempt_provider" in conditions:
        key = replace(key, response_provider=conditions["first_attempt_provider"])
    if key.response_provider is None and key.routing_mode == ROUTING_PINNED:
        # The request could not have gone to any other provider.
        key = replace(
            key, response_provider=conditions.get("requested_provider_name")
        )
    return key


def _pin_problem(row: dict[str, Any]) -> str | None:
    """Why a PINNED row cannot be attributed to its provider, if so.

    A call that failed or timed out before answering names no provider. It stays,
    because the request allowed only the pinned one.
    """
    conditions = _conditions(row) or {}
    if conditions.get("routing_mode") != ROUTING_PINNED:
        return None
    seen = conditions.get("response_provider")
    if _first_attempt_timed_out(row):
        seen = conditions.get("first_attempt_provider")
    if seen is None:
        answered = _measured(row) and not _first_attempt_timed_out(row)
        return "provider_missing" if answered else None
    expected = conditions.get("requested_provider_name")
    return None if seen == expected else "provider_different"


def _bucket(key: ConditionKey) -> tuple[tuple[str, str | None], ...]:
    """Conditions known even for failed calls, which often name no provider."""
    return tuple(
        (name, getattr(key, name))
        for name in (
            "model_id",
            "route",
            "routing_mode",
            "requested_provider",
            "cache_mode",
            "run_location",
            "prompt_version",
        )
    )


def _metric_distribution(
    metric: str, samples: list[dict[str, Any]], timeouts: list[dict[str, Any]]
) -> dict[str, Any]:
    values = [v for v in (_number(r, metric) for r in samples) if v is not None]
    limits = []
    for row in timeouts:
        conditions = _conditions(row) or {}
        if metric == "ttft_ms":
            # The first chunk may have arrived before the limit was reached.
            first_chunk = _number(conditions, "first_attempt_ttft_ms")
            if first_chunk is not None:
                values.append(first_chunk)
                continue
            if conditions.get("streamed") is not True:
                continue
        limits.append(_timeout_limit(row))
    return distribution(values, limits)


def _cache_state(row: dict[str, Any]) -> str:
    tokens = _number(_conditions(row) or {}, "cached_input_tokens")
    if tokens is None:
        return "unknown"
    return "hit" if tokens > 0 else "miss"


def _by_cache(
    samples: list[dict[str, Any]], timeouts: list[dict[str, Any]]
) -> dict[str, Any]:
    """The same metrics split by whether the prompt cache was read. A timeout
    reports no usage, so it is always in ``unknown``."""
    result = {}
    for state in ("miss", "hit", "unknown"):
        rows = [row for row in samples if _cache_state(row) == state]
        limits = timeouts if state == "unknown" else []
        if rows or limits:
            result[state] = {
                "sample_count": len(rows) + len(limits),
                "metrics": {
                    metric: _metric_distribution(metric, rows, limits)
                    for metric in LATENCY_METRICS
                },
            }
    return result


def _stability(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Timeout, error and retry rates."""
    buckets: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if _was_called(row):
            buckets[_bucket(condition_key(row))].append(row)
    result = []
    for bucket, members in sorted(buckets.items(), key=lambda kv: str(kv[0])):
        timed_out = [
            row
            for row in members
            if _first_attempt_timed_out(row) or _error_code(row) == "timeout"
        ]
        errors = sum(row.get("status") == "error" for row in members) - sum(
            row.get("status") == "error" for row in timed_out
        )
        retried = sum(_retries(row) > 0 for row in members)
        calls = len(members)
        result.append(
            {
                **dict(bucket),
                "calls": calls,
                "timeouts": len(timed_out),
                "errors": errors,
                "retried_rows": retried,
                "retry_count": sum(_retries(row) for row in members),
                "timeout_rate": round(len(timed_out) / calls, 4),
                "error_rate": round(errors / calls, 4),
                "retry_rate": round(retried / calls, 4),
            }
        )
    return result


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

    problems: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    kept = []
    for row in rows:
        problem = _pin_problem(row)
        if problem is None:
            kept.append(row)
        else:
            problems[_bucket(condition_key(row))][problem] += 1
    rows = kept
    groups: dict[ConditionKey, list[dict[str, Any]]] = defaultdict(list)
    timeouts: dict[ConditionKey, list[dict[str, Any]]] = defaultdict(list)
    errors: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        key = condition_key(row)
        if _first_attempt_timed_out(row):
            key = _timeout_key(row)
            timeouts[key].append(row)
            groups.setdefault(key, [])
        elif _measured(row):
            groups[key].append(row)
        elif row.get("status") != "no_evidence":
            errors[_bucket(key)][str(row.get("status"))] += 1

    summaries: list[dict[str, Any]] = []
    for key, members in groups.items():
        timed_out = timeouts[key]
        everything = members + timed_out
        recorded = all(_conditions(row) is not None for row in everything)
        first_calls = [row for row in everything if _is_first_call(row)]
        later = [row for row in members if not _is_first_call(row)]
        samples = [row for row in later if not _retries(row)]
        later_timeouts = [row for row in timed_out if not _is_first_call(row)]
        limited = [row for row in later_timeouts if _timeout_limit(row) is not None]
        sample_count = len(samples) + len(limited)
        metrics = {
            metric: _metric_distribution(metric, samples, limited)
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
        if sample_count < min_samples:
            labels.append(INSUFFICIENT_LABEL)
        if len(limited) < len(later_timeouts):
            labels.append(UNKNOWN_LIMIT_LABEL)
        if any(
            other.response_provider is None
            and key.response_provider is not None
            and replace(key, response_provider=None, streamed=None)
            == replace(other, streamed=None)
            for other, found in timeouts.items()
            if found
        ):
            # That timeout may belong to this provider, so this distribution may
            # be missing its slowest call.
            labels.append(UNATTRIBUTED_TIMEOUT_LABEL)
        summaries.append(
            {
                "condition": asdict(key),
                "conditions_recorded": recorded,
                "sample_count": sample_count,
                "timeout_samples": len(limited),
                "retried_rows_excluded": len(later) - len(samples),
                "repetitions": sorted(
                    {record_repetition(r) for r in samples + limited}
                ),
                "first_calls": [
                    {
                        "case_id": row.get("case_id"),
                        "repetition": record_repetition(row),
                        "timed_out": _first_attempt_timed_out(row),
                        "retry_count": _retries(row),
                        **{m: _number(row, m) for m in LATENCY_METRICS},
                    }
                    for row in first_calls
                ],
                "metrics": metrics,
                "by_cache": _by_cache(samples, limited),
                # Samples per planned time block; rows without a plan are "None".
                "time_blocks": dict(
                    Counter(
                        str((_conditions(r) or {}).get("time_block"))
                        for r in samples + limited
                    )
                ),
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
        "retried_rows_excluded": True,
        "timeouts_are_lower_bounds": True,
        "groups": summaries,
        "stability": _stability(rows),
        # PINNED rows answered by another or an unnamed provider, not aggregated.
        "pinned_rows_excluded": [
            {
                **dict(bucket),
                "provider_different": counts["provider_different"],
                "provider_missing": counts["provider_missing"],
            }
            for bucket, counts in sorted(
                problems.items(), key=lambda kv: str(kv[0])
            )
        ],
        "non_measured_rows": [
            {
                **dict(bucket),
                "status_counts": dict(counts),
            }
            for bucket, counts in sorted(errors.items(), key=lambda kv: str(kv[0]))
        ],
    }


def _assign_ranks(summaries: list[dict[str, Any]], rank_by: str) -> None:
    """Rank only within one (route, routing, location, streaming, prompt) bucket
    and only groups with recorded conditions and enough samples."""
    buckets: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for item in summaries:
        median = item["metrics"][rank_by]["median"]
        if item["labels"] or median is None:
            continue
        condition = item["condition"]
        buckets[
            (
                condition["route"],
                condition["routing_mode"],
                condition["cache_mode"],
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
        str(condition["routing_mode"]),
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


def _stat(metric: dict[str, Any], name: str) -> str:
    if name in metric["at_least"]:
        return f"{_fmt(metric['at_least'][name])} 이상"
    return _fmt(metric[name])


def _route_text(condition: dict[str, Any]) -> str:
    text = condition["route"] or "—"
    if condition["routing_mode"]:
        text += f" {condition['routing_mode']}"
    if condition["requested_provider"]:
        text += f" `{condition['requested_provider']}`"
    if condition["cache_mode"] == "AVOID":
        text += " 캐시 회피"
    return text


def format_markdown(summary: dict[str, Any]) -> str:
    rank_by = summary["rank_by"]
    lines = [
        f"표본 기준: {summary['min_samples']}건 이상. 순위 기준: {rank_by} 중간값"
        " (같은 경유·라우팅 방식·실행 위치·스트리밍·프롬프트 버전 안에서만).",
        "모델별 첫 호출과 재시도가 있었던 호출은 분포에서 뺐다. 백분위는 nearest-rank"
        " 방식이다.",
        "첫 시도가 타임아웃으로 끝난 호출은 '타임아웃 값 이상'인 표본으로 넣었다.",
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
        notes = list(item["labels"])
        if item["timeout_samples"]:
            notes.append(f"타임아웃 {item['timeout_samples']}건 포함")
        if item["retried_rows_excluded"]:
            notes.append(f"재시도 {item['retried_rows_excluded']}건 뺌")
        note = ", ".join(notes)
        insufficient = INSUFFICIENT_LABEL in item["labels"]
        marker = f" ({INSUFFICIENT_LABEL})" if insufficient else ""
        first = (
            ", ".join(
                "타임아웃" if f["timed_out"] else _fmt(f["generation_ms"])
                for f in item["first_calls"]
            )
            or "—"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item["rank"]) if item["rank"] is not None else "—",
                    f"`{c['model_id']}`",
                    _route_text(c),
                    str(c["response_provider"] or "—"),
                    str(c["run_location"] or "—"),
                    {True: "예", False: "아니오"}.get(c["streamed"], "—"),
                    str(c["prompt_version"] or "—"),
                    f"{item['sample_count']}{marker}",
                    f"{_stat(gen, 'median')} / {_stat(gen, 'p95')} / "
                    f"{_stat(gen, 'min')}~{_stat(gen, 'max')}{marker}",
                    f"{_stat(ttft, 'median')} / {_stat(ttft, 'p95')}{marker}",
                    f"{_stat(total, 'median')} / {_stat(total, 'p95')}{marker}",
                    _fmt(item["output_tokens_per_second"]["median"]),
                    first,
                    note or "",
                ]
            )
            + " |"
        )
    if any(set(item["by_cache"]) - {"unknown"} for item in summary["groups"]):
        names = {"miss": "적중 안 함", "hit": "적중", "unknown": "모름"}
        lines += [
            "",
            f"프롬프트 캐시별 (표본 {summary['min_samples']}건 미만은 표본 부족):",
            "",
            "| 모델 | 경유 | 응답 제공자 | 캐시 | 표본 | 생성 중간값 / p95 (ms) |"
            " 첫 토큰 중간값 / p95 (ms) |",
            "|---|---|---|---|---:|---|---|",
        ]
        for item in summary["groups"]:
            c = item["condition"]
            for state, part in item["by_cache"].items():
                gen, ttft = (part["metrics"][m] for m in ("generation_ms", "ttft_ms"))
                count = part["sample_count"]
                marker = (
                    f" ({INSUFFICIENT_LABEL})" if count < summary["min_samples"] else ""
                )
                lines.append(
                    f"| `{c['model_id']}` | {_route_text(c)} |"
                    f" {c['response_provider'] or '—'} | {names[state]} |"
                    f" {count}{marker} |"
                    f" {_stat(gen, 'median')} / {_stat(gen, 'p95')} |"
                    f" {_stat(ttft, 'median')} / {_stat(ttft, 'p95')} |"
                )
    if summary["pinned_rows_excluded"]:
        lines += ["", "제공자를 고정했지만 집계에서 뺀 행:"]
        for item in summary["pinned_rows_excluded"]:
            lines.append(
                f"- `{item['model_id']}` / {_route_text(item)}: 다른 제공자가 응답"
                f" {item['provider_different']}건, 제공자 값 없음"
                f" {item['provider_missing']}건"
            )
    if summary["stability"]:
        lines += [
            "",
            "안정성 (첫 호출과 재시도한 호출도 셈. 타임아웃은 오류에 넣지 않음):",
            "",
            "| 모델 | 경유 | 실행 위치 | 프롬프트 | 호출 | 타임아웃 | 오류 |"
            " 재시도한 호출 | 재시도 횟수 |",
            "|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for item in summary["stability"]:
            lines.append(
                f"| `{item['model_id']}` | {_route_text(item)} |"
                f" {item['run_location'] or '—'} | {item['prompt_version'] or '—'} |"
                f" {item['calls']} |"
                f" {item['timeouts']} ({item['timeout_rate']:.1%}) |"
                f" {item['errors']} ({item['error_rate']:.1%}) |"
                f" {item['retried_rows']} ({item['retry_rate']:.1%}) |"
                f" {item['retry_count']} |"
            )
    if summary["non_measured_rows"]:
        lines += [
            "",
            "시간을 재지 않은 행 (오류·예산 차단·모의 실행 등."
            " 근거 없음 보류는 세지 않음):",
        ]
        for item in summary["non_measured_rows"]:
            lines.append(
                f"- `{item['model_id']}` / {_route_text(item)} / "
                f"{item['run_location'] or '—'}: {item['status_counts']}"
            )
    return "\n".join(lines)
