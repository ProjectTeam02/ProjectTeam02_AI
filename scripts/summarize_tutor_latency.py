"""Summarize safe tutor latency log records.

The input may contain Backend JSON lines or AI lines with a ``tutor_latency``
JSON payload. It never needs request content and prints only aggregate timing
and failure data. Use a copied staging log, not a production log containing
unreviewed sensitive data.

Each metric reports sample count, median, p95 and p99 (nearest-rank: the
``ceil(0.95 * n)``-th smallest value), standard deviation, minimum and maximum.
p99 stays null below 100 samples, where it would just be the maximum. The log records
carry no model or location fields, so one summary covers one log source;
``--label`` records where the log came from, as given. ``--min-samples`` marks
metrics with fewer samples; it has no default.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

METRICS = (
    "backend_context_ms",
    "query_rewrite_ms",
    "retrieval_ms",
    "related_retrieval_ms",
    "context_build_ms",
    "llm_generation_ms",
    "grounding_ms",
    "backend_save_ms",
    "end_to_end_ms",
)


def _percentile(values: list[float], percentile: float) -> float | None:
    """Nearest-rank percentile: the ceil(p * n)-th smallest value."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return round(ordered[min(index, len(ordered) - 1)], 3)


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


# Below this count the nearest-rank p99 is the maximum.
P99_MIN_SAMPLES = 100


def distribution(values: list[float], min_samples: int | None) -> dict[str, Any]:
    """The statistics reported for one metric. Missing values stay None."""
    return {
        "sample_count": len(values),
        "p50_ms": _median(values),
        "p95_ms": _percentile(values, 0.95),
        "p99_ms": (
            _percentile(values, 0.99) if len(values) >= P99_MIN_SAMPLES else None
        ),
        "stdev_ms": round(statistics.stdev(values), 3) if len(values) > 1 else None,
        "min_ms": round(min(values), 3) if values else None,
        "max_ms": round(max(values), 3) if values else None,
        "insufficient_samples": (
            len(values) < min_samples if min_samples is not None else None
        ),
    }


def parse_latency_lines(
    lines: Iterable[str], event: str = "tutor_latency"
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    marker = f"{event} "
    for line in lines:
        candidate = line.strip()
        if candidate.startswith("{"):
            payload = candidate
        elif marker in candidate:
            payload = candidate.split(marker, 1)[1].strip()
        else:
            continue
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("event") == event:
            records.append(value)
    return records


def _merge_request_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge the AI and Backend records emitted for one request ID."""

    merged: dict[str, dict[str, Any]] = {}
    anonymous: list[dict[str, Any]] = []
    for row in records:
        request_id = row.get("request_id") or row.get("requestId")
        if not request_id:
            anonymous.append(dict(row))
            continue
        current = merged.setdefault(str(request_id), {})
        for key, value in row.items():
            if key == "end_to_end_ms" and isinstance(value, (int, float)):
                current[key] = max(current.get(key, value), value)
            elif key == "stage_statuses":
                current.setdefault(key, {}).update(value or {})
            elif key == "status":
                if value == "failed" or current.get(key) != "failed":
                    current[key] = value
            else:
                current[key] = value
    return [*merged.values(), *anonymous]


def summarize(
    records: Iterable[dict[str, Any]],
    *,
    min_samples: int | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    rows = _merge_request_records(records)
    grouped: dict[str, list[float]] = defaultdict(list)
    stage_failures: dict[str, int] = defaultdict(int)
    stage_observations: dict[str, int] = defaultdict(int)
    for row in rows:
        for metric in METRICS:
            value = row.get(metric)
            if isinstance(value, (int, float)):
                grouped[metric].append(float(value))
            status = (row.get("stage_statuses") or {}).get(metric)
            if isinstance(status, str):
                stage_observations[metric] += 1
                if status in {"error", "timeout", "failed"}:
                    stage_failures[metric] += 1
    failed = sum(row.get("status") != "completed" for row in rows)
    summary: dict[str, Any] = {
        "source_label": label,
        "percentile_method": "nearest-rank (p50 is the median)",
        "min_samples": min_samples,
        "request_count": len(rows),
        "failure_count": failed,
        "failure_rate": round(failed / len(rows), 4) if rows else None,
        "metrics": {},
    }
    for metric in METRICS:
        values = grouped[metric]
        summary["metrics"][metric] = {
            **distribution(values, min_samples),
            "failure_rate": (
                round(stage_failures[metric] / stage_observations[metric], 4)
                if stage_observations[metric]
                else None
            ),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", nargs="?", type=Path)
    parser.add_argument(
        "--label",
        default=None,
        help="where the log came from (e.g. prod-ec2 2026-12-10~12), recorded as given",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="mark metrics with fewer samples as insufficient (no default)",
    )
    args = parser.parse_args()
    if args.min_samples is not None and args.min_samples < 1:
        raise SystemExit("--min-samples must be at least 1")
    lines = (
        args.log.read_text(encoding="utf-8").splitlines()
        if args.log
        else sys.stdin
    )
    print(
        json.dumps(
            summarize(
                parse_latency_lines(lines),
                min_samples=args.min_samples,
                label=args.label,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
