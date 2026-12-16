#!/usr/bin/env python3
"""Summarize safe question generation latency records (``question_latency``).

The log lines hold only numbers and status codes, and so does the output. Runs
are grouped by model, prompt versions and number of requested questions, because
the total time grows with that number. ``calls`` gives the time of single QV and
revision calls per round, which does not.

Percentiles follow ``scripts/summarize_tutor_latency.py``. Use a copied staging
log, not the production system.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.question_generation.timing import EVENT
from scripts.summarize_tutor_latency import distribution, parse_latency_lines

METRICS = (
    "evidence_lookup_ms",
    "existing_lookup_ms",
    "qg_ms",
    "code_validation_ms",
    "qv_ms",
    "revision_ms",
)
ROUNDS = ("qv_rounds_ms", "revision_rounds_ms")


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _group(rows: list[dict[str, Any]], min_samples: int | None) -> dict[str, Any]:
    failed = [row for row in rows if row.get("status") != "completed"]

    def values(metric: str, source: Iterable[dict[str, Any]]) -> list[float]:
        return [float(row[metric]) for row in source if _number(row.get(metric))]

    statuses: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        for metric, status in (row.get("stage_statuses") or {}).items():
            statuses[metric][status] += 1
    calls: dict[str, list[dict[str, Any]]] = {}
    for name in ROUNDS:
        rounds: dict[int, list[float]] = defaultdict(list)
        for row in rows:
            for index, times in enumerate(row.get(name) or [], start=1):
                rounds[index] += [float(value) for value in times if _number(value)]
        calls[name] = [
            {"round": index, **distribution(rounds[index], min_samples)}
            for index in sorted(rounds)
        ]
    return {
        "run_count": len(rows),
        "failure_count": len(failed),
        "failure_rate": round(len(failed) / len(rows), 4),
        "failure_codes": dict(Counter(str(r.get("failure_code")) for r in failed)),
        "revised_run_count": sum(bool(row.get("revision_rounds_ms")) for row in rows),
        # A run that fails early is short, so the two are never mixed.
        "end_to_end_ms": {
            "completed": distribution(
                values(
                    "end_to_end_ms", [r for r in rows if r.get("status") == "completed"]
                ),
                min_samples,
            ),
            "failed": distribution(values("end_to_end_ms", failed), min_samples),
        },
        "metrics": {
            metric: {
                **distribution(values(metric, rows), min_samples),
                "statuses": dict(statuses[metric]),
            }
            for metric in METRICS
        },
        "calls": calls,
    }


def summarize(
    records: Iterable[dict[str, Any]],
    *,
    min_samples: int | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        condition = {
            "model_id": row.get("model_id"),
            "prompt_versions": row.get("prompt_versions"),
            "question_count": row.get("question_count"),
        }
        groups[json.dumps(condition, ensure_ascii=False, sort_keys=True)].append(row)
    return {
        "source_label": label,
        "percentile_method": "nearest-rank (p50 is the median)",
        "min_samples": min_samples,
        "run_count": sum(map(len, groups.values())),
        "groups": [
            {"condition": json.loads(key), **_group(rows, min_samples)}
            for key, rows in sorted(groups.items())
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("log", nargs="?", type=Path)
    parser.add_argument(
        "--label", help="where the log came from, recorded as given"
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        help="mark metrics with fewer samples as insufficient (no default)",
    )
    args = parser.parse_args(argv)
    if args.min_samples is not None and args.min_samples < 1:
        raise SystemExit("--min-samples must be at least 1")
    lines = (
        args.log.read_text(encoding="utf-8").splitlines() if args.log else sys.stdin
    )
    summary = summarize(
        parse_latency_lines(lines, EVENT),
        min_samples=args.min_samples,
        label=args.label,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
