#!/usr/bin/env python3
"""Summarize model comparison latency by call condition (no network).

Groups result rows by model, route, responding provider, run location,
streaming and prompt version; excludes each model's first call; marks groups
below ``--min-samples`` as "표본 부족" and leaves them unranked.

    .venv/bin/python scripts/summarize_comparison_latency.py \\
      reports/model_comparison/run_a.jsonl --min-samples N

``--min-samples`` has no default on purpose: the threshold is a decision for
the people reading the numbers, recorded with the result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.model_comparison.latency_summary import (
    LATENCY_METRICS,
    format_markdown,
    summarize_latency,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="result JSONL file(s)")
    parser.add_argument(
        "--min-samples",
        type=int,
        required=True,
        help="groups with fewer samples (first calls excluded) are not ranked",
    )
    parser.add_argument(
        "--rank-by",
        choices=LATENCY_METRICS,
        default="generation_ms",
        help="metric whose median orders sufficient groups (default: generation_ms)",
    )
    parser.add_argument(
        "--mode",
        action="append",
        dest="modes",
        help="only rows of this run mode (e.g. live_smoke); repeatable",
    )
    parser.add_argument("--json-output", type=Path, default=None)
    return parser


def read_rows(paths: list[Path], modes: list[str] | None) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSONL at {path}:{line_number}") from exc
            if modes and row.get("mode") not in modes:
                continue
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.min_samples < 1:
        raise SystemExit("--min-samples must be at least 1")
    summary = summarize_latency(
        read_rows(args.results, args.modes),
        min_samples=args.min_samples,
        rank_by=args.rank_by,
    )
    print(format_markdown(summary))
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
