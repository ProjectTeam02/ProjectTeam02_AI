#!/usr/bin/env python3
"""Report of latency experiment results: tables, verdicts and charts (no network).

Give the plan file of every planned result. Its primary metric and smallest
meaningful difference are used as fixed there. Results without a plan need
``--min-difference-ms``. The output holds aggregates only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.model_comparison.experiment import load_plan
from app.model_comparison.latency_charts import draw_section
from app.model_comparison.latency_report import (
    Judgement,
    as_dict,
    build_sections,
    render_markdown,
)
from app.model_comparison.latency_summary import LATENCY_METRICS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--plan", type=Path, action="append", default=[])
    parser.add_argument(
        "--min-pairs",
        type=int,
        required=True,
        help="fewest pairs for a verdict; decided by people, so there is no default",
    )
    parser.add_argument(
        "--min-difference-ms",
        type=float,
        help="smallest meaningful difference, only for results without a plan",
    )
    parser.add_argument(
        "--primary-metric", choices=LATENCY_METRICS, default="generation_ms",
        help="only for results without a plan",
    )
    parser.add_argument("--baseline", help="model ID of the production tutor model")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.resamples < 1:
        raise SystemExit("error: --resamples must be at least 1")
    unplanned = None
    if args.min_difference_ms is not None:
        unplanned = Judgement(args.primary_metric, args.min_difference_ms)
    try:
        plans = {sha256: plan for plan, sha256 in map(load_plan, args.plan)}
        rows = [
            json.loads(line)
            for path in args.results
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        sections, mock_rows = build_sections(
            rows,
            plans,
            unplanned=unplanned,
            min_pairs=args.min_pairs,
            resamples=args.resamples,
            seed=args.seed,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    if not sections:
        raise SystemExit("error: no rows of real calls")
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    images = [
        {} if args.no_charts else draw_section(
            section, folder, f"{index}_{(section.routing_mode or 'unrecorded').lower()}"
        )
        for index, section in enumerate(sections, start=1)
    ]
    markdown = render_markdown(
        sections,
        baseline=args.baseline,
        min_pairs=args.min_pairs,
        resamples=args.resamples,
        seed=args.seed,
        mock_rows=mock_rows,
        images=images,
    )
    (folder / "report.md").write_text(markdown, encoding="utf-8")
    (folder / "report.json").write_text(
        json.dumps(as_dict(sections, args.baseline), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"report: {folder / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
