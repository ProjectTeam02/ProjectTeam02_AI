#!/usr/bin/env python3
"""Let catalog models solve question bank items with a known answer.

    # Offline mock run (default) and report
    .venv/bin/python scripts/benchmark_question_bank.py run \\
      --items SAMPLE.jsonl --evidence EVIDENCE.jsonl
    .venv/bin/python scripts/benchmark_question_bank.py report \\
      --items SAMPLE.jsonl --evidence EVIDENCE.jsonl \\
      --ceiling-accuracy C --min-latency-samples N

    # Real calls: only after approval
    ... run ... --execute --run-location LABEL --max-calls N --max-cost-usd X
    ... report ... --live

Items and evidence use the same files as scripts/qv_review.py. Result rows stay
local under data/ (git-ignored); do not commit them.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.evaluation import question_bank_benchmark as bench
from app.evaluation import qv_review
from app.model_comparison.catalog import (
    ModelSpec,
    select_models,
    with_production_baseline,
)
from app.model_comparison.openrouter_catalog import OpenRouterCatalogClient
from app.model_comparison.runner import ComparisonBudget
from scripts.qv_review import DEFAULT_EVENTS, DEFAULT_QUEUE

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data/evaluation/question_bank_benchmark/results.jsonl"


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--items", type=Path, required=True)
    common.add_argument("--evidence", type=Path, required=True)
    common.add_argument(
        "--queue", type=Path, default=DEFAULT_QUEUE, help="qv_review queue"
    )
    common.add_argument(
        "--events", type=Path, default=DEFAULT_EVENTS, help="qv_review events"
    )
    common.add_argument(
        "--reviewed-only",
        action="store_true",
        help="use only items whose review is adjudicated as APPROVE",
    )
    common.add_argument("--model", action="append", dest="models")
    common.add_argument("--include-production-baseline", action="store_true")
    common.add_argument("--repeat", type=int, default=1)
    common.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", parents=[common], help="collect answers")
    run.add_argument("--execute", action="store_true", help="real OpenRouter calls")
    run.add_argument("--run-location", default=None)
    run.add_argument("--max-calls", type=int, default=None)
    run.add_argument("--max-cost-usd", type=float, default=None)
    run.add_argument("--max-retries", type=int, default=0)

    report = sub.add_parser("report", parents=[common], help="grade and compare")
    report.add_argument("--live", action="store_true", help="report real-call rows")
    report.add_argument(
        "--ceiling-accuracy",
        type=float,
        required=True,
        help="when every model reaches this accuracy the items are too easy",
    )
    report.add_argument("--min-latency-samples", type=int, required=True)
    report.add_argument("--markdown-output", type=Path, default=None)
    report.add_argument("--json-output", type=Path, default=None)
    return parser


def _records(path: Path) -> list[dict]:
    return qv_review.read_records(path) if path.is_file() else []


def _items(args: argparse.Namespace) -> list[bench.BenchmarkItem]:
    items = bench.build_items(
        qv_review.load_sample_items(args.items),
        qv_review.load_evidence(args.evidence),
        queue_rows=_records(args.queue),
        events=_records(args.events),
    )
    if args.reviewed_only:
        items = [item for item in items if item.reviewed]
    if not items:
        raise ValueError("no items to solve")
    return items


def _specs(args: argparse.Namespace) -> tuple[ModelSpec, ...]:
    specs = select_models(args.models)
    if args.include_production_baseline:
        specs = with_production_baseline(specs, get_settings())
    return specs


async def _collect(args: argparse.Namespace) -> int:
    items, specs = _items(args), _specs(args)
    cases = bench.build_cases(items)
    mode = bench.MODE_LIVE if args.execute else bench.MODE_MOCK
    bench.read_result_rows(args.output, cases, mode)  # refuses changed inputs
    calls = len(cases) * len(specs) * args.repeat
    location = (args.run_location or "").strip() or None
    metadata = {}
    if args.execute:
        if location is None or args.max_calls is None or args.max_cost_usd is None:
            raise ValueError(
                "--execute needs --run-location, --max-calls and --max-cost-usd"
            )
        if args.max_calls < 1 or args.max_cost_usd <= 0:
            raise ValueError("--max-calls and --max-cost-usd must be positive")
        try:
            metadata = await OpenRouterCatalogClient().fetch(
                [spec.model_id for spec in specs]
            )
        except Exception as exc:
            raise SystemExit(
                f"OpenRouter catalog lookup failed: {type(exc).__name__}"
            ) from exc
    results = await bench.QuestionBankRunner(
        model_specs=specs,
        model_metadata=metadata,
        budget=ComparisonBudget(
            max_calls=args.max_calls,
            max_cost_usd=args.max_cost_usd,
            max_retries=args.max_retries,
        ),
    ).run(
        cases,
        str(args.output),
        execute=args.execute,
        run_label=mode,
        repetitions=args.repeat,
        run_location=location,
    )
    answered = sum(result.status in bench.ANSWERED_STATUSES for result in results)
    print(f"{mode}: {len(results)} new row(s), {answered} answered")
    if not args.execute:
        print(
            f"a live run needs {calls} call(s) = {len(items)} item(s) x "
            f"{len(bench.CONDITIONS)} condition(s) x {len(specs)} model(s) x "
            f"{args.repeat} repetition(s), retries not included"
        )
    print(f"results: {args.output}")
    return 0


def _report(args: argparse.Namespace) -> int:
    items, specs = _items(args), _specs(args)
    mode = bench.MODE_LIVE if args.live else bench.MODE_MOCK
    rows = bench.read_result_rows(args.output, bench.build_cases(items), mode)
    report = bench.evaluate(
        items,
        rows,
        [spec.model_id for spec in specs],
        repetitions=args.repeat,
        ceiling_accuracy=args.ceiling_accuracy,
        min_latency_samples=args.min_latency_samples,
    )
    markdown = bench.render_markdown(report, mode=mode)
    print(markdown)
    for path, text in (
        (args.markdown_output, markdown),
        (args.json_output, json.dumps(report, ensure_ascii=False, indent=2) + "\n"),
    ):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1")
    try:
        if args.command == "run":
            return asyncio.run(_collect(args))
        return _report(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
