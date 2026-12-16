#!/usr/bin/env python3
"""Plan and run a repeated latency experiment, one time block at a time.

    draft   write a plan file; values people decide stay null
    check   validate a plan and show calls, cost and progress (no model calls)
    run     run one time block; mock unless --execute is given

Every row carries the SHA-256 of the plan file. A changed plan cannot be resumed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.model_comparison import experiment as ex
from app.model_comparison.io import load_cases
from app.model_comparison.latency_summary import LATENCY_METRICS
from app.model_comparison.openrouter_catalog import OpenRouterCatalogClient
from app.model_comparison.routing import ROUTING_AUTO, ROUTING_PINNED, pinned_specs
from app.model_comparison.runner import (
    CACHE_AVOID,
    CACHE_RECORD,
    ComparisonBudget,
    ExperimentBlock,
    ModelComparisonRunner,
)
from app.rag.generation.answer_generator import TUTOR_PROMPT_VERSION

ROOT = Path(__file__).resolve().parents[1]
# Code that decides what is sent and how it is timed.
_CODE_PATHS = ("app", "scripts", "requirements.txt")


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )


def current_commit() -> str:
    result = _git("rev-parse", "HEAD")
    if result.returncode:
        raise ex.PlanError("the git commit could not be read")
    return result.stdout.strip()


def check_code(commit: str) -> None:
    """The code must be the plan's commit. Later commits that only touch other
    files, such as the plan itself, are fine."""
    result = _git("diff", "--quiet", commit, "--", *_CODE_PATHS)
    if result.returncode == 1:
        raise ex.PlanError("the code differs from the commit in the plan")
    if result.returncode:
        raise ex.PlanError("the commit in the plan was not found")


def read_rows(paths: list[Path]) -> list[dict]:
    return [
        json.loads(line)
        for path in paths
        if path.is_file()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    draft = sub.add_parser("draft", help="write a plan file")
    draft.add_argument("cases", type=Path)
    draft.add_argument("--name", required=True)
    draft.add_argument(
        "--combination",
        action="append",
        required=True,
        metavar="MODEL[=PROVIDER_SLUG]",
        help="with slugs the plan is PINNED, without them AUTO",
    )
    draft.add_argument(
        "--block", action="append", required=True, metavar="NAME=REPETITIONS"
    )
    draft.add_argument(
        "--cases-per-size",
        type=int,
        required=True,
        help="how many short, middle and long cases to take",
    )
    draft.add_argument("--primary-metric", choices=LATENCY_METRICS, required=True)
    draft.add_argument("--avoid-cache", action="store_true")
    draft.add_argument("--run-location")
    draft.add_argument("--max-calls", type=int)
    draft.add_argument("--max-cost-usd", type=float)
    draft.add_argument("--min-difference-ms", type=float)
    draft.add_argument("--output", type=Path, required=True)

    for name, text in (("check", "validate only"), ("run", "run one time block")):
        command = sub.add_parser(name, help=text)
        command.add_argument("plan", type=Path)
        command.add_argument("--output", type=Path, required=name == "run")
        command.add_argument(
            "--usage-from",
            type=Path,
            action="append",
            default=[],
            help="earlier result file whose reported tokens are used for the cost",
        )
        if name == "run":
            command.add_argument("--block", required=True)
            command.add_argument(
                "--execute", action="store_true", help="real OpenRouter calls"
            )
    return parser


async def _draft(args: argparse.Namespace) -> int:
    if args.output.exists():
        raise ex.PlanError(f"{args.output} already exists")
    pairs = [value.partition("=") for value in args.combination]
    blocks = [value.partition("=") for value in args.block]
    if any(not count.isdecimal() for _, _, count in blocks):
        raise ex.PlanError("--block must be NAME=REPETITIONS")
    lengths = await ex.generating_cases(load_cases(args.cases), get_settings())
    picked = ex.pick_by_length(lengths, args.cases_per_size)
    plan = ex.parse_plan(
        {
            "schema_version": ex.PLAN_SCHEMA_VERSION,
            "name": args.name,
            "kind": ROUTING_PINNED if any(p[2] for p in pairs) else ROUTING_AUTO,
            "combinations": [
                {"model": model.strip(), "provider": slug.strip() or None}
                for model, _, slug in pairs
            ],
            "cases_path": str(args.cases),
            "cases_sha256": ex.file_sha256(args.cases),
            "case_ids": [case_id for ids in picked.values() for case_id in ids],
            "time_blocks": [
                {"name": name.strip(), "repetitions": int(count)}
                for name, _, count in blocks
            ],
            "primary_metric": args.primary_metric,
            "cache_mode": CACHE_AVOID if args.avoid_cache else CACHE_RECORD,
            "prompt_version": TUTOR_PROMPT_VERSION,
            "commit": current_commit(),
            "run_location": args.run_location,
            "max_calls": args.max_calls,
            "max_cost_usd": args.max_cost_usd,
            "min_meaningful_difference_ms": args.min_difference_ms,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(plan.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{len(lengths)} case(s) reach the model; plan: {args.output}")
    if plan.missing_human_fields():
        print(f"still to be decided: {', '.join(plan.missing_human_fields())}")
    return 0


def _print_lengths(plan, lengths, tokens) -> None:
    print("case | prompt characters | input tokens reported earlier")
    for case_id in plan.case_ids:
        reported = {
            c.model: round(tokens[(c.model, case_id)][0])
            for c in plan.combinations
            if (c.model, case_id) in tokens
        }
        print(f"  {case_id} | {lengths[case_id]} | {reported or None}")
    chosen = [lengths[case_id] for case_id in plan.case_ids]
    print(
        f"longest / shortest prompt: {max(chosen)} / {min(chosen)} characters "
        f"= {max(chosen) / min(chosen):.2f}"
    )


async def _check_or_run(args: argparse.Namespace) -> int:
    plan, sha256 = ex.load_plan(args.plan)
    execute = getattr(args, "execute", False)
    block = getattr(args, "block", None)
    mode = ex.MODE_LIVE if execute else ex.MODE_MOCK
    settings = get_settings()
    if plan.prompt_version != TUTOR_PROMPT_VERSION:
        raise ex.PlanError("the prompt version differs from the one in the plan")
    if execute:
        missing = plan.missing_human_fields()
        if missing:
            raise ex.PlanError(f"decide these before a live run: {', '.join(missing)}")
        check_code(plan.commit)
    cases = ex.select_cases(plan, load_cases(plan.cases_path))
    lengths = await ex.generating_cases(cases, settings)
    silent = [case_id for case_id in plan.case_ids if case_id not in lengths]
    if silent:
        raise ex.PlanError(f"these cases never reach the model: {', '.join(silent)}")

    rows = read_rows([args.output]) if args.output else []
    row_mode = rows[0].get("mode") if rows and block is None else mode
    progress = ex.check_progress(plan, sha256, rows, row_mode)
    specs = ex.base_specs(plan, settings)
    metadata = {}
    if execute:
        try:
            metadata = await OpenRouterCatalogClient().fetch(
                [spec.model_id for spec in specs]
            )
        except Exception as exc:
            raise SystemExit(
                f"OpenRouter catalog lookup failed: {type(exc).__name__}"
            ) from exc
    if plan.kind == ROUTING_PINNED:
        pins = [(c.model, c.provider) for c in plan.combinations]
        specs = pinned_specs(specs, pins, metadata if execute else None)
    prices = {}
    for spec in specs:
        priced = spec.provider if execute and spec.provider else None
        priced = priced or metadata.get(spec.model_id) or spec
        prices[spec.key] = (
            priced.input_price_per_million,
            priced.output_price_per_million,
        )

    tokens = ex.measured_tokens(read_rows(args.usage_from))
    total = ex.planned_calls(plan)
    cost = ex.expected_cost(plan, prices, tokens)
    print(f"plan: {plan.name} ({plan.kind}), sha256 {sha256[:12]}")
    _print_lengths(plan, lengths, tokens)
    print(f"calls for the whole plan, retries not included: {total}")
    print(
        "expected cost for the whole plan (USD, list prices x tokens reported "
        f"earlier): {cost if cost is not None else 'unknown'}"
    )
    print(
        f"so far: {progress.calls} call(s), ${progress.cost_usd:.4f}; rows left per "
        f"time block: {progress.remaining}; last row: {progress.last_started_at}"
    )
    if plan.missing_human_fields():
        print(f"still to be decided: {', '.join(plan.missing_human_fields())}")
    if plan.max_calls is not None and total > plan.max_calls:
        raise ex.PlanError(f"the plan needs {total} calls, above max_calls")
    if None not in (cost, plan.max_cost_usd) and cost > plan.max_cost_usd:
        raise ex.PlanError("the expected cost is above max_cost_usd")
    if block is None:
        return 0

    ex.check_block_order(plan, progress, block)
    first, last = plan.block_range(block)
    if not progress.remaining[block]:
        print(f"time block {block!r} is already finished")
        return 0
    if execute and any(None in price for price in prices.values()):
        raise ex.PlanError("a price is unknown, so the cost limit cannot be applied")
    runner = ModelComparisonRunner(
        settings=settings,
        model_specs=specs,
        model_metadata=metadata,
        # Earlier blocks count towards the limits of the plan.
        budget=ComparisonBudget(
            max_calls=plan.max_calls if execute else None,
            max_cost_usd=plan.max_cost_usd if execute else None,
            calls=progress.calls,
            estimated_cost_usd=progress.cost_usd,
        ),
        avoid_cache=plan.cache_mode == CACHE_AVOID,
    )
    results = await runner.run(
        cases,
        str(args.output),
        execute=execute,
        run_label=mode,
        repetitions=last,
        run_location=plan.run_location,
        experiment=ExperimentBlock(
            plan_sha256=sha256,
            time_block=block,
            first_repetition=first,
            guard=ex.plan_guard(args.plan, sha256),
        ),
    )
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    print(f"time block {block!r}: {len(results)} new {mode} row(s) {counts}")
    print("Run the next block at another time of day, not right away.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(
            _draft(args) if args.command == "draft" else _check_or_run(args)
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
