#!/usr/bin/env python3
"""Compare the fixed OpenRouter tutor models using a JSONL case set.

The default mode is deterministic and offline. Add ``--execute`` only for an
explicit live OpenRouter run; the key is read from ``OPENROUTER_API_KEY``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Allow the documented ``python scripts/compare_tutor_models.py`` invocation
# to import the application package from the repository root.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.evaluation.tutor_gold import validate_tutor_gold
from app.model_comparison.catalog import select_models, with_production_baseline
from app.model_comparison.io import load_cases, write_template
from app.model_comparison.openrouter_catalog import OpenRouterCatalogClient
from app.model_comparison.routing import parse_pins, pinned_specs
from app.model_comparison.runner import ComparisonBudget, ModelComparisonRunner
from scripts.validate_tutor_gold import read_jsonl


def _apply_pins(specs, pins, metadata):
    try:
        return pinned_specs(specs, pins, metadata)
    except ValueError as exc:
        raise SystemExit(f"--pin: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", help="input cases JSONL")
    parser.add_argument(
        "--output",
        default="reports/model_comparison/results.jsonl",
        help="append-only result JSONL path",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="enable real OpenRouter calls; disabled by default",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="restrict the run to one or more catalog model IDs",
    )
    parser.add_argument(
        "--include-production-baseline",
        action="store_true",
        help=(
            "also run the tutor model configured in Settings (TUTOR_LLM_MODEL, "
            "else LLM_MODEL) as a non-candidate baseline; cost stays null unless "
            "the live OpenRouter catalog reports its prices"
        ),
    )
    parser.add_argument(
        "--pin",
        action="append",
        dest="pins",
        metavar="MODEL=PROVIDER_SLUG",
        help=(
            "PINNED run: send MODEL only to this OpenRouter endpoint, without "
            "fallbacks; repeatable, and only pinned combinations run. Slugs are the "
            "provider 'tag' values from scripts/refresh_openrouter_catalog.py. "
            "Without --pin the run is AUTO, like production"
        ),
    )
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help=(
            "run every case this many times per model; models are interleaved "
            "and each repetition is resumed separately (default: 1)"
        ),
    )
    parser.add_argument(
        "--run-location",
        default=None,
        help=(
            "label for where this run executes, written to every row as given "
            "(e.g. dev-laptop-seoul, ec2-same-region). Required with --execute; "
            "never inferred"
        ),
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="maximum provider attempts, including bounded retries",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=1.0,
        help="hard estimated cost ceiling for live calls (default: 1.0)",
    )
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument(
        "--min-interval-ms",
        type=float,
        default=0.0,
        help="minimum delay between provider attempts",
    )
    parser.add_argument(
        "--catalog-output",
        type=Path,
        default=Path("reports/model_comparison/openrouter_catalog.json"),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="rerun rows already completed in the same mode",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "run a small operational smoke batch without treating it as final "
            "Gold evaluation"
        ),
    )
    parser.add_argument(
        "--stage",
        choices=("mock", "live_smoke", "interim", "final"),
        default=None,
        help=(
            "evaluation workflow stage; live_smoke is non-Gold, interim uses only "
            "independently approved subset, final requires the complete Gold set"
        ),
    )
    parser.add_argument(
        "--init-template",
        metavar="PATH",
        help="create a fillable template instead of running a batch",
    )
    parser.add_argument("--count", type=int, default=100)
    return parser


async def run(args: argparse.Namespace) -> int:
    if args.init_template:
        write_template(args.init_template, args.count)
        print(f"created {args.count} case template rows: {args.init_template}")
        return 0
    if not args.input:
        raise SystemExit("input JSONL is required unless --init-template is used")
    if args.max_cases is not None and args.max_cases <= 0:
        raise SystemExit("--max-cases must be greater than zero")
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1")
    run_location = (args.run_location or "").strip() or None
    if args.execute and run_location is None:
        raise SystemExit(
            "--run-location is required with --execute; give a label for where "
            "this run executes (it is recorded, not inferred)"
        )
    if args.max_calls is not None and args.max_calls <= 0:
        raise SystemExit("--max-calls must be greater than zero")
    if args.max_cost_usd <= 0:
        raise SystemExit("--max-cost-usd must be greater than zero")
    if args.max_retries < 0:
        raise SystemExit("--max-retries must not be negative")
    if args.min_interval_ms < 0:
        raise SystemExit("--min-interval-ms must not be negative")
    if args.smoke_test and args.stage not in {None, "live_smoke"}:
        raise SystemExit("--smoke-test and --stage cannot select different stages")
    stage = args.stage or ("final" if args.execute else "mock")
    if args.smoke_test:
        stage = "live_smoke"
    if stage in {"live_smoke", "interim", "final"} and not args.execute:
        raise SystemExit(f"--stage {stage} requires explicit --execute")
    if stage in {"interim", "final"}:
        validation, _ = validate_tutor_gold(
            read_jsonl(Path(args.input)),
            require_full_dataset=stage == "final",
        )
        if not validation["readyForScoring"]:
            raise SystemExit(
                f"Gold is not ready for {stage}; run scripts/tutor_gold_workflow.py "
                "and complete the required human adjudication"
            )
    cases = load_cases(args.input)
    if args.pins and args.models:
        raise SystemExit("--pin already names the models; do not combine with --model")
    try:
        pins = parse_pins(args.pins or [])
    except ValueError as exc:
        raise SystemExit(f"--pin: {exc}") from exc
    specs = select_models(args.models)
    if args.include_production_baseline:
        try:
            specs = with_production_baseline(specs, get_settings())
        except ValueError as exc:
            raise SystemExit(f"production baseline: {exc}") from exc
        print(f"production baseline model (from Settings): {specs[0].model_id}")
    if pins:
        # Checks the model IDs before any network access.
        unresolved = _apply_pins(specs, pins, None)
        pinned_ids = {spec.model_id for spec in unresolved}
        if args.include_production_baseline and specs[0].model_id not in pinned_ids:
            raise SystemExit(f"--pin: no provider given for {specs[0].model_id}")
        specs = tuple(spec for spec in specs if spec.model_id in pinned_ids)
    metadata = {}
    if args.execute:
        try:
            metadata = await OpenRouterCatalogClient().fetch(
                [spec.model_id for spec in specs]
            )
        except Exception as exc:
            raise SystemExit(
                f"OpenRouter catalog lookup failed: {type(exc).__name__}"
            ) from exc
        args.catalog_output.parent.mkdir(parents=True, exist_ok=True)
        args.catalog_output.write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "models": {
                        model_id: item.as_dict()
                        for model_id, item in metadata.items()
                    },
                    "noAutomaticReplacement": True,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if pins:
        specs = _apply_pins(specs, pins, metadata if args.execute else None)
        for spec in specs:
            print(f"pinned: {spec.model_id} -> {spec.provider.slug}")
            if spec.provider.unlisted_parameters:
                print(
                    "  warning: the catalog does not list "
                    f"{', '.join(spec.provider.unlisted_parameters)} for this "
                    "endpoint; a 404 is recorded as a condition that is not met"
                )
    max_cases = args.max_cases
    if stage == "live_smoke" and max_cases is None:
        max_cases = 1
    call_limit = args.max_calls
    if call_limit is None:
        call_limit = len(specs) * (max_cases or len(cases)) * args.repeat
    budget = ComparisonBudget(
        max_calls=call_limit if args.execute else None,
        max_cost_usd=args.max_cost_usd if args.execute else None,
        max_retries=max(0, args.max_retries),
        min_interval_seconds=max(0.0, args.min_interval_ms / 1000),
    )
    runner = ModelComparisonRunner(
        model_specs=specs, model_metadata=metadata, budget=budget
    )
    results = await runner.run(
        cases,
        args.output,
        execute=args.execute,
        resume=not args.no_resume,
        max_cases=max_cases,
        run_label=stage,
        repetitions=args.repeat,
        run_location=run_location,
    )
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    print(
        f"completed {len(results)} new {stage} result(s) for "
        f"{len(specs)} model(s); {counts or 'all rows already complete'}"
    )
    print(f"results: {Path(args.output)}")
    return 0


def main() -> int:
    return asyncio.run(run(build_parser().parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
