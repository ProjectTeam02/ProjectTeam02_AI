#!/usr/bin/env python3
"""Create an evidence-gated model selection record; never select from gaps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from app.evaluation.model_selection import (  # noqa: E402
    analyze_model_selection,
    read_jsonl,
    render_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    evaluation = ROOT / "data" / "evaluation"
    parser.add_argument(
        "--dataset", type=Path, default=evaluation / "tutor_test_100.jsonl"
    )
    parser.add_argument(
        "--comparison", type=Path, default=evaluation / "tutor_model_results.jsonl"
    )
    parser.add_argument(
        "--quality", type=Path, default=evaluation / "tutor_quality_results.jsonl"
    )
    parser.add_argument(
        "--human-review",
        type=Path,
        default=evaluation / "tutor_human_review_anonymous.jsonl",
    )
    parser.add_argument(
        "--context", type=Path, default=evaluation / "tutor_context_abc_results.jsonl"
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=ROOT / "reports" / "model_selection_record.json",
    )
    parser.add_argument(
        "--report", type=Path, default=ROOT / "reports" / "model_selection_report.md"
    )
    parser.add_argument(
        "--planned-repetitions",
        type=int,
        default=None,
        help=(
            "repetitions per case that the live run was planned with; without it "
            "the highest repetition found in the rows is used and recorded"
        ),
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="print the record without writing --json-output/--report",
    )
    return parser


INPUT_OPTIONS = ("comparison", "quality", "dataset", "human_review", "context")


def _analyze(args: argparse.Namespace) -> dict:
    return analyze_model_selection(
        comparison_rows=read_jsonl(args.comparison),
        quality_rows=read_jsonl(args.quality),
        dataset_rows=read_jsonl(args.dataset),
        human_review_rows=read_jsonl(args.human_review),
        context_rows=read_jsonl(args.context),
        planned_repetitions=args.planned_repetitions,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = {name: getattr(args, name) for name in INPUT_OPTIONS}
    missing = [name for name, path in paths.items() if not path.is_file()]
    for name in missing:
        option = "--" + name.replace("_", "-")
        print(f"warning: {option} not found: {paths[name]}", file=sys.stderr)
    try:
        record = _analyze(args)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.report_only:
        return 0
    if len(missing) == len(INPUT_OPTIONS):
        # data/ is git-ignored, so a fresh clone, worktree or CI has none of the
        # inputs. Writing then would replace the committed reports with an
        # all-zero record. Refuse instead of silently erasing evidence.
        print(
            "error: no input file was found; reports were not written. "
            "Pass input paths or use --report-only.",
            file=sys.stderr,
        )
        return 2
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(record), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
