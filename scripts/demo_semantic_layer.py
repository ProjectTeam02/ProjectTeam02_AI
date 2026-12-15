#!/usr/bin/env python3
"""Show how learning records change tutor context, strategy and next action.

Uses synthetic learners and synthetic approved documents. The default is a mock
generator: no network, no database, no real user data. The logic lives in
``app/evaluation/semantic_layer_demo.py``; this script only prints it.

    .venv/bin/python scripts/demo_semantic_layer.py

    # Real tutor model, one answer per learner: only after approval
    .venv/bin/python scripts/demo_semantic_layer.py --execute --max-calls N
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.core.exceptions import ConfigurationError
from app.evaluation.semantic_layer_demo import (
    build_live_llm,
    format_report,
    learner_requests,
    max_live_calls,
    run_demo,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--execute", action="store_true", help="call the configured tutor model"
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="hard limit on provider calls, retries included (with --execute)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.execute:
        print(format_report(asyncio.run(run_demo())))
        return 0

    settings = get_settings()
    learners = len(learner_requests())
    if args.max_calls is None or args.max_calls < learners:
        raise SystemExit(
            f"--execute needs --max-calls of at least {learners} (one per learner); "
            f"with retries this demo makes at most {max_live_calls(settings)} calls"
        )
    try:
        llm = build_live_llm(settings, args.max_calls)
    except (ConfigurationError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(format_report(asyncio.run(run_demo(llm)), live=True))
    print(f"\n모델: {llm.model_id}, 실제 호출 {llm.calls}회 (상한 {llm.max_calls}회)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
