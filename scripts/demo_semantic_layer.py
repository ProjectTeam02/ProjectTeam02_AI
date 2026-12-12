#!/usr/bin/env python3
"""Show how learning records change tutor context, strategy and next action.

Uses synthetic learners, synthetic approved documents and a mock generator.
No network, no database, no real user data. The logic lives in
``app/evaluation/semantic_layer_demo.py``; this script only prints it.

    .venv/bin/python scripts/demo_semantic_layer.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation.semantic_layer_demo import format_report, run_demo


def main() -> int:
    print(format_report(asyncio.run(run_demo())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
