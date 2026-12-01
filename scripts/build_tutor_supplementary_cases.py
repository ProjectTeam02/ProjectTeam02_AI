#!/usr/bin/env python3
"""기존 튜터 평가셋에서 보충 사례 초안(PENDING_REVIEW)을 만든다. 외부 호출 없음.

    python scripts/build_tutor_supplementary_cases.py \
        --base data/evaluation/tutor_test_100.jsonl \
        --output data/evaluation/tutor_supplementary_draft_v1.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from app.evaluation.tutor_supplementary import (  # noqa: E402
    build_supplementary_cases,
    validate_supplementary_cases,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"{args.output} exists; pass --overwrite to replace drafts")
    with args.base.open(encoding="utf-8") as handle:
        base_rows = [json.loads(line) for line in handle if line.strip()]
    rows = build_supplementary_cases(base_rows)
    report = validate_supplementary_cases(rows)
    if not report["valid"]:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
