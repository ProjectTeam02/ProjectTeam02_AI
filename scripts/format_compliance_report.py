"""모델 비교 결과 JSONL의 형식 준수 지표를 (prompt_version, model_id)별로 출력한다.

외부 호출 없음. 출력에는 건수와 비율만 있고 답변 원문은 없다.

    python scripts/format_compliance_report.py RESULTS.jsonl [RESULTS2.jsonl ...] \
        --cases data/evaluation/tutor_test_100.jsonl --output report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation.format_compliance import summarize


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--cases", type=Path, help="case JSONL for internal IDs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    cases = {}
    if args.cases:
        for case in _read_jsonl(args.cases):
            case_id = case.get("case_id") or case.get("caseId")
            if case_id:
                cases[str(case_id)] = case

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in args.results:
        for row in _read_jsonl(path):
            key = (str(row.get("prompt_version")), str(row.get("model_id")))
            groups[key].append(row)

    report = {
        "cases_file": str(args.cases) if args.cases else None,
        "groups": [
            {"prompt_version": version, "model_id": model, **summarize(rows, cases)}
            for (version, model), rows in sorted(groups.items())
        ],
    }
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
