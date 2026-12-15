#!/usr/bin/env python3
"""Human-first review queue and evaluation for the question validator (QV).

Run in this order. Every file stays local under data/ (git-ignored).

    # 1. Build the queue from a person-supplied sample file and its evidence
    .venv/bin/python scripts/qv_review.py build-queue \\
      --items SAMPLE.jsonl --evidence EVIDENCE.jsonl

    # 2. Each reviewer fills a template and records it (two different people)
    .venv/bin/python scripts/qv_review.py template --queue-id Q-xxxx-O > a.json
    .venv/bin/python scripts/qv_review.py review --queue-id Q-xxxx-O \\
      --reviewer-id reviewer-a --answers a.json

    # 3. After two reviews, record the adjudicated values
    .venv/bin/python scripts/qv_review.py adjudicate --queue-id Q-xxxx-O \\
      --adjudicator-id adjudicator --answers final.json

    # 4. Progress, QV run (external call: only with approval), evaluation
    .venv/bin/python scripts/qv_review.py status
    .venv/bin/python scripts/qv_review.py run-qv            # dry run: call count
    .venv/bin/python scripts/qv_review.py run-qv --execute --max-calls N
    .venv/bin/python scripts/qv_review.py evaluate

No review value is filled in by this tool. Status is projected from events.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation import qv_review

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DIR = ROOT / "data/evaluation/qv_review"
DEFAULT_QUEUE = DEFAULT_DIR / "queue.jsonl"
DEFAULT_EVENTS = DEFAULT_DIR / "review_events.jsonl"
DEFAULT_QV_RESULTS = DEFAULT_DIR / "qv_results.jsonl"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-queue", help="create the review queue (PENDING)")
    build.add_argument("--items", type=Path, required=True)
    build.add_argument("--evidence", type=Path, required=True)
    build.add_argument("--output", type=Path, default=DEFAULT_QUEUE)
    build.add_argument(
        "--mutation",
        action="append",
        choices=qv_review.MUTATION_TYPES,
        help="only these rule-based defect drafts (default: all)",
    )
    build.add_argument("--no-mutations", action="store_true")

    for name, help_text in (
        ("template", "print an empty answers JSON for one row"),
        ("review", "record one reviewer's judgement"),
        ("adjudicate", "record the adjudicated judgement after two reviews"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
        command.add_argument("--queue-id", required=True)
        if name != "template":
            command.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
            command.add_argument("--answers", type=Path, required=True)
        if name == "review":
            command.add_argument("--reviewer-id", required=True)
        if name == "adjudicate":
            command.add_argument("--adjudicator-id", required=True)

    status = sub.add_parser("status", help="row status counts")
    status.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    status.add_argument("--events", type=Path, default=DEFAULT_EVENTS)

    run = sub.add_parser("run-qv", help="run QV on every row (external LLM call)")
    run.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    run.add_argument("--output", type=Path, default=DEFAULT_QV_RESULTS)
    run.add_argument("--execute", action="store_true")
    run.add_argument("--max-calls", type=int, default=None)

    evaluate = sub.add_parser("evaluate", help="compare QV with adjudicated rows")
    evaluate.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    evaluate.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    evaluate.add_argument("--qv-results", type=Path, default=DEFAULT_QV_RESULTS)
    evaluate.add_argument("--json-output", type=Path, default=None)
    return parser


def _rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"queue not found: {path} (run build-queue first)")
    return qv_review.read_records(path)


def _events(path: Path) -> list[dict]:
    return qv_review.read_records(path) if path.is_file() else []


def _row(rows: list[dict], queue_id: str) -> dict:
    for row in rows:
        if row["queueId"] == queue_id:
            return row
    raise SystemExit(f"unknown queueId: {queue_id}")


def _template(row: dict) -> dict:
    template = {field: None for field in qv_review.CHECK_FIELDS}
    template.update(
        {
            "expectedDecision": None,
            "defectTypes": [],
            "correctAnswerIndex": None,
            "evidenceQuotes": [{"sourceId": None, "quote": None}],
            "notes": "",
            "_allowed": {
                "checks": sorted(qv_review.CHECK_VALUES),
                "expectedDecision": sorted(qv_review.DECISIONS),
                "defectTypes": sorted(qv_review.DEFECT_TYPES),
                "sourceIds": [source["sourceId"] for source in row["evidence"]],
            },
        }
    )
    if row["kind"] == qv_review.KIND_MUTANT:
        template["defectConfirmed"] = None
    return template


def _answers(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit("answers must be a JSON object")
    value.pop("_allowed", None)
    return value


class _CallLimitedLLM:
    def __init__(self, inner, max_calls: int):
        self.inner = inner
        self.max_calls = max_calls
        self.calls = 0
        self.last_usage: dict | None = None

    async def complete_json(self, **kwargs):
        self.last_usage = None
        if self.calls >= self.max_calls:
            raise RuntimeError("maximum QV calls reached")
        self.calls += 1
        try:
            return await self.inner.complete_json(**kwargs)
        finally:
            self.last_usage = getattr(self.inner, "last_usage", None)


def _build_live_service(max_calls: int):
    from app.core.config import get_settings
    from app.question_generation.llm import OpenAICompatibleJsonLLM
    from app.question_generation.service import QuestionGenerationService

    settings = get_settings().for_question_generation()
    return QuestionGenerationService(
        settings=settings,
        llm=_CallLimitedLLM(OpenAICompatibleJsonLLM(settings), max_calls),
    )


def run(args: argparse.Namespace) -> int:
    if args.command == "build-queue":
        items = qv_review.load_sample_items(args.items)
        evidence = qv_review.load_evidence(args.evidence)
        mutations = [] if args.no_mutations else args.mutation
        rows, summary = qv_review.build_queue(
            items,
            evidence,
            source_file_sha256=hashlib.sha256(args.items.read_bytes()).hexdigest(),
            mutation_types=mutations,
        )
        qv_review.write_jsonl_new(args.output, rows)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"queue: {args.output}")
        return 0

    if args.command == "template":
        row = _row(_rows(args.queue), args.queue_id)
        print(json.dumps(_template(row), ensure_ascii=False, indent=2))
        return 0

    if args.command in {"review", "adjudicate"}:
        row = _row(_rows(args.queue), args.queue_id)
        values = _answers(args.answers)
        try:
            if args.command == "review":
                event = qv_review.create_review_event(row, args.reviewer_id, values)
            else:
                event = qv_review.create_adjudication_event(
                    row, args.adjudicator_id, values, _events(args.events)
                )
        except ValueError as exc:
            raise SystemExit(f"not recorded: {exc}") from exc
        qv_review.append_event(args.events, event)
        print(f"recorded {event['eventType']} for {row['queueId']}")
        return 0

    if args.command == "status":
        summary = qv_review.queue_status(_rows(args.queue), _events(args.events))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "run-qv":
        rows = _rows(args.queue)
        if not args.execute:
            print(
                f"dry run: QV would be called {len(rows)} time(s) "
                f"(one per queue row, no retries). Add --execute --max-calls N "
                "only after approval."
            )
            return 0
        if args.max_calls is None or args.max_calls < len(rows):
            raise SystemExit(
                f"--max-calls must be given and at least {len(rows)} (rows in queue)"
            )
        if args.output.exists():
            raise SystemExit(f"output exists, use a new path: {args.output}")
        service = _build_live_service(args.max_calls)
        results = asyncio.run(qv_review.run_qv(rows, service))
        qv_review.write_jsonl_new(args.output, results)
        failed = sum(result["decision"] is None for result in results)
        print(f"QV results: {len(results)} row(s), {failed} without a decision")
        print(f"results: {args.output}")
        return 0

    if args.command == "evaluate":
        qv_results = (
            qv_review.read_records(args.qv_results) if args.qv_results.is_file() else []
        )
        report = qv_review.evaluate_qv(
            _rows(args.queue), _events(args.events), qv_results
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.json_output is not None:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return 0
    raise SystemExit(f"unknown command: {args.command}")


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
