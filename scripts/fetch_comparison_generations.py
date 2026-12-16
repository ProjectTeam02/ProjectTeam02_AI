#!/usr/bin/env python3
"""Look up billed cost and provider attempts of finished comparison calls.

Reads ``conditions.generation_id`` from comparison result files and asks
OpenRouter's generation endpoint about each one. It does not call a model. Run it
after a measurement, never during one: without ``--execute`` it only counts.

    .venv/bin/python scripts/fetch_comparison_generations.py \\
      reports/model_comparison/run.jsonl \\
      --output reports/model_comparison/run_generations.jsonl --execute

Billed cost stays in this file. It is never mixed with the catalog-price estimate
in the result rows.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.model_comparison.io import record_repetition
from app.model_comparison.openrouter_catalog import OpenRouterCatalogClient

# Copied as returned. Other fields (user agent, app and user IDs) are dropped.
_FIELDS = (
    "provider_name",
    "service_tier",
    "streamed",
    "cancelled",
    "finish_reason",
    "native_finish_reason",
    "latency",
    "generation_time",
    "moderation_latency",
    "native_tokens_prompt",
    "native_tokens_completion",
    "native_tokens_reasoning",
    "native_tokens_cached",
    "cache_discount",
    "is_byok",
    "upstream_inference_cost",
)
_ATTEMPT_FIELDS = ("provider_name", "status", "latency", "is_byok")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def pending_generations(
    rows: list[dict[str, Any]], done: set[str]
) -> list[dict[str, Any]]:
    """One entry per generation ID that has not been fetched yet."""
    pending: dict[str, dict[str, Any]] = {}
    for row in rows:
        conditions = row.get("conditions") or {}
        generation_id = conditions.get("generation_id")
        if not generation_id or generation_id in done:
            continue
        pending[generation_id] = {
            "generation_id": generation_id,
            "case_id": row.get("case_id"),
            "model_id": row.get("model_id"),
            "repetition": record_repetition(row),
            "routing_mode": conditions.get("routing_mode"),
            "requested_provider": conditions.get("requested_provider"),
        }
    return list(pending.values())


def generation_record(
    entry: dict[str, Any], payload: dict[str, Any] | None
) -> dict[str, Any]:
    data = (payload or {}).get("data")
    if not isinstance(data, dict):
        return {**entry, "status": "error", "error": "INVALID_RESPONSE"}
    attempts = data.get("provider_responses")
    return {
        **entry,
        "status": "ok",
        "billed_cost_usd": data.get("total_cost"),
        "provider_attempts": (
            [{key: item.get(key) for key in _ATTEMPT_FIELDS} for item in attempts]
            if isinstance(attempts, list)
            else None
        ),
        "generation": {key: data.get(key) for key in _FIELDS},
    }


async def fetch_all(
    entries: list[dict[str, Any]], client: OpenRouterCatalogClient, output: Path
) -> int:
    """Append one record per lookup; return the number that failed."""
    failed = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        for entry in entries:
            try:
                payload = await client.fetch_generation(entry["generation_id"])
                record = generation_record(entry, payload)
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                record = {**entry, "status": "error", "error": f"HTTP_{code}"}
            except (httpx.HTTPError, ValueError) as exc:
                record = {**entry, "status": "error", "error": type(exc).__name__}
            failed += record["status"] != "ok"
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            if record.get("error") in {"HTTP_401", "HTTP_403", "HTTP_429"}:
                # The next lookup would end the same way. Rerun to continue.
                print(f"stopped: {record['error']}", file=sys.stderr)
                break
    return failed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--execute", action="store_true", help="send the lookups; default only counts"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.output.resolve() in {path.resolve() for path in args.results}:
        raise SystemExit("--output must not be a result file")
    rows = [row for path in args.results for row in read_jsonl(path)]
    done = set()
    if args.output.is_file():
        done = {
            record["generation_id"]
            for record in read_jsonl(args.output)
            if record.get("status") == "ok"
        }
    entries = pending_generations(rows, done)
    called = sum(
        (row.get("conditions") or {}).get("retry_count") is not None for row in rows
    )
    print(
        f"{len(entries)} generation(s) to look up; {len(done)} already fetched; "
        f"{called} called row(s) in the input"
    )
    if not args.execute or not entries:
        return 0
    api_key = get_settings().openrouter_api_key
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is required with --execute")
    client = OpenRouterCatalogClient(api_key=api_key)
    failed = asyncio.run(fetch_all(entries, client, args.output))
    print(f"failed lookups: {failed}; records: {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
