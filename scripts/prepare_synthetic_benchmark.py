#!/usr/bin/env python3
"""Fix citation-unsafe IDs in the synthetic tutor benchmark and write a new version.

The synthetic benchmark (data/evaluation/synthetic_tutor_benchmark_v1.jsonl,
git-ignored, SYNTHETIC_NOT_CANONICAL) stores evidence chunk IDs as
``<documentId>/chunk-NNNN``. Answers cite evidence as
``[출처: <documentId>/<chunkId>]``, so the full key becomes
``SYN-EVID-001/SYN-EVID-001/chunk-0000``. Models naturally shorten it to
``SYN-EVID-001/chunk-0000``, which CitationValidator correctly treats as an
unknown chunk, and the answer is replaced by the insufficient-evidence text.

This script never edits the input file. It writes a new version where each
chunk ID drops the duplicated ``<documentId>/`` prefix, then validates that no
document ID contains ``/`` and no chunk ID repeats its document ID.

``--emit-corpus`` additionally copies ``syntheticEvidence`` to ``corpus`` so
scripts/compare_tutor_models.py can run the cases. That is only for non-Gold
operational smoke runs (latency, cost, citation-format adherence); the cases
stay SYNTHETIC_NOT_CANONICAL and are not approved evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

EVIDENCE_KEY = "syntheticEvidence"


def fix_chunk_id(document_id: str, chunk_id: str) -> str:
    prefix = f"{document_id}/"
    return chunk_id[len(prefix):] if chunk_id.startswith(prefix) else chunk_id


def citation_problems(document_id: str, chunk_id: str) -> list[str]:
    problems = []
    if not document_id or "/" in document_id:
        problems.append(f"documentId must be non-empty without '/': {document_id!r}")
    if not chunk_id:
        problems.append(f"chunkId is empty for {document_id!r}")
    elif chunk_id.startswith(f"{document_id}/"):
        problems.append(f"chunkId repeats its documentId: {chunk_id!r}")
    return problems


def convert_case(
    case: dict[str, Any], *, version: str, emit_corpus: bool
) -> tuple[dict[str, Any], int]:
    fixed = dict(case)
    changed = 0
    evidence = []
    for item in case.get(EVIDENCE_KEY) or []:
        item = dict(item)
        document_id = str(item.get("documentId", ""))
        new_chunk = fix_chunk_id(document_id, str(item.get("chunkId", "")))
        if new_chunk != item.get("chunkId"):
            changed += 1
        item["chunkId"] = new_chunk
        problems = citation_problems(document_id, new_chunk)
        if problems:
            raise ValueError(f"{case.get('caseId')}: " + "; ".join(problems))
        evidence.append(item)
    fixed[EVIDENCE_KEY] = evidence
    fixed["datasetVersion"] = version
    if emit_corpus:
        fixed["corpus"] = evidence
    return fixed, changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", default="synthetic-tutor-benchmark-v1.1")
    parser.add_argument("--emit-corpus", action="store_true")
    args = parser.parse_args(argv)
    if args.output.resolve() == args.input.resolve():
        parser.error("output must differ from input; the source file is never edited")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    cases = changed = 0
    lines = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fixed, count = convert_case(
            json.loads(line), version=args.version, emit_corpus=args.emit_corpus
        )
        lines.append(json.dumps(fixed, ensure_ascii=False))
        cases += 1
        changed += count
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {cases} case(s), fixed {changed} chunk ID(s) -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
