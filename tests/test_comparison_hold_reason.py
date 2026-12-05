# 파일 역할: 비교 실행기 결과 행의 보류 사유와 형식 리포트의 사유별 건수를 검증합니다.
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.evaluation.format_compliance import summarize
from app.model_comparison.catalog import MODEL_SPECS
from app.model_comparison.contracts import ComparisonCase
from app.model_comparison.runner import ModelComparisonRunner
from app.rag.retrieval.types import RetrievedDocument


def _case(case_id: str, corpus: list[RetrievedDocument]) -> ComparisonCase:
    return ComparisonCase(case_id=case_id, question="GDP가 뭐야?", corpus=corpus)


GDP = RetrievedDocument(
    content="GDP는 일정 기간 한 나라 안에서 생산된 최종 재화와 서비스의 가치다.",
    source="approved-test",
    document_id="DOC-1",
    chunk_id="DOC-1:1",
    title="GDP 기초",
)


@pytest.mark.asyncio
async def test_rows_carry_hold_reason_and_truncation(tmp_path: Path):
    output = tmp_path / "results.jsonl"
    runner = ModelComparisonRunner(
        settings=Settings(_env_file=None), model_specs=MODEL_SPECS[:1]
    )
    results = await runner.run(
        [_case("WITH-EVIDENCE", [GDP]), _case("NO-EVIDENCE", [])], str(output)
    )
    by_case = {result.case_id: result for result in results}
    assert by_case["NO-EVIDENCE"].status == "no_evidence"
    assert by_case["NO-EVIDENCE"].grounding["hold_reason"] == "NO_EVIDENCE"
    assert by_case["NO-EVIDENCE"].output_truncated is None
    assert by_case["WITH-EVIDENCE"].grounding["hold_reason"] in {
        "NONE",
        "CITATION_MISSING",
        "CITATION_UNREADABLE",
        "CITATION_UNKNOWN_ID",
        "CITATION_NOT_APPROVED",
        "OVERLAP_INSUFFICIENT",
    }
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    for row in rows:
        assert set(row["grounding"]) >= {"hold_reason", "citation_parsed_count"}
        assert "output_truncated" in row
        # 결과 행의 grounding에는 답변이나 ID 문자열이 없다.
        assert "DOC-1" not in json.dumps(row["grounding"])


def test_summary_counts_hold_reasons_and_marks_old_rows():
    rows = [
        {"status": "smoke_ok", "answer": "a", "grounding_status": "INSUFFICIENT",
         "grounding": {"hold_reason": "CITATION_UNKNOWN_ID"},
         "output_truncated": True},
        {"status": "smoke_ok", "answer": "a", "grounding_status": "INSUFFICIENT",
         "grounding": {"hold_reason": "CITATION_UNKNOWN_ID"},
         "output_truncated": False},
        {"status": "no_evidence", "answer": "a", "grounding_status": "INSUFFICIENT",
         "grounding": {"hold_reason": "NO_EVIDENCE"}},
        {"status": "smoke_ok", "answer": "a", "grounding_status": "INSUFFICIENT"},
        {"status": "error", "answer": None},
    ]
    summary = summarize(rows)
    assert summary["hold_reason_counts"] == {
        "CITATION_UNKNOWN_ID": 2,
        "NO_EVIDENCE": 1,
        "UNRECORDED": 1,
    }
    assert summary["output_truncated_count"] == 1
    assert summary["hold_count"] == 4
