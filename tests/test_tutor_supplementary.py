"""T5-3 보충 사례 초안 테스트. 외부 호출 없음, 고정 픽스처만 사용."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from app.evaluation.tutor_dataset import SCENARIO_TYPE_COUNTS, TARGET_COUNT
from app.evaluation.tutor_supplementary import (
    CASES_PER_SCENARIO,
    SUPPLEMENTARY_SCENARIOS,
    build_supplementary_cases,
    validate_supplementary_cases,
)
from app.model_comparison.contracts import ComparisonCase
from app.rag.retrieval.query_rewriter import QueryRewriter


def base_rows(count: int = 20) -> list[dict]:
    rows = []
    for index in range(1, count + 1):
        rows.append(
            {
                "caseId": f"TUTOR-{index:03d}",
                "sourceIds": [f"doc-{index}"],
                "conceptCode": None,
                "conceptCodeStatus": "MISSING_CANONICAL_CURRICULUM",
                "difficulty": "easy",
                "scenarioType": "A_CONCEPT_EXPLANATION",
                "studentQuestion": "q",
                "learnerProfile": {"weaknessScore": 0.5},
                "conversationHistory": [],
                "approvedEvidence": [],
                "evidenceCandidates": [
                    {
                        "sourceId": f"doc-{index}",
                        "documentId": f"doc-{index}",
                        "chunkId": f"doc-{index}:0",
                        "content": (
                            f"용어{index}는 근거 문장{index}이다. 두 번째 문장이다."
                        ),
                    }
                ],
                "expectedConcepts": [f"용어{index}"],
                "goldStatus": "PENDING_REVIEW",
                "generation": {"method": "x"},
            }
        )
    # 다른 시나리오 행은 바탕 사례로 쓰지 않는다.
    rows.append({**rows[0], "caseId": "TUTOR-999", "scenarioType": "B_X"})
    return rows


def test_builds_six_pending_drafts_per_new_scenario():
    rows = build_supplementary_cases(base_rows())
    report = validate_supplementary_cases(rows)
    assert report["valid"], report["errors"]
    assert report["scenarioCounts"] == dict.fromkeys(
        SUPPLEMENTARY_SCENARIOS, CASES_PER_SCENARIO
    )
    assert report["goldStatusCounts"] == {"PENDING_REVIEW": 18}
    assert all(row["approvedEvidence"] == [] for row in rows)
    assert all(row["generation"]["labelSource"] == "agent_draft" for row in rows)
    assert len({row["baseCaseId"] for row in rows}) == 18
    assert "TUTOR-999" not in {row["baseCaseId"] for row in rows}


def test_build_is_deterministic():
    assert build_supplementary_cases(base_rows()) == build_supplementary_cases(
        base_rows()
    )


def test_tutor_turn_uses_evidence_sentence_verbatim_and_ends_with_citation():
    rows = build_supplementary_cases(base_rows())
    for row in rows:
        if row["scenarioType"] == "H_INVESTMENT_JUDGMENT":
            assert row["conversationHistory"] == []
            continue
        tutor = row["conversationHistory"][-1]["content"].splitlines()
        evidence = row["evidenceCandidates"][0]
        assert evidence["content"].startswith(tutor[0])
        assert tutor[1].endswith("?")
        assert tutor[2] == (f"[출처: {evidence['documentId']}/{evidence['chunkId']}]")


def test_too_few_base_rows_is_an_error():
    try:
        build_supplementary_cases(base_rows(10))
    except ValueError as exc:
        assert "need 18" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_validator_requires_reviewer_for_status_or_evidence_change():
    rows = build_supplementary_cases(base_rows())
    rows[0]["goldStatus"] = "INDEPENDENT_APPROVED"
    rows[1]["approvedEvidence"] = rows[1]["evidenceCandidates"]
    errors = validate_supplementary_cases(rows)["errors"]
    assert any("row 1 goldStatus" in item for item in errors)
    assert any("row 2 approvedEvidence" in item for item in errors)
    rows[0]["goldReview"] = {"reviewerId": "reviewer-a"}
    rows[1]["goldReview"] = {"reviewerId": "reviewer-a"}
    assert validate_supplementary_cases(rows)["valid"]


def test_base_dataset_distribution_is_unchanged():
    assert TARGET_COUNT == 100
    assert SCENARIO_TYPE_COUNTS == {
        "A_CONCEPT_EXPLANATION": 20,
        "B_MISCONCEPTION_DIAGNOSIS": 25,
        "C_PERSONALIZED_LEARNING": 25,
        "D_MULTITURN_CONTEXT": 20,
        "E_INSUFFICIENT_EVIDENCE": 10,
    }
    assert not set(SUPPLEMENTARY_SCENARIOS) & set(SCENARIO_TYPE_COUNTS)


def test_drafts_load_as_comparison_cases_and_trigger_follow_up_rewrite():
    rows = build_supplementary_cases(base_rows())
    reasons = {}
    for row in rows:
        case = ComparisonCase.from_dict(row)
        rewriter = QueryRewriter()
        asyncio.run(rewriter.rewrite(case.question, case.history))
        reasons.setdefault(row["scenarioType"], set()).add(
            rewriter.last_trace["reason"]
        )
    assert reasons["F_RE_EXPLANATION"] == {"re_explanation_request"}
    assert reasons["H_INVESTMENT_JUDGMENT"] == {"no_history"}


def test_script_refuses_to_overwrite_without_flag(tmp_path: Path):
    base = tmp_path / "base.jsonl"
    base.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in base_rows()),
        encoding="utf-8",
    )
    output = tmp_path / "drafts.jsonl"
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/build_tutor_supplementary_cases.py"
    )
    command = [
        sys.executable,
        str(script),
        "--base",
        str(base),
        "--output",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True)
    assert len(output.read_text(encoding="utf-8").splitlines()) == 18
    second = subprocess.run(command, capture_output=True, text=True)
    assert second.returncode != 0
    assert "exists" in second.stderr
