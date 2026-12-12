"""M5: 합성 학습자 둘로 시맨틱 레이어 시연 (외부 호출·DB·실제 사용자 데이터 없음)."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from app.evaluation.semantic_layer_demo import (
    CURRENT_CONCEPT,
    PREREQUISITE_CONCEPT,
    SYNTHETIC_NOTICE,
    format_report,
    leaked_internal_values,
    learner_requests,
    run_demo,
)

ROOT = Path(__file__).resolve().parents[1]
WEAK, FAMILIAR = "선수 개념이 취약한 학습자", "선수 개념에 익숙한 학습자"


@pytest.fixture(scope="module")
def results():
    return {item.label: item for item in asyncio.run(run_demo())}


def test_same_question_and_scope_only_records_differ():
    requests = learner_requests()
    weak, familiar = requests[WEAK], requests[FAMILIAR]
    assert weak.question == familiar.question
    assert weak.knowledge_scope == familiar.knowledge_scope
    assert weak.verified_context == familiar.verified_context
    assert weak.context.concept_code == familiar.context.concept_code
    assert weak.personalized_context != familiar.personalized_context


def test_strategy_and_action_split_as_expected(results):
    weak, familiar = results[WEAK], results[FAMILIAR]
    assert weak.diagnosis == "KNOWLEDGE_GAP"
    assert weak.strategy.startswith("FOUNDATION_EXPLANATION_V1")
    assert familiar.diagnosis == "UNCERTAIN"
    assert familiar.strategy.startswith("DIAGNOSTIC_CHECK_V1")

    assert weak.action_type == familiar.action_type == "SOLVE_QUESTION"
    assert weak.action_concept == PREREQUISITE_CONCEPT
    assert familiar.action_concept == CURRENT_CONCEPT
    assert weak.action_question_id != familiar.action_question_id
    assert weak.action_priority == "HIGH"
    assert familiar.action_priority == "LOW"


def test_action_stays_inside_backend_candidates(results):
    requests = learner_requests()
    for label, result in results.items():
        allowed = {
            item.question_id for item in requests[label].eligible_question_candidates
        }
        assert result.action_question_id in allowed


def test_evidence_documents_do_not_depend_on_the_learner(results):
    weak, familiar = results[WEAK], results[FAMILIAR]
    assert weak.source_document_ids == familiar.source_document_ids == ["DOC-SYN-RATE"]
    assert weak.grounding_status == familiar.grounding_status == "GROUNDED"


def test_context_blocks_reflect_each_learner(results):
    weak, familiar = results[WEAK], results[FAMILIAR]
    assert weak.personalized_block and familiar.personalized_block
    assert "취약도=0.75" in weak.personalized_block
    assert "미확정 오개념 가설" in weak.personalized_block
    assert "미확정 오개념 가설" not in familiar.personalized_block
    assert "학습자숙련도=0.200" in weak.graph_block
    assert "학습자숙련도=0.900" in familiar.graph_block
    assert weak.personalized_block != familiar.personalized_block


def test_answer_body_has_no_scores_or_internal_codes(results):
    for result in results.values():
        assert result.leaks == []


def test_leak_check_catches_scores_and_codes():
    request = learner_requests()[WEAK]
    answer = (
        f"당신의 취약도는 0.75이고 {PREREQUISITE_CONCEPT} 개념이 약해요. "
        "FOUNDATION_EXPLANATION_V1 전략을 씁니다.\n[출처: DOC-SYN-RATE/DOC-SYN-RATE:1]"
    )
    leaks = leaked_internal_values(answer, request)
    assert PREREQUISITE_CONCEPT in leaks
    assert "0.75" in leaks
    assert "FOUNDATION_EXPLANATION_V1" in leaks
    assert "취약도" in leaks


def test_report_states_synthetic_fixtures(results):
    report = format_report(list(results.values()))
    assert SYNTHETIC_NOTICE in report
    assert "모의 모델" in report
    assert "같음" in report


def test_script_prints_report_offline():
    completed = subprocess.run(
        [sys.executable, "scripts/demo_semantic_layer.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert SYNTHETIC_NOTICE in completed.stdout
    assert "FOUNDATION_EXPLANATION_V1" in completed.stdout
