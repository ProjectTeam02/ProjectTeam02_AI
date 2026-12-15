"""M5: 합성 학습자 둘로 시맨틱 레이어 시연 (외부 호출·DB·실제 사용자 데이터 없음)."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.evaluation.semantic_layer_demo import (
    ACTION_REASON,
    CURRENT_CONCEPT,
    PREREQUISITE_CONCEPT,
    SYNTHETIC_NOTICE,
    CallLimitedLLM,
    build_live_llm,
    format_report,
    leaked_internal_values,
    learner_requests,
    max_live_calls,
    run_demo,
)
from scripts import demo_semantic_layer as cli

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


def test_report_opens_with_the_three_step_connection(results):
    lines = format_report(list(results.values())).splitlines()
    first = [line for line in lines[1:] if line][:4]
    assert first[0].startswith("1. 학습 기록 — ")
    assert "취약도 0.75" in first[0] and "취약도 0.1" in first[0]
    assert first[1].startswith("2. 달라진 설명 입력 — ")
    assert first[2].startswith("3. 달라진 복습 문항 — ")
    assert "통화량 문항" in first[2] and "기준금리 문항" in first[2]
    # 추천이 다른 이유는 백엔드 후보이지 AI의 판단이 아니다.
    assert first[3] == ACTION_REASON
    assert "백엔드가" in ACTION_REASON and "추천한 것이 아닙니다" in ACTION_REASON


def test_generated_strategy_is_not_claimed_to_shape_the_answer(results):
    for result in results.values():
        assert "교수 전략 참고" not in result.personalized_block
    assert "전략이 답변 프롬프트에 들어가지 않습니다" in format_report(
        list(results.values())
    )


# --- 실제 모델 경로 (모의 LLM으로 검사, 외부 호출 없음) ---------------------------

GROUNDED_WEAK = (
    "기준금리가 오르면 은행의 자금 조달 비용이 높아져 대출금리 상승 압력이 생겨요.\n"
    "[출처: 1]"
)
UNGROUNDED = "출처 없이 지어낸 문장이에요."


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def acomplete(self, prompt: str):
        self.prompts.append(prompt)
        reply = self.replies[len(self.prompts) - 1]
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply, raw=None)


def run_live(replies, max_calls=4):
    fake = FakeLLM(replies)
    llm = CallLimitedLLM(fake, max_calls)
    return asyncio.run(run_demo(llm)), llm, fake


def test_live_answers_pass_the_same_checks_and_are_shown_as_returned():
    leaking = GROUNDED_WEAK.replace("생겨요.", "생겨요. 취약도는 0.75예요.")
    (weak, familiar), llm, fake = run_live([leaking, UNGROUNDED])
    assert llm.calls == 2
    assert "취약도=0.75" in fake.prompts[0] and "취약도=0.1" in fake.prompts[1]

    assert weak.grounding_status == "GROUNDED"
    assert {"0.75", "취약도"} <= set(weak.leaks)
    assert familiar.grounding_status == "INSUFFICIENT"
    # 보류돼도 검색된 근거는 같다.
    assert weak.source_document_ids == familiar.source_document_ids == ["DOC-SYN-RATE"]

    report = format_report([weak, familiar], live=True)
    assert "자금 조달 비용이 높아져" in report and "취약도는 0.75예요." in report
    assert "**보류** — " in report
    assert UNGROUNDED not in report
    assert "모의 모델" not in report
    assert "가를 수 없습니다" in report


def test_live_call_limit_covers_pipeline_retries():
    settings = Settings(_env_file=None)
    failing = [RuntimeError("synthetic provider failure")] * 10
    (weak, familiar), llm, fake = run_live(failing, max_calls=10)
    assert len(fake.prompts) == llm.calls == max_live_calls(settings)
    for result in (weak, familiar):
        assert result.grounding_status == "실패(GenerationError)"
        assert result.answer == ""
    report = format_report([weak, familiar], live=True)
    assert "답변 없음" in report and "검사할 답변 없음" in report

    _, llm, fake = run_live(failing, max_calls=3)
    assert len(fake.prompts) == llm.calls == 3


def test_live_client_has_no_uncounted_retries_or_fallback():
    settings = Settings(
        _env_file=None,
        llm_provider="openrouter",
        llm_model="synthetic/model",
        openrouter_api_key="sk-or-v1-fake",
        tutor_fallback_enabled=True,
        tutor_fallback_llm_model="synthetic/other",
    )
    llm = build_live_llm(settings, 4)
    assert llm.inner.max_retries == 0
    assert llm.model_id == "synthetic/model"


@pytest.mark.parametrize("extra", [[], ["--max-calls", "1"]])
def test_cli_execute_needs_a_call_limit(extra, monkeypatch):
    def unexpected(*args):
        raise AssertionError("no model may be built")

    monkeypatch.setattr(cli, "build_live_llm", unexpected)
    with pytest.raises(SystemExit, match="--max-calls of at least 2"):
        cli.main(["--execute", *extra])
