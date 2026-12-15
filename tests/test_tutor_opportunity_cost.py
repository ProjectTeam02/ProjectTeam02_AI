"""시연 중 나타난 기회비용 정의 모순을 고정 근거와 모의 모델로 재현한다."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.rag.generation.answer_generator import AnswerGenerator
from app.rag.grounding.citation_validator import CitationValidator
from app.rag.memory.context_builder import ContextBuilder
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.retriever import InMemoryRetriever, Retriever
from app.rag.retrieval.types import RetrievedDocument

QUESTION = (
    "기회비용에서 포기한 대안이 두 개일 때, 왜 둘의 가치를 더하지 않는지 "
    "간단한 예로 설명해 줘."
)
EVIDENCE = RetrievedDocument(
    document_id="cost",
    chunk_id="cost-1",
    source="fixture",
    content=(
        "기회비용은 선택하지 않은 것 중 실제로 가능했던 최선의 대안에서 "
        "얻을 수 있었던 가치다. 동시에 두 가지를 할 수 없었다면 "
        "두 대안의 가치를 더하지 않는다. 자전거 타기, 요리 연습, 퍼즐 맞추기 "
        "중 하나만 할 수 있다. 각 활동의 가치가 11점, 7점, 3점이고 "
        "자전거 타기를 골랐다면, 놓친 최선은 요리 연습이다. 이때 기회비용은 7점이다."
    ),
)
EXAMPLE = (
    "기회비용은 선택하지 않은 것 중 실제로 가능했던 최선의 대안에서 "
    "얻을 수 있었던 가치입니다. 자전거 타기를 선택했다면 요리 연습은 7점, "
    "퍼즐 맞추기는 3점입니다. 이때 기회비용은 요리 연습의 가치인 7점입니다."
)


@pytest.mark.parametrize(
    "opening, expected",
    [
        (
            "**기회비용**에서 포기한 대안이 두 개일 때, 그 가치를 더하지 않는 "
            "이유는 선택한 대안에서 얻을 수 있는 최선의 가치를 기준으로 "
            "하기 때문입니다.",
            False,
        ),
        ("기회비용은 선택한 대안의 가치예요.", False),
        ("기회비용은 포기한 두 대안의 가치를 모두 더한 값입니다.", False),
        ("기회비용은 포기한 대안 중 최선의 가치를 기준으로 해요.", True),
        ("기회비용은 선택한 대안의 가치가 아니에요.", True),
        ("기회비용은 선택한 대안의 가치예요? 다시 생각해 볼까요?", True),
        ("‘기회비용은 선택한 대안의 가치다.’라는 말은 틀려요.", True),
    ],
)
async def test_first_sentence_with_same_correct_example(opening, expected):
    # 뒤의 정답과 인용이 일치해도 첫 문장의 단정을 따로 검증해야 한다.
    answer = f"{opening} {EXAMPLE}\n[출처: 1]"
    complete = AsyncMock(return_value=SimpleNamespace(text=answer))
    pipeline = MultiTurnRAG(
        retriever=Retriever(InMemoryRetriever([EVIDENCE])),
        answer_generator=AnswerGenerator(llm=SimpleNamespace(acomplete=complete)),
    )
    result = await pipeline.run_external(
        user_id="u", conversation_id="c", message=QUESTION, history=[]
    )
    complete.assert_awaited_once()
    prompt = complete.call_args.args[0]
    assert "첫 문장, 풀이, 예시의 결론" in prompt
    assert "포기한 대안 중 실현 가능했던 최선의 대안" in prompt
    assert result.grounded is expected
    if expected:
        assert result.grounding["hold_reason"] == "NONE"
        assert result.answer == f"{opening} {EXAMPLE}\n[출처: cost/cost-1]"
    else:
        assert result.grounding["hold_reason"] == "OPPORTUNITY_COST_CONFLICT"
        assert opening not in result.answer
        assert "검증하기 어려워요" in result.answer


@pytest.mark.parametrize("text", ["편익을 알아보자.", "다음 단원은 기회비용이다."])
def test_topic_name_alone_does_not_add_instruction(text):
    unrelated = RetrievedDocument(source="fixture", content=text)
    context = ContextBuilder().build(
        history=[], retrieved_context=[unrelated], current_question=QUESTION
    )
    assert "포기한 대안 중" not in AnswerGenerator._prompt(QUESTION, context)


def test_definition_outside_context_budget_does_not_add_instruction():
    displayed = RetrievedDocument(
        source="fixture", content="대안의 정의를 알아보자. " * 100
    )
    context = ContextBuilder(max_tokens=220).build(
        history=[], retrieved_context=[displayed, EVIDENCE], current_question=QUESTION
    )
    assert EVIDENCE.citation_key() not in context.citation_labels.values()
    assert "포기한 대안 중" not in AnswerGenerator._prompt(QUESTION, context)


def test_malformed_citation_takes_precedence_over_semantic_check():
    result = CitationValidator().validate_and_build(
        "기회비용은 선택한 대안의 가치예요. [출처: bad/key]", [EVIDENCE]
    )
    assert result.hold_reason == "CITATION_UNKNOWN_ID"
