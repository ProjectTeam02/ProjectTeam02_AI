"""추천 질문은 검수본과 범위가 모두 맞을 때만 지정한 문장을 다시 검증한다."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from app.rag.grounding.citation_validator import CitationValidator
from app.rag.memory.context_builder import ContextBuilder
from app.rag.memory.history_manager import HistoryManager
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.retriever import InMemoryRetriever, Retriever
from app.rag.retrieval.types import RetrievedDocument
from app.schemas.tutor import VerifiedTutorContext

MONEY_QUESTION = (
    "화폐의 세 가지 기능인 교환의 매개, 가치의 척도, 가치의 저장은 "
    "각각 무슨 뜻인가요? 쉽게 설명해 주세요."
)
COST_QUESTION = "기회비용이 뭔가요?"
MONEY = RetrievedDocument(
    source="fixture",
    document_id="SUP_R01_FED_MONEY",
    chunk_id="SUP_R01_FED_MONEY:9bc2744c927f:0",
    concept_code="C1001",
    version="sha256:9bc2744c927fe7b4686f2915cc1d1fefdda2ce76666aa123e0ad787b5cf61723",
    content=(
        "교환의 매개는 재화나 서비스를 거래할 때 값을 치르는 기능이다. "
        "가치의 척도는 여러 재화나 서비스의 가격을 공통 단위로 "
        "표시하고 비교하는 기능이다. "
        "가치의 저장은 받은 돈을 보관해 나중에 사용할 수 있는 기능이다. "
        "가치의 저장을 설명할 때 미래의 구매력이 일정하다고 가정할 필요는 없다."
    ),
)
COST = RetrievedDocument(
    source="fixture",
    document_id="SUP_R01_LEREN_OPPORTUNITY_COST",
    chunk_id="SUP_R01_LEREN_OPPORTUNITY_COST:a0b3a7ee7075:0",
    concept_code="C0103",
    version="2026-12-07.1",
    content=(
        "제한된 시간이나 예산을 어느 한 곳에 쓰면 다른 곳에 쓸 기회를 놓친다. "
        "선택을 바꿨을 경우 실제로 할 수 있었던 활동 중 "
        "가장 나은 것이 무엇인지 찾아보자.\n\n"
        "기회비용은 선택하지 않은 것 중 실제로 가능했던 "
        "최선의 대안에서 얻을 수 있었던 가치다. "
        "동시에 두 가지를 할 수 없었다면 두 대안의 가치를 더하지 않는다. "
        "선택한 활동에서 얻은 만족이나 지급한 금액만으로 기회비용을 정할 수도 없다.\n\n"
        "가상 예시. "
        "토요일 오후에 자전거 타기, 요리 연습, 퍼즐 맞추기 중 하나를 할 수 있다. "
        "각 활동의 가치가 11점, 7점, 3점이고 자전거 타기를 골랐다면, "
        "놓친 최선은 요리 연습이다. "
        "이때 기회비용은 7점이다.\n\n"
        "참가비가 없는 활동에도 시간이 들 수 있다. "
        "무료 행사에 가기 위해 같은 시간에 했을 연습을 포기했다면 "
        "얻지 못한 연습의 가치가 기회비용이다. "
        "반대로 신청이 마감돼 애초에 할 수 없던 활동은 비교 대상에서 빠진다."
    ),
)


def _verified(doc, *, license_status="APPROVED", **changes):
    values = {
        "verificationStatus": "VERIFIED",
        "conceptCode": doc.concept_code,
        "sourceDocumentIds": [doc.document_id],
        "sources": [
            {
                "documentId": doc.document_id,
                "documentVersion": doc.version,
                "reviewStatus": "approved",
                "licenseReviewStatus": license_status,
            }
        ],
    }
    return VerifiedTutorContext(**{**values, **changes})


class _Answer:
    def __init__(self, answer):
        self.answer = answer

    async def generate(self, query, context):
        return self.answer


async def _run(
    doc=MONEY,
    question=MONEY_QUESTION,
    code="C1001",
    *,
    verified=None,
    answer="근거가 없는 임의의 문장",
    validator=None,
    builder=None,
):
    pipeline = MultiTurnRAG(
        history_manager=HistoryManager(),
        retriever=Retriever(InMemoryRetriever([doc])),
        answer_generator=_Answer(answer),
        citation_validator=validator,
        context_builder=builder,
    )
    return await pipeline.run_external(
        user_id="u",
        conversation_id="c",
        history=[],
        message=question,
        learning_concept=code,
        concept_codes=[code] if code else None,
        verified_context=verified,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("verified", [True, False])
@pytest.mark.parametrize(
    ("doc", "question", "positions", "body"),
    [
        (
            MONEY,
            MONEY_QUESTION,
            ["p1", "p2", "p3"],
            MONEY.content.split(" 가치의 저장을")[0],
        ),
        (
            COST,
            COST_QUESTION,
            ["p3", "p4"],
            COST.content.split("\n\n")[1].split(" 선택한 활동")[0],
        ),
    ],
)
async def test_reviewed_excerpt_has_only_the_expected_highlights(
    verified, doc, question, positions, body
):
    result = await _run(
        doc,
        question,
        doc.concept_code,
        verified=_verified(doc) if verified else None,
    )
    assert result.grounded
    assert result.paragraph_ids == {doc.citation_key(): positions}
    assert [d.citation_key() for d in result.citations] == [doc.citation_key()]
    marker = f"[출처: {doc.document_id}/{doc.chunk_id}]"
    assert " ".join(result.answer.replace(marker, "").split()) == body
    assert result.grounding["initial_hold_reason"] == "CITATION_MISSING"
    assert result.grounding["reviewed_starter_used"]
    assert result.grounding["hold_reason"] == "NONE"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"question": MONEY_QUESTION + " 추가 예시도 주세요."},
        {"code": None},
        {"code": "C0103"},
        {"doc": replace(MONEY, review_status="pending")},
        {"doc": replace(MONEY, content=MONEY.content[:-1])},
        {"doc": replace(MONEY, version="v2")},
        {"doc": replace(MONEY, document_id="OTHER")},
        {"verified": _verified(MONEY, verificationStatus="BLOCKED")},
        {"verified": _verified(MONEY, sourceDocumentIds=["OTHER"])},
        {"verified": _verified(MONEY, conceptCode="C0103")},
        {"verified": _verified(MONEY, sources=[])},
        {"verified": _verified(MONEY, license_status="PENDING")},
        {"verified": _verified(replace(MONEY, version="v2"))},
        {"verified": _verified(MONEY, blockingReasons=["REVIEW_REQUIRED"])},
        {"doc": replace(MONEY, concept_code="C0103"), "verified": _verified(MONEY)},
    ],
)
async def test_no_unverified_substitution(changes):
    result = await _run(**changes)
    assert not result.grounded
    assert not result.paragraph_ids
    assert "reviewed_starter_used" not in result.grounding


@pytest.mark.asyncio
async def test_backend_approval_covers_an_index_missing_its_concept_code():
    doc = replace(MONEY, concept_code=None)
    assert not (await _run(doc)).grounded
    result = await _run(doc, verified=_verified(MONEY))
    assert result.grounded and result.grounding["citations_within_allowed"]
    assert result.paragraph_ids == {doc.citation_key(): ["p1", "p2", "p3"]}


@pytest.mark.asyncio
async def test_partial_context_does_not_extend_to_unseen_sentences():
    class _Clipped(ContextBuilder):
        def build(self, **kwargs):
            context = super().build(**kwargs)
            context.paragraph_labels.pop(3)
            return context

    assert not (await _run(builder=_Clipped())).grounded


@pytest.mark.asyncio
async def test_valid_model_answer_is_preserved():
    answer = "교환의 매개는 물건을 거래할 때 값을 치르는 기능이에요."
    result = await _run(answer=answer + " [출처: 1]")
    assert result.grounded and result.answer.startswith(answer)
    assert result.paragraph_ids == {MONEY.citation_key(): ["p1"]}
    assert "reviewed_starter_used" not in result.grounding


@pytest.mark.asyncio
async def test_failed_second_validation_still_holds_answer():
    validator = Mock(spec=CitationValidator)
    validator.validate_and_build.return_value = CitationValidator().validate_and_build(
        "근거가 없는 답", [MONEY], {}
    )
    result = await _run(validator=validator)
    assert validator.validate_and_build.call_count == 2
    assert not result.grounded and not result.paragraph_ids
    assert "검증하기 어려워요" in result.answer
