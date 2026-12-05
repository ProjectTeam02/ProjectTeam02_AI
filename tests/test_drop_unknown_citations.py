# 파일 역할: 없는 ID가 섞인 답에서 그 인용만 버리는 판정(S3)을 검증합니다.
from __future__ import annotations

import pytest

from app.rag.grounding.citation_validator import CitationValidator
from app.rag.memory.history_manager import HistoryManager
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.retriever import InMemoryRetriever, Retriever
from app.rag.retrieval.types import RetrievedDocument

HOLD_TEXT = (
    "확인된 학습자료만으로는 이 질문에 대한 답변을 충분히 "
    "검증하기 어려워요. 관련 자료를 더 확인한 뒤 다시 질문해 주세요."
)
COST = "기회비용은 어떤 선택을 할 때 포기한 대안 가운데 가장 큰 가치를 말합니다."
INFLATION = (
    "인플레이션은 물가 수준이 지속적으로 오르면서 화폐 가치가 떨어지는 현상입니다."
)


def _doc(document_id, content, review_status="approved"):
    return RetrievedDocument(
        content=content,
        source="fixture",
        document_id=document_id,
        chunk_id=f"{document_id}:abc123def456:0",
        review_status=review_status,
    )


A = _doc("DOC-A", COST)
B = _doc("DOC-B", INFLATION)
CITE_A = "[출처: DOC-A/DOC-A:abc123def456:0]"
CITE_B = "[출처: DOC-B/DOC-B:abc123def456:0]"
FAKE_A = "[출처: DOC-A/DOC-A:ffffffffffff:0]"
FAKE_Z = "[출처: DOC-Z/DOC-Z:000000000000:0]"


class _FixedGenerator:
    llm = object()
    model_id = "test-model"
    last_usage = None

    def __init__(self, answer):
        self.answer = answer

    async def generate(self, query, context):
        return self.answer


async def _run(answer, documents):
    pipeline = MultiTurnRAG(
        history_manager=HistoryManager(),
        retriever=Retriever(InMemoryRetriever(documents)),
        answer_generator=_FixedGenerator(answer),
        citation_validator=CitationValidator(min_overlap=0.12),
    )
    return await pipeline.run_external(
        user_id="u", conversation_id="c", message="기회비용 인플레이션", history=[]
    )


@pytest.mark.asyncio
async def test_only_fabricated_ids_are_held():
    result = await _run(f"{COST}\n{FAKE_A} {FAKE_Z}", [A, B])
    assert result.answer == HOLD_TEXT
    assert result.grounded is False
    assert result.citations == []
    assert result.grounding["hold_reason"] == "CITATION_UNKNOWN_ID"
    assert result.grounding["citation_dropped_count"] == 0


@pytest.mark.asyncio
async def test_mixed_answer_keeps_only_matching_citations():
    raw = f"{COST}\n{CITE_A} {FAKE_Z} [출처: DOC-A/DOC-A:abc123def456:0, DOC-Y/x:1]"
    result = await _run(raw, [A, B])
    assert result.grounded is True
    assert [c.citation_key() for c in result.citations] == [A.citation_key()]
    assert "DOC-Z" not in result.answer and "DOC-Y" not in result.answer
    # 같은 근거는 한 번만 적고, 지어낸 표기는 지운다.
    assert result.answer == f"{COST}\n{CITE_A}"
    assert result.grounding["hold_reason"] == "NONE"
    assert result.grounding["citation_matched_count"] == 2
    assert result.grounding["citation_dropped_count"] == 2


@pytest.mark.asyncio
async def test_overlap_uses_only_remaining_cited_evidence():
    # 본문은 B(인플레이션) 내용인데 맞게 인용한 것은 A뿐이고 B 인용은 해시가 틀렸다.
    # B는 버려지므로 겹침은 A로만 계산되어 보류된다.
    wrong_b = "[출처: DOC-B/DOC-B:ffffffffffff:0]"
    result = await _run(f"{INFLATION}\n{CITE_A} {wrong_b}", [A, B])
    assert result.answer == HOLD_TEXT
    assert result.grounded is False
    assert result.grounding["hold_reason"] == "OVERLAP_INSUFFICIENT"
    assert result.grounding["citation_dropped_count"] == 1
    # 같은 본문에서 B를 맞게 인용하면 통과한다.
    passed = await _run(f"{INFLATION}\n{CITE_A} {CITE_B}", [A, B])
    assert passed.grounded is True


def test_unapproved_remaining_citation_is_still_held():
    pending = _doc("DOC-P", COST, review_status="pending")
    cite_p = "[출처: DOC-P/DOC-P:abc123def456:0]"
    answer = f"{COST}\n{cite_p} {FAKE_Z}"
    result = CitationValidator().validate_and_build(answer, [pending])
    assert result.hold_reason == "CITATION_NOT_APPROVED"
    assert result.valid is False and result.grounded is False


@pytest.mark.asyncio
async def test_fabricated_number_next_to_real_label_is_dropped():
    class _LabelGenerator(_FixedGenerator):
        async def generate(self, query, context):
            return f"{COST}\n[출처: 1] [출처: 9]"

    pipeline = MultiTurnRAG(
        history_manager=HistoryManager(),
        retriever=Retriever(InMemoryRetriever([A, B])),
        answer_generator=_LabelGenerator(""),
        citation_validator=CitationValidator(min_overlap=0.12),
    )
    result = await pipeline.run_external(
        user_id="u", conversation_id="c", message="기회비용", history=[]
    )
    first = result.retrieved_documents[0]
    assert result.grounded is True
    assert result.answer == f"{COST}\n[출처: {first.document_id}/{first.chunk_id}]"
    assert result.grounding["citation_dropped_count"] == 1
