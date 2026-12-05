# 파일 역할: 번호 인용표기와 서버 매핑(이슈 #76 작업 1)을 파이프라인 단위로 검증합니다.
from __future__ import annotations

import re

import pytest

from app.rag.memory.context_builder import ContextBuilder
from app.rag.memory.history_manager import HistoryManager, HistoryMessage
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.query_rewriter import QueryRewriter
from app.rag.retrieval.retriever import InMemoryRetriever, Retriever
from app.rag.retrieval.types import RetrievedDocument
from app.schemas.tutor import VerifiedTutorContext

HOLD_TEXT = (
    "확인된 학습자료만으로는 이 질문에 대한 답변을 충분히 "
    "검증하기 어려워요. 관련 자료를 더 확인한 뒤 다시 질문해 주세요."
)
COST = "기회비용은 어떤 선택을 할 때 포기한 대안 가운데 가장 큰 가치를 말합니다."


def _doc(document_id, content=COST):
    return RetrievedDocument(
        content=content,
        source="fixture",
        document_id=document_id,
        chunk_id=f"{document_id}:abc123def456:0",
        review_status="approved",
    )


A = _doc("DOC-A")
B = _doc("DOC-B", COST + " 기회비용 예시 자료.")


class _CopyLabelGenerator:
    """근거 블록에서 지정한 순서의 '인용표기=' 값을 그대로 옮겨 적는 모의 모델."""

    llm = object()
    model_id = "test-model"
    last_usage = None

    def __init__(self, positions=(0,), body=COST, override=None):
        self.positions = positions
        self.body = body
        self.override = override
        self.context_text = ""

    async def generate(self, query, context):
        self.context_text = context.text
        if self.override is not None:
            return self.override
        tokens = re.findall(r"인용표기=(\[출처: \d+\]);", context.text)
        return self.body + "\n" + " ".join(tokens[i] for i in self.positions)


def _pipeline(documents, generator, context_builder=None):
    return MultiTurnRAG(
        history_manager=HistoryManager(),
        retriever=Retriever(InMemoryRetriever(documents)),
        context_builder=context_builder,
        answer_generator=generator,
    )


async def _run(documents, generator, **kwargs):
    builder = kwargs.pop("context_builder", None)
    return await _pipeline(documents, generator, builder).run_external(
        user_id="u", conversation_id="c", message="기회비용", history=[], **kwargs
    )


@pytest.mark.asyncio
async def test_copied_label_is_mapped_to_real_ids_and_standard_marker():
    generator = _CopyLabelGenerator(positions=(0,))
    result = await _run([A, B], generator)
    first = result.retrieved_documents[0]
    assert result.grounded is True
    assert [c.citation_key() for c in result.citations] == [first.citation_key()]
    assert result.answer == (
        f"{COST}\n[출처: {first.document_id}/{first.chunk_id}]"
    )
    assert "[출처: 1]" not in result.answer
    assert result.grounding["hold_reason"] == "NONE"


@pytest.mark.asyncio
async def test_label_answer_and_long_answer_give_the_same_result():
    by_label = await _run([A, B], _CopyLabelGenerator(positions=(0, 1)))
    docs = by_label.retrieved_documents
    long_form = " ".join(f"[출처: {d.document_id}/{d.chunk_id}]" for d in docs)
    by_id = await _run([A, B], _CopyLabelGenerator(override=f"{COST}\n{long_form}"))
    assert by_label.grounded is by_id.grounded is True
    assert by_label.answer == by_id.answer == f"{COST}\n{long_form}"
    assert [c.citation_key() for c in by_label.citations] == [
        c.citation_key() for c in by_id.citations
    ]


@pytest.mark.asyncio
async def test_verified_scope_labels_cover_only_allowed_documents():
    verified = VerifiedTutorContext(
        verificationStatus="VERIFIED", sourceDocumentIds=["DOC-A"]
    )
    generator = _CopyLabelGenerator(positions=(0,))
    result = await _run([A, B], generator, verified_context=verified)
    assert result.grounded is True
    assert {c.document_id for c in result.citations} <= {"DOC-A"}
    assert result.grounding["citations_within_allowed"] is True
    # 범위 밖 문서는 근거 블록에 없으므로 번호 2는 없는 번호다.
    assert "인용표기=[출처: 2]" not in generator.context_text
    held = await _run(
        [A, B],
        _CopyLabelGenerator(override=f"{COST}\n[출처: 2]"),
        verified_context=verified,
    )
    assert held.answer == HOLD_TEXT
    assert held.citations == []
    assert held.grounding["hold_reason"] == "CITATION_UNKNOWN_ID"
    # 범위 밖 문서의 ID를 긴 표기로 적어도 없는 ID로 보류된다.
    outside = f"{COST}\n[출처: DOC-B/{B.chunk_id}]"
    held = await _run(
        [A, B], _CopyLabelGenerator(override=outside), verified_context=verified
    )
    assert held.answer == HOLD_TEXT
    assert held.grounding["hold_reason"] == "CITATION_UNKNOWN_ID"


@pytest.mark.asyncio
async def test_label_of_evidence_cut_by_budget_is_held():
    documents = [
        _doc(f"DOC-{index}", COST + " 기회비용 설명 문장." * 40) for index in range(6)
    ]
    builder = ContextBuilder(max_tokens=400)
    probe = _CopyLabelGenerator(positions=(0,))
    passed = await _run(documents, probe, context_builder=builder)
    assert passed.grounded is True
    shown = re.findall(r"인용표기=\[출처: (\d+)\];", probe.context_text)
    hidden = len(passed.retrieved_documents)
    assert len(shown) < hidden  # 일부 근거가 잘려 번호가 실리지 않았다.
    held = await _run(
        documents,
        _CopyLabelGenerator(override=f"{COST}\n[출처: {hidden}]"),
        context_builder=builder,
    )
    assert held.answer == HOLD_TEXT
    assert held.grounding["hold_reason"] == "CITATION_UNKNOWN_ID"


def test_previous_tutor_answer_loses_citation_markers_in_context_only():
    tutor = (
        "기회비용은 포기한 대안의 가치예요.\n"
        "아르바이트를 고르면 무엇이 기회비용일까요?\n"
        "[출처: 1] [출처: DOC-A/DOC-A:abc123def456:0]"
    )
    history = [
        HistoryMessage(
            role="user", content="기회비용이 뭐야? [출처: 사용자가 적은 글]"
        ),
        HistoryMessage(role="assistant", content=tutor),
    ]
    text = ContextBuilder._history_text(history)
    assert "assistant: 기회비용은 포기한 대안의 가치예요.\n" in text
    assert text.endswith("무엇이 기회비용일까요?")
    assert "DOC-A" not in text and "[출처: 1]" not in text
    # 학습자 말은 그대로 둔다.
    assert "user: 기회비용이 뭐야? [출처: 사용자가 적은 글]" in text
    # 원본 이력은 바뀌지 않고, 확인 질문 판단도 전과 같다.
    assert history[1].content == tutor
    assert QueryRewriter._ends_with_question(tutor) is True
