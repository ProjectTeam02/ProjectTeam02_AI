# 파일 역할: 인용 표기 읽기(형태별 판정, 표준 형태로 다시 쓰기)를 검증합니다.
from __future__ import annotations

import pytest

from app.rag.grounding.citation_markers import (
    normalize_citations,
    parse_citations,
    strip_citation_markers,
)
from app.rag.grounding.citation_validator import CitationValidator
from app.rag.memory.history_manager import HistoryManager
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.query_rewriter import QueryRewriter
from app.rag.retrieval.retriever import InMemoryRetriever, Retriever
from app.rag.retrieval.types import RetrievedDocument

BODY = "기회비용은 어떤 선택을 할 때 포기한 대안 가운데 가장 큰 가치를 말합니다."
D, C = "bok2026-0001", "bok2026-0001:abc123def456:0"
D2, C2 = "bok2026-0002", "bok2026-0002:0123456789ab:0"
S1 = f"[출처: {D}/{C}]"
S2 = f"[출처: {D2}/{C2}]"


def _doc(document_id, chunk_id, review_status="approved"):
    return RetrievedDocument(
        content=BODY,
        source="fixture",
        document_id=document_id,
        chunk_id=chunk_id,
        review_status=review_status,
    )


SOURCES = [_doc(D, C), _doc(D2, C2)]
ONE = [(D, C)]
TWO = [(D, C), (D2, C2)]

# (설명, 출처 부분, 읽은 인용, 사유, 표기 수, 읽은 수,
#  문서 없음 수, 청크 다름 수, 다시 쓴 출처)
FORMS = [
    ("표준", S1, ONE, "NONE", 1, 1, 0, 0, S1),
    ("표준 두 개", f"{S1} {S2}", TWO, "NONE", 2, 2, 0, 0, f"{S1} {S2}"),
    ("굵게", f"**{S1}**", ONE, "NONE", 1, 1, 0, 0, S1),
    ("줄바꿈 뒤 ID", f"[출처:\n{D}/{C}]", ONE, "NONE", 1, 1, 0, 0, S1),
    ("쉼표로 둘", f"[출처: {D}/{C}, {D2}/{C2}]", TWO, "NONE", 1, 2, 0, 0,
     f"{S1} {S2}"),
    ("세미콜론으로 둘", f"[출처: {D}/{C}; {D2}/{C2}]", TWO, "NONE", 1, 2, 0, 0,
     f"{S1} {S2}"),
    ("공백으로 둘", f"[출처: {D}/{C} {D2}/{C2}]", TWO, "NONE", 1, 2, 0, 0,
     f"{S1} {S2}"),
    ("괄호 없음, 끝에 마침표", f"출처: {D}/{C}.", ONE, "NONE", 1, 1, 0, 0, S1),
    ("소괄호", f"(출처: {D}/{C})", ONE, "NONE", 1, 1, 0, 0, S1),
    ("항목 이름 함께", f"[출처: 문서ID={D}/청크ID={C}]", ONE, "NONE", 1, 1, 0, 0,
     S1),
    ("근거 블록 항목 그대로", f"[출처: 문서ID={D}; 청크ID={C}]", ONE, "NONE", 1, 1,
     0, 0, S1),
    ("인용표기= 함께", f"인용표기={S1}", ONE, "NONE", 1, 1, 0, 0, S1),
    ("슬래시 양옆 공백", f"[출처: {D} / {C}]", ONE, "NONE", 1, 1, 0, 0, S1),
    ("전각 콜론", f"[출처：{D}/{C}]", ONE, "NONE", 1, 1, 0, 0, S1),
    ("source 표기", f"[source: {D}/{C}]", ONE, "NONE", 1, 1, 0, 0, S1),
    ("청크 ID만", f"[출처: {C}]", ONE, "NONE", 1, 1, 0, 0, S1),
    # 읽지 않는 것 (지금과 같이 보류)
    ("문서 ID만", f"[출처: {D}]", [], "CITATION_UNREADABLE", 1, 0, 0, 0, None),
    ("자료 이름만", "[출처: 한국은행 경제금융용어 800선]", [], "CITATION_UNREADABLE",
     1, 0, 0, 0, None),
    ("URL만", "[출처: https://www.bok.or.kr/portal/a.do]", [],
     "CITATION_UNREADABLE", 1, 0, 0, 0, None),
    ("표기 없음", "", [], "CITATION_MISSING", 0, 0, 0, 0, None),
    ("해시 한 글자 다름", f"[출처: {D}/{D}:abc123def457:0]", [],
     "CITATION_UNKNOWN_ID", 1, 1, 0, 1, None),
    ("끝 순번 빠짐", f"[출처: {D}/{D}:abc123def456]", [], "CITATION_UNKNOWN_ID", 1,
     1, 0, 1, None),
    ("대소문자 다름", f"[출처: {D.upper()}/{C.upper()}]", [], "CITATION_UNKNOWN_ID",
     1, 1, 1, 0, None),
    ("지어낸 문서", "[출처: bok2026-9999/bok2026-9999:000000000000:0]", [],
     "CITATION_UNKNOWN_ID", 1, 1, 1, 0, None),
    ("청크 ID 앞부분만", f"[출처: {D}:abc123def456]", [], "CITATION_UNKNOWN_ID", 1,
     1, 0, 1, None),
    ("맞는 것과 지어낸 것", f"[출처: {D}/{C}, {D}/{D}:ffffffffffff:0]", ONE,
     "CITATION_UNKNOWN_ID", 1, 2, 0, 1, None),
]


@pytest.mark.parametrize(
    "tail,references,reason,markers,parsed,unknown_doc,unknown_chunk,rewritten",
    [case[1:] for case in FORMS],
    ids=[case[0] for case in FORMS],
)
def test_marker_forms(
    tail, references, reason, markers, parsed, unknown_doc, unknown_chunk, rewritten
):
    answer = f"{BODY}\n{tail}" if tail else BODY
    assert parse_citations(answer, SOURCES).references == references
    result = CitationValidator(min_overlap=0.12).validate_and_build(answer, SOURCES)
    assert result.hold_reason == reason
    assert result.marker_count == markers
    assert result.parsed_count == parsed
    assert result.matched_count == len(references)
    assert result.unknown_document_count == unknown_doc
    assert result.unknown_chunk_count == unknown_chunk
    if rewritten is None:
        assert result.grounded is False
        assert result.normalized_answer is None
    else:
        assert result.valid is True and result.grounded is True
        assert [c.citation_key() for c in result.citations] == list(
            dict.fromkeys(references)
        )
        assert result.normalized_answer == f"{BODY}\n{rewritten}"


def test_not_approved_chunk_is_still_held():
    pending = [_doc(D, C, review_status="pending")]
    for tail in (S1, f"[출처: {C}]", f"(출처: {D}/{C})"):
        result = CitationValidator().validate_and_build(f"{BODY}\n{tail}", pending)
        assert result.hold_reason == "CITATION_NOT_APPROVED"
        assert result.valid is False and result.grounded is False


def test_chunk_only_is_not_read_when_two_sources_share_the_chunk_id():
    shared = [_doc("DOC-A", "chunk-0"), _doc("DOC-B", "chunk-0")]
    result = CitationValidator().validate_and_build(f"{BODY}\n[출처: chunk-0]", shared)
    assert result.citations == []
    assert result.hold_reason == "CITATION_UNREADABLE"


def test_id_inside_a_longer_id_is_not_read():
    sources = [_doc("DOC-A", "DOC-A:abc:1")]
    answer = f"{BODY}\n[출처: DOC-A/DOC-A:abc:12]"
    result = CitationValidator().validate_and_build(answer, sources)
    assert result.citations == []
    assert result.hold_reason == "CITATION_UNKNOWN_ID"


def test_document_id_with_slash_and_space_is_read_exactly():
    # document_loader.discover_documents는 상대 경로를 문서 ID로 쓴다.
    document_id = "notes/기회 비용.md"
    chunk_id = f"{document_id}:abc123def456:0"
    sources = [_doc(document_id, chunk_id)]
    standard = f"[출처: {document_id}/{chunk_id}]"
    for tail in (standard, f"[출처: {chunk_id}]", f"출처: {document_id}/{chunk_id}."):
        result = CitationValidator().validate_and_build(f"{BODY}\n{tail}", sources)
        assert result.hold_reason == "NONE", tail
        assert result.normalized_answer == f"{BODY}\n{standard}"
    wrong = f"[출처: {document_id}/{document_id}:abc123def457:0]"
    result = CitationValidator().validate_and_build(f"{BODY}\n{wrong}", sources)
    assert result.hold_reason == "CITATION_UNKNOWN_ID"
    assert result.unknown_chunk_count == 1


def test_normalize_keeps_text_outside_markers():
    answer = (
        f"{BODY} 이 내용은 (출처: {D}/{C}) 자료에 있어요.\n"
        "어떤 선택에서 포기한 것을 말해 볼 수 있을까요?\n"
        f"**[출처: {D}/{C}; {D2}/{C2}]**"
    )
    parsed = parse_citations(answer, SOURCES)
    assert normalize_citations(answer, parsed) == (
        f"{BODY} 이 내용은 {S1} 자료에 있어요.\n"
        "어떤 선택에서 포기한 것을 말해 볼 수 있을까요?\n"
        f"{S1} {S2}"
    )


def test_unbracketed_marker_keeps_following_sentence():
    answer = f"{BODY} 출처: {D}/{C}. 다음 문장도 남습니다."
    parsed = parse_citations(answer, SOURCES)
    assert normalize_citations(answer, parsed) == f"{BODY} {S1} 다음 문장도 남습니다."


def test_marker_without_readable_id_is_left_unchanged():
    answer = f"{BODY}\n{S1} (출처: 한국은행 자료)"
    result = CitationValidator().validate_and_build(answer, SOURCES)
    assert result.hold_reason == "NONE"
    assert result.normalized_answer == answer


def test_strip_removes_only_selected_markers():
    answer = f"{BODY} {S1} [출처: {D}/{D}:ffffffffffff:0]"
    stripped = strip_citation_markers(
        answer, SOURCES, when=lambda marker: bool(marker.unknown)
    )
    assert stripped == f"{BODY} {S1} "
    assert strip_citation_markers(answer) == f"{BODY}  "


def test_normalized_answer_keeps_check_question_detection():
    question = "그렇다면 시험 공부 대신 아르바이트를 고르면 무엇이 기회비용일까요?"
    raw = f"{BODY}\n{question}\n(출처: {D}/{C}, {D2}/{C2})"
    result = CitationValidator().validate_and_build(raw, SOURCES)
    normalized = result.normalized_answer
    assert normalized == f"{BODY}\n{question}\n{S1} {S2}"
    assert QueryRewriter._ends_with_question(normalized) is True
    # 괄호 표기 바로 뒤의 마침표는 본문 문장부호로 보고 남긴다.
    with_period = CitationValidator().validate_and_build(f"{raw}.", SOURCES)
    assert with_period.normalized_answer == f"{normalized}."
    assert QueryRewriter._ends_with_question(f"{BODY}\n{question}\n{S1}") is True


class _FixedGenerator:
    llm = object()
    model_id = "test-model"
    last_usage = None

    def __init__(self, answer):
        self.answer = answer

    async def generate(self, query, context):
        return self.answer


@pytest.mark.asyncio
async def test_pipeline_returns_standard_markers_for_grounded_answer():
    raw = f"{BODY}\n[출처: {D}/{C}, {D2}/{C2}]"
    pipeline = MultiTurnRAG(
        history_manager=HistoryManager(),
        retriever=Retriever(InMemoryRetriever(SOURCES)),
        answer_generator=_FixedGenerator(raw),
        citation_validator=CitationValidator(min_overlap=0.12),
    )
    result = await pipeline.run_external(
        user_id="u", conversation_id="c", message="기회비용", history=[]
    )
    assert result.grounded is True
    assert result.answer == f"{BODY}\n{S1} {S2}"
    assert [c.citation_key() for c in result.citations] == TWO
    assert result.grounding["hold_reason"] == "NONE"
