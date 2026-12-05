# 파일 역할: 인용 표기 읽기(번호·긴 표기 형태별 판정, 표준 형태)를 검증합니다.
from __future__ import annotations

import pytest

from app.rag.grounding.citation_markers import (
    citation_labels,
    normalize_citations,
    parse_citations,
    strip_citation_markers,
)
from app.rag.grounding.citation_validator import CitationValidator
from app.rag.retrieval.query_rewriter import QueryRewriter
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
LABELS = citation_labels(SOURCES)  # {1: (D, C), 2: (D2, C2)}
ONE = [(D, C)]
TWO = [(D, C), (D2, C2)]

# (설명, 출처 부분, 읽은 인용, 사유, 표기 수, 읽은 수,
#  문서 없음 수, 청크 다름 수, 다시 쓴 출처)
FORMS = [
    # 번호 표기
    ("번호", "[출처: 1]", ONE, "NONE", 1, 1, 0, 0, S1),
    ("번호 둘", "[출처: 1] [출처: 2]", TWO, "NONE", 2, 2, 0, 0, f"{S1} {S2}"),
    ("번호 쉼표", "[출처: 1, 2]", TWO, "NONE", 1, 2, 0, 0, f"{S1} {S2}"),
    ("번호 세미콜론", "[출처: 1; 2]", TWO, "NONE", 1, 2, 0, 0, f"{S1} {S2}"),
    ("번호 공백", "[출처: 1 2]", TWO, "NONE", 1, 2, 0, 0, f"{S1} {S2}"),
    ("번호 뒤 번", "[출처: 1번, 2번]", TWO, "NONE", 1, 2, 0, 0, f"{S1} {S2}"),
    ("번호 소괄호", "(출처: 1)", ONE, "NONE", 1, 1, 0, 0, S1),
    ("번호 괄호 없음, 마침표", "출처: 1.", ONE, "NONE", 1, 1, 0, 0, S1),
    ("번호 전각 콜론", "[출처：1]", ONE, "NONE", 1, 1, 0, 0, S1),
    ("번호 인용표기= 함께", "인용표기=[출처: 1]", ONE, "NONE", 1, 1, 0, 0, S1),
    ("번호 굵게", "**[출처: 2]**", [(D2, C2)], "NONE", 1, 1, 0, 0, S2),
    ("같은 근거 두 번", "[출처: 1] [출처: 1]", [(D, C), (D, C)], "NONE", 2, 2,
     0, 0, S1),
    ("번호와 긴 표기 섞음", f"[출처: 1, {D2}/{C2}]", TWO, "NONE", 1, 2, 0, 0,
     f"{S1} {S2}"),
    # 긴 표기
    ("긴 표기", S1, ONE, "NONE", 1, 1, 0, 0, S1),
    ("긴 표기 둘", f"{S1} {S2}", TWO, "NONE", 2, 2, 0, 0, f"{S1} {S2}"),
    ("긴 표기 굵게", f"**{S1}**", ONE, "NONE", 1, 1, 0, 0, S1),
    ("긴 표기 줄바꿈 뒤 ID", f"[출처:\n{D}/{C}]", ONE, "NONE", 1, 1, 0, 0, S1),
    ("긴 표기 쉼표", f"[출처: {D}/{C}, {D2}/{C2}]", TWO, "NONE", 1, 2, 0, 0,
     f"{S1} {S2}"),
    ("긴 표기 세미콜론", f"[출처: {D}/{C}; {D2}/{C2}]", TWO, "NONE", 1, 2, 0, 0,
     f"{S1} {S2}"),
    ("긴 표기 공백", f"[출처: {D}/{C} {D2}/{C2}]", TWO, "NONE", 1, 2, 0, 0,
     f"{S1} {S2}"),
    ("긴 표기 괄호 없음, 마침표", f"출처: {D}/{C}.", ONE, "NONE", 1, 1, 0, 0, S1),
    ("긴 표기 소괄호", f"(출처: {D}/{C})", ONE, "NONE", 1, 1, 0, 0, S1),
    ("긴 표기 항목 이름", f"[출처: 문서ID={D}/청크ID={C}]", ONE, "NONE", 1, 1, 0,
     0, S1),
    ("긴 표기 슬래시 공백", f"[출처: {D} / {C}]", ONE, "NONE", 1, 1, 0, 0, S1),
    ("긴 표기 전각 콜론", f"[출처：{D}/{C}]", ONE, "NONE", 1, 1, 0, 0, S1),
    ("source 표기", f"[source: {D}/{C}]", ONE, "NONE", 1, 1, 0, 0, S1),
    # 읽지 않는 것 (보류)
    ("근거 블록에 없는 번호", "[출처: 3]", [], "CITATION_UNKNOWN_ID", 1, 1, 1, 0,
     None),
    ("번호 0", "[출처: 0]", [], "CITATION_UNKNOWN_ID", 1, 1, 1, 0, None),
    ("청크 ID만", f"[출처: {C}]", [], "CITATION_UNREADABLE", 1, 0, 0, 0, None),
    ("문서 ID만", f"[출처: {D}]", [], "CITATION_UNREADABLE", 1, 0, 0, 0, None),
    ("근거 블록 항목 그대로", f"[출처: 문서ID={D}; 청크ID={C}]", [],
     "CITATION_UNREADABLE", 1, 0, 0, 0, None),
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
    # S3: 일치한 인용이 함께 있으면 없는 번호만 버리고 통과한다.
    ("맞는 번호와 없는 번호", "[출처: 1, 7]", ONE, "NONE", 1, 2, 1, 0, S1),
    ("맞는 번호와 지어낸 ID", f"[출처: 1] [출처: {D}/{D}:ffffffffffff:0]", ONE,
     "NONE", 2, 2, 0, 1, S1),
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
    assert parse_citations(answer, SOURCES, LABELS).references == references
    result = CitationValidator(min_overlap=0.12).validate_and_build(
        answer, SOURCES, LABELS
    )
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


def test_number_is_not_read_without_this_requests_labels():
    # 번호 대응은 요청의 근거 블록에서만 온다. 대응이 없으면 없는 번호다.
    result = CitationValidator().validate_and_build(f"{BODY}\n[출처: 1]", SOURCES)
    assert result.hold_reason == "CITATION_UNKNOWN_ID"
    # 대응이 가리키는 근거가 이 요청의 검색 결과에 없으면 쓰지 않는다.
    stale = {1: ("DOC-OLD", "DOC-OLD:000000000000:0")}
    result = CitationValidator().validate_and_build(
        f"{BODY}\n[출처: 1]", SOURCES, stale
    )
    assert result.hold_reason == "CITATION_UNKNOWN_ID"


def test_not_approved_chunk_is_still_held():
    pending = [_doc(D, C, review_status="pending")]
    labels = citation_labels(pending)
    for tail in (S1, "[출처: 1]", f"(출처: {D}/{C})"):
        result = CitationValidator().validate_and_build(
            f"{BODY}\n{tail}", pending, labels
        )
        assert result.hold_reason == "CITATION_NOT_APPROVED"
        assert result.valid is False and result.grounded is False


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
    labels = citation_labels(sources)
    standard = f"[출처: {document_id}/{chunk_id}]"
    for tail in (standard, "[출처: 1]", f"출처: {document_id}/{chunk_id}."):
        result = CitationValidator().validate_and_build(
            f"{BODY}\n{tail}", sources, labels
        )
        assert result.hold_reason == "NONE", tail
        assert result.normalized_answer == f"{BODY}\n{standard}"
    wrong = f"[출처: {document_id}/{document_id}:abc123def457:0]"
    result = CitationValidator().validate_and_build(f"{BODY}\n{wrong}", sources)
    assert result.hold_reason == "CITATION_UNKNOWN_ID"
    assert result.unknown_chunk_count == 1


def test_normalize_keeps_text_outside_markers_and_writes_each_source_once():
    answer = (
        f"{BODY} 이 내용은 (출처: 1) 자료에 있어요.\n"
        "어떤 선택에서 포기한 것을 말해 볼 수 있을까요?\n"
        "**[출처: 1; 2]** [출처: 2]"
    )
    parsed = parse_citations(answer, SOURCES, LABELS)
    assert normalize_citations(answer, parsed) == (
        f"{BODY} 이 내용은 {S1} 자료에 있어요.\n"
        "어떤 선택에서 포기한 것을 말해 볼 수 있을까요?\n"
        f"{S2}"
    )


def test_unbracketed_marker_keeps_following_sentence():
    answer = f"{BODY} 출처: 1. 다음 문장도 남습니다."
    parsed = parse_citations(answer, SOURCES, LABELS)
    assert normalize_citations(answer, parsed) == f"{BODY} {S1} 다음 문장도 남습니다."


def test_marker_without_readable_id_is_left_unchanged():
    answer = f"{BODY}\n[출처: 1] (출처: 한국은행 자료)"
    result = CitationValidator().validate_and_build(answer, SOURCES, LABELS)
    assert result.hold_reason == "NONE"
    assert result.normalized_answer == f"{BODY}\n{S1} (출처: 한국은행 자료)"


def test_strip_removes_only_selected_markers():
    answer = f"{BODY} [출처: 1] [출처: 9]"
    stripped = strip_citation_markers(
        answer, SOURCES, LABELS, when=lambda marker: bool(marker.unknown)
    )
    assert stripped == f"{BODY} [출처: 1] "
    assert strip_citation_markers(answer) == f"{BODY}  "


def test_normalized_answer_keeps_check_question_detection():
    question = "그렇다면 시험 공부 대신 아르바이트를 고르면 무엇이 기회비용일까요?"
    raw = f"{BODY}\n{question}\n(출처: 1, 2)"
    result = CitationValidator().validate_and_build(raw, SOURCES, LABELS)
    normalized = result.normalized_answer
    assert normalized == f"{BODY}\n{question}\n{S1} {S2}"
    assert QueryRewriter._ends_with_question(normalized) is True
    assert QueryRewriter._ends_with_question(f"{BODY}\n{question}\n[출처: 1]") is True
    # 괄호 표기 바로 뒤의 마침표는 본문 문장부호로 보고 남긴다.
    with_period = CitationValidator().validate_and_build(f"{raw}.", SOURCES, LABELS)
    assert with_period.normalized_answer == f"{normalized}."
