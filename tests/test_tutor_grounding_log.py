# 파일 역할: 튜터 보류 사유(tutor_grounding 로그)와 판정 불변을 검증합니다.
from __future__ import annotations

import json
import logging
import re
import uuid
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.rag.generation.answer_generator import (
    TUTOR_PROMPT_VERSION,
    AnswerGenerator,
)
from app.rag.grounding.citation_validator import CitationValidator
from app.rag.memory.history_manager import HistoryManager
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.retriever import InMemoryRetriever, Retriever
from app.rag.retrieval.types import RetrievedDocument
from app.schemas.tutor import InternalTutorRequest
from app.services.tutor_service import TutorService
from scripts.summarize_tutor_latency import parse_latency_lines, summarize

NO_EVIDENCE_TEXT = (
    "현재 확인된 학습자료가 없어 정확하게 설명하기 어려워요. "
    "질문과 관련된 학습자료를 먼저 확인해 주세요."
)
HOLD_TEXT = (
    "확인된 학습자료만으로는 이 질문에 대한 답변을 충분히 "
    "검증하기 어려워요. 관련 자료를 더 확인한 뒤 다시 질문해 주세요."
)
BODY = "기회비용은 어떤 선택을 할 때 포기한 대안 가운데 가장 큰 가치를 말합니다."
QUESTION = "기회비용이 뭐야? 질문원문표식"


def _doc(
    document_id: str = "DOC-A",
    chunk_id: str = "DOC-A:abc123def456:0",
    review_status: str = "approved",
    content: str = BODY,
) -> RetrievedDocument:
    return RetrievedDocument(
        content=content,
        source="fixture",
        document_id=document_id,
        chunk_id=chunk_id,
        title="기회비용",
        review_status=review_status,
    )


DOC_A = _doc()
DOC_B = _doc("DOC-B", "DOC-B:0123456789ab:0", content="인플레이션은 물가가 오르는 현상")
DOC_PENDING = _doc("DOC-P", "DOC-P:aaaaaaaaaaaa:0", review_status="pending")


def _legacy_result(answer: str, sources: list[RetrievedDocument]):
    """main 93d03bf의 CitationValidator._result를 그대로 옮긴 판정 기준."""
    pattern = re.compile(
        r"(?:출처|source)\s*:\s*([^\]\s/]+)/([^\]\s]+)", re.IGNORECASE
    )
    validator = CitationValidator(min_overlap=0.12)
    source_by_key = {source.citation_key(): source for source in sources}
    references = pattern.findall(answer)
    unsupported = [
        f"{d}/{c}" for d, c in references if (d, c) not in source_by_key
    ]
    if unsupported:
        return False, False, [], unsupported
    referenced, seen = [], set()
    for key in references:
        if key not in seen:
            referenced.append(source_by_key[key])
            seen.add(key)
    approved = [s for s in referenced if s.review_status == "approved"]
    if not references or len(approved) != len(referenced):
        return False, False, approved, []
    return True, validator._has_claim_overlap(answer, approved), approved, []


# (설명, 답변, 근거, 사유, 표기 수, 읽은 수, 일치 수, 문서 없음 수, 청크 다름 수)
REASON_CASES = [
    ("통과", f"{BODY}\n[출처: DOC-A/DOC-A:abc123def456:0]", [DOC_A],
     "NONE", 1, 1, 1, 0, 0),
    ("표기 없음", BODY, [DOC_A], "CITATION_MISSING", 0, 0, 0, 0, 0),
    ("이름만", f"{BODY}\n[출처: 한국은행 경제금융용어 800선]", [DOC_A],
     "CITATION_UNREADABLE", 1, 0, 0, 0, 0),
    ("문서 ID만", f"{BODY}\n[출처: DOC-A]", [DOC_A],
     "CITATION_UNREADABLE", 1, 0, 0, 0, 0),
    ("지어낸 문서", f"{BODY}\n[출처: DOC-Z/DOC-Z:000000000000:0]", [DOC_A],
     "CITATION_UNKNOWN_ID", 1, 1, 0, 1, 0),
    ("청크만 다름", f"{BODY}\n[출처: DOC-A/DOC-A:abc123def457:0]", [DOC_A],
     "CITATION_UNKNOWN_ID", 1, 1, 0, 0, 1),
    # S3: 맞는 인용이 함께 있으면 없는 ID 인용만 버리고 남은 인용으로 판정한다.
    ("맞는 것과 지어낸 것", f"{BODY}\n[출처: DOC-A/DOC-A:abc123def456:0] "
     "[출처: DOC-A/DOC-A:abc123def456]", [DOC_A],
     "NONE", 2, 2, 1, 0, 1),
    ("승인 아님", f"{BODY}\n[출처: DOC-P/DOC-P:aaaaaaaaaaaa:0]",
     [DOC_PENDING], "CITATION_NOT_APPROVED", 1, 1, 1, 0, 0),
    ("겹침 부족", "전혀 다른 이야기를 하겠습니다 날씨가 맑고 바람이 붑니다\n"
     "[출처: DOC-B/DOC-B:0123456789ab:0]", [DOC_B],
     "OVERLAP_INSUFFICIENT", 1, 1, 1, 0, 0),
]


@pytest.mark.parametrize(
    "answer,sources,reason,markers,parsed,matched,unknown_doc,unknown_chunk",
    [case[1:] for case in REASON_CASES],
    ids=[case[0] for case in REASON_CASES],
)
def test_reason_and_counts_per_case(
    answer, sources, reason, markers, parsed, matched, unknown_doc, unknown_chunk
):
    result = CitationValidator(min_overlap=0.12).validate_and_build(answer, sources)
    assert result.hold_reason == reason
    assert result.diagnostics() == {
        "hold_reason": reason,
        "citation_marker_count": markers,
        "citation_parsed_count": parsed,
        "citation_matched_count": matched,
        "citation_unknown_document_count": unknown_doc,
        "citation_unknown_chunk_count": unknown_chunk,
        # 일치한 인용이 함께 있을 때만 없는 ID 인용을 버린다(S3).
        "citation_dropped_count": (unknown_doc + unknown_chunk) if matched else 0,
    }


# S3는 일치한 인용과 없는 ID가 섞인 답의 판정을 의도적으로 바꾸므로 그 경우는 뺀다.
_UNCHANGED_CASES = [case for case in REASON_CASES if case[0] != "맞는 것과 지어낸 것"]


@pytest.mark.parametrize(
    "answer,sources",
    [case[1:3] for case in _UNCHANGED_CASES],
    ids=[case[0] for case in _UNCHANGED_CASES],
)
def test_existing_fields_match_previous_validator(answer, sources):
    result = CitationValidator(min_overlap=0.12).validate_and_build(answer, sources)
    valid, grounded, citations, unsupported = _legacy_result(answer, sources)
    assert result.valid == valid
    assert result.grounded == grounded
    assert result.citations == citations
    assert result.unsupported_references == unsupported


@pytest.mark.asyncio
async def test_issue_76_three_failures_share_one_response_but_not_one_reason():
    """이슈 #76 재현: 출처 생략, 없는 문서 ID, 청크 ID만 다른 답이 같은 응답을 낸다.

    응답(문구, INSUFFICIENT, sources 0)은 셋이 같고, 로그 사유만 서로 다르다.
    """
    answers = {
        "CITATION_MISSING": BODY,
        "CITATION_UNKNOWN_ID/document": (
            f"{BODY}\n[출처: DOC-Z/DOC-Z:abc123def456:0]"
        ),
        "CITATION_UNKNOWN_ID/chunk": f"{BODY}\n[출처: DOC-A/DOC-A:abc123def457:0]",
    }
    responses = set()
    details = {}
    for label, answer in answers.items():
        result = await _pipeline([DOC_A], answer).run_external(
            user_id="u", conversation_id="c", message="기회비용", history=[]
        )
        responses.add((result.answer, result.grounded, len(result.citations)))
        details[label] = (
            result.grounding["hold_reason"],
            result.grounding["citation_unknown_document_count"],
            result.grounding["citation_unknown_chunk_count"],
        )
    assert responses == {(HOLD_TEXT, False, 0)}
    assert details == {
        "CITATION_MISSING": ("CITATION_MISSING", 0, 0),
        "CITATION_UNKNOWN_ID/document": ("CITATION_UNKNOWN_ID", 1, 0),
        "CITATION_UNKNOWN_ID/chunk": ("CITATION_UNKNOWN_ID", 0, 1),
    }


class _FixedGenerator:
    llm = object()
    model_id = "test-model"
    last_usage = None

    def __init__(self, answer: str):
        self.answer = answer
        self.calls = 0

    async def generate(self, query, context):
        self.calls += 1
        return self.answer


def _pipeline(documents, answer):
    return MultiTurnRAG(
        history_manager=HistoryManager(),
        retriever=Retriever(InMemoryRetriever(documents)),
        answer_generator=_FixedGenerator(answer),
        citation_validator=CitationValidator(min_overlap=0.12),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer,reason,final_text,grounded,source_count",
    [
        (f"{BODY}\n[출처: DOC-A/DOC-A:abc123def456:0]", "NONE", None, True, 1),
        (BODY, "CITATION_MISSING", HOLD_TEXT, False, 0),
        (f"{BODY}\n[출처: DOC-A/DOC-A:abc123def457:0]",
         "CITATION_UNKNOWN_ID", HOLD_TEXT, False, 0),
    ],
)
async def test_pipeline_final_answer_is_unchanged(
    answer, reason, final_text, grounded, source_count
):
    result = await _pipeline([DOC_A], answer).run_external(
        user_id="u", conversation_id="c", message="기회비용", history=[]
    )
    assert result.answer == (final_text or answer)
    assert result.grounded is grounded
    assert len(result.citations) == source_count
    assert result.grounding["hold_reason"] == reason
    assert result.grounding["verified_context"] == "absent"
    assert result.grounding["evidence_document_count"] == 1


@pytest.mark.asyncio
async def test_pipeline_reports_no_evidence():
    pipeline = _pipeline([], "쓰이면 안 되는 답변")
    result = await pipeline.run_external(
        user_id="u", conversation_id="c", message="기회비용", history=[]
    )
    assert result.answer == NO_EVIDENCE_TEXT
    assert pipeline.answer_generator.calls == 0
    assert result.grounding["hold_reason"] == "NO_EVIDENCE"
    assert result.grounding["evidence_document_count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,document_ids,kind,allowed",
    [
        ("BLOCKED", ["DOC-A"], "not_verified", 0),
        ("VERIFIED", [], "verified", 0),
    ],
)
async def test_pipeline_reports_retrieval_blocked(status, document_ids, kind, allowed):
    from app.schemas.tutor import VerifiedTutorContext

    pipeline = _pipeline([DOC_A], "쓰이면 안 되는 답변")
    result = await pipeline.run_external(
        user_id="u",
        conversation_id="c",
        message="기회비용",
        history=[],
        verified_context=VerifiedTutorContext(
            verificationStatus=status, sourceDocumentIds=document_ids
        ),
    )
    assert result.answer == NO_EVIDENCE_TEXT
    assert pipeline.answer_generator.calls == 0
    assert result.grounding["hold_reason"] == "RETRIEVAL_BLOCKED"
    assert result.grounding["verified_context"] == kind
    assert result.grounding["allowed_document_count"] == allowed


@pytest.mark.asyncio
async def test_pipeline_reports_no_evidence_for_verified_scope_without_match():
    from app.schemas.tutor import VerifiedTutorContext

    pipeline = _pipeline([DOC_A], "쓰이면 안 되는 답변")
    result = await pipeline.run_external(
        user_id="u",
        conversation_id="c",
        message="기회비용",
        history=[],
        verified_context=VerifiedTutorContext(
            verificationStatus="VERIFIED", sourceDocumentIds=["DOC-ELSEWHERE"]
        ),
    )
    assert result.grounding["hold_reason"] == "NO_EVIDENCE"
    assert result.grounding["verified_context"] == "verified"
    assert result.grounding["allowed_document_count"] == 1


def _internal_request(question: str = QUESTION) -> InternalTutorRequest:
    return InternalTutorRequest.model_validate(
        {
            "requestId": str(uuid.uuid4()),
            "conversationId": str(uuid.uuid4()),
            "userId": str(uuid.uuid4()),
            "question": question,
            "modelTier": "BASIC",
            "history": [
                {"sequenceNo": 1, "role": "USER", "content": "이전질문표식"},
                {"sequenceNo": 2, "role": "ASSISTANT", "content": "이전답변표식"},
            ],
        }
    )


class _Capture(logging.Handler):
    """app 로거는 propagate=False일 수 있어 caplog 대신 직접 붙인다."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def captured():
    logger = logging.getLogger("app.services.tutor_service")
    handler = _Capture()
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


def _grounding_lines(captured) -> list[dict]:
    return [
        json.loads(message.split(" ", 1)[1])
        for message in captured.messages
        if message.startswith("tutor_grounding ")
    ]


@pytest.mark.asyncio
async def test_service_logs_one_safe_grounding_line(captured):
    answer = f"{BODY} 답변원문표식\n[출처: DOC-A/DOC-A:abc123def457:0]"
    service = TutorService(_pipeline([DOC_A], answer))
    request = _internal_request()
    response = await service.answer_internal(request)
    assert response.grounding_status == "INSUFFICIENT"
    assert response.sources == []
    records = _grounding_lines(captured)
    assert len(records) == 1
    record = records[0]
    assert record == {
        "event": "tutor_grounding",
        "request_id": str(request.request_id),
        "grounding_status": "INSUFFICIENT",
        "hold_reason": "CITATION_UNKNOWN_ID",
        "citation_marker_count": 1,
        "citation_parsed_count": 1,
        "citation_matched_count": 0,
        "citation_unknown_document_count": 0,
        "citation_unknown_chunk_count": 1,
        "citation_dropped_count": 0,
        "verified_context": "absent",
        "allowed_document_count": 0,
        "evidence_document_count": 1,
        "evidence_chunk_count": 1,
        # 질문 토큰 3개 중 1개가 겹침(InMemoryRetriever의 점수)
        "top_dense_score": pytest.approx(1 / 3),
        "dense_count": 1,
        "sparse_count": 0,
        "exact_count": 0,
        "rewrite_fallback": False,
        "citations_within_allowed": None,
        "output_truncated": None,
        "prompt_version": TUTOR_PROMPT_VERSION,
        "model_id": "test-model",
    }
    text = "\n".join(captured.messages)
    assert "tutor_latency " in text
    for secret in ("질문원문표식", "답변원문표식", "이전질문표식", "이전답변표식",
                   "abc123def457", "기회비용"):
        assert secret not in text


@pytest.mark.asyncio
async def test_service_resets_truncation_when_generation_is_skipped(captured):
    generator = _FixedGenerator("쓰이지 않음")
    generator.last_output_truncated = True  # 지난 요청의 값
    pipeline = MultiTurnRAG(
        history_manager=HistoryManager(),
        retriever=Retriever(InMemoryRetriever([])),
        answer_generator=generator,
    )
    await TutorService(pipeline).answer_internal(_internal_request())
    record = _grounding_lines(captured)[0]
    assert record["hold_reason"] == "NO_EVIDENCE"
    assert record["output_truncated"] is None


class _Response:
    def __init__(self, text, finish_reason=None, raw_dict=False):
        self.text = text
        choice = {"finish_reason": finish_reason}
        if raw_dict:
            self.raw = {"choices": [choice]}
        else:
            self.raw = SimpleNamespace(
                choices=[SimpleNamespace(**choice)], usage=None
            )


class _LLM:
    model_id = "fixture-model"

    def __init__(self, response):
        self.response = response

    async def acomplete(self, prompt):
        return self.response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,finish_reason,raw_dict,expected",
    [
        ("짧은 답", "stop", False, False),
        ("짧은 답", "length", False, True),
        ("짧은 답", "length", True, True),
        ("짧은 답", None, False, None),
        ("가" * 60, None, False, True),  # 글자 수 자르기 (10 * 5 = 50자)
        ("가" * 50, "stop", False, False),
    ],
)
async def test_answer_generator_reports_truncation(
    text, finish_reason, raw_dict, expected
):
    settings = Settings(llm_max_output_tokens=10)
    generator = AnswerGenerator(
        llm=_LLM(_Response(text, finish_reason, raw_dict)), settings=settings
    )
    answer = await generator.generate("q", "context")
    assert generator.last_output_truncated is expected
    assert answer == text[:50]


def test_latency_summary_ignores_grounding_lines():
    latency = (
        "2026-12-05 INFO app.services.tutor_service tutor_latency "
        + json.dumps(
            {
                "event": "tutor_latency",
                "request_id": "r1",
                "status": "completed",
                "end_to_end_ms": 100,
                "grounding_ms": 1,
                "stage_statuses": {"grounding_ms": "insufficient"},
            }
        )
    )
    grounding = "2026-12-05 INFO app.services.tutor_service tutor_grounding " + (
        json.dumps({"event": "tutor_grounding", "request_id": "r1",
                    "hold_reason": "CITATION_MISSING"})
    )
    raw_grounding = json.dumps({"event": "tutor_grounding", "request_id": "r1"})
    baseline = summarize(parse_latency_lines([latency]))
    mixed = summarize(parse_latency_lines([grounding, latency, raw_grounding]))
    assert mixed == baseline


@pytest.mark.asyncio
async def test_citations_within_allowed_for_verified_scope():
    from app.schemas.tutor import VerifiedTutorContext

    doc_b = _doc("DOC-B", "DOC-B:0123456789ab:0")
    answer = f"{BODY}\n[출처: DOC-A/DOC-A:abc123def456:0]"
    verified = VerifiedTutorContext(
        verificationStatus="VERIFIED", sourceDocumentIds=["DOC-A"]
    )
    result = await _pipeline([DOC_A, doc_b], answer).run_external(
        user_id="u", conversation_id="c", message="기회비용", history=[],
        verified_context=verified,
    )
    assert result.grounded is True
    assert result.grounding["verified_context"] == "verified"
    assert result.grounding["citations_within_allowed"] is True
    # 범위 밖 문서(DOC-B)는 검색 뒤에 빠지므로, 그 ID를 적은 답은 없는 ID로 보류된다.
    outside = f"{BODY}\n[출처: DOC-B/DOC-B:0123456789ab:0]"
    held = await _pipeline([DOC_A, doc_b], outside).run_external(
        user_id="u", conversation_id="c", message="기회비용", history=[],
        verified_context=verified,
    )
    assert held.citations == []
    assert held.grounding["hold_reason"] == "CITATION_UNKNOWN_ID"
    assert held.grounding["citations_within_allowed"] is True
    # 범위가 없는 자유 질문은 null.
    free = await _pipeline([DOC_A], answer).run_external(
        user_id="u", conversation_id="c", message="기회비용", history=[]
    )
    assert free.grounding["citations_within_allowed"] is None
