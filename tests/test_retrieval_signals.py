"""tutor_grounding에 남기는 검색 값이 맞고, 질문과 문서 내용이 새지 않는지 검사한다."""

from __future__ import annotations

import json
import logging

import pytest

from app.rag.grounding.citation_validator import CitationValidator
from app.rag.memory.history_manager import HistoryManager
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.retriever import Retriever
from app.schemas.tutor import VerifiedTutorContext
from app.services.tutor_service import TutorService
from tests.test_tutor_grounding_log import (
    BODY,
    HOLD_TEXT,
    NO_EVIDENCE_TEXT,
    _Capture,
    _doc,
    _FixedGenerator,
    _internal_request,
)

SIGNALS = (
    "top_dense_score",
    "dense_count",
    "sparse_count",
    "exact_count",
    "rewrite_fallback",
)
GOOD = f"{BODY}\n[출처: DOC-A/DOC-A:abc123def456:0]"


def scored(score, document_id="DOC-A", chunk_id="DOC-A:abc123def456:0", **kwargs):
    document = _doc(document_id, chunk_id, **kwargs)
    document.score = score
    return document


class Backend:
    def __init__(self, documents, exact=(), error=None):
        self.documents, self.exact, self.error = list(documents), list(exact), error

    async def retrieve(self, query, top_k=5, **scope):
        if self.error:
            raise self.error
        return self.documents

    async def retrieve_exact(self, terms, top_k=5, **scope):
        return self.exact


class Matcher:
    def match(self, query):
        return ["기회비용"]


def pipeline(retriever, answer=GOOD):
    return MultiTurnRAG(
        history_manager=HistoryManager(),
        retriever=retriever,
        answer_generator=_FixedGenerator(answer),
        citation_validator=CitationValidator(min_overlap=0.12),
    )


async def ask(target, message="기회비용이 뭐야?", history=(), **kwargs):
    return await target.run_external(
        user_id="u", conversation_id="c", message=message, history=list(history),
        **kwargs,
    )


def signals(result):
    return tuple(result.grounding[name] for name in SIGNALS)


@pytest.mark.asyncio
async def test_dense_only_keeps_the_best_similarity():
    docs = [scored(0.41), scored(0.62, "DOC-B", "B:0"), scored(None, "DOC-C", "C:0")]
    result = await ask(pipeline(Retriever(Backend(docs))))
    assert signals(result) == (0.62, 3, 0, 0, False)


@pytest.mark.asyncio
async def test_fusion_replaces_document_scores_but_not_the_signal():
    retriever = Retriever(
        Backend([scored(0.31)]),
        sparse_backend=Backend([scored(0.05), scored(0.04, "DOC-B", "B:0")]),
    )
    result = await ask(pipeline(retriever))
    assert signals(result) == (0.31, 1, 2, 0, False)
    # 합친 뒤의 score는 순위 점수라서 약한 근거도 1.0이 된다.
    assert result.retrieved_documents[0].score == 1.0


@pytest.mark.asyncio
async def test_exact_term_match_without_dense_result():
    retriever = Retriever(Backend([], exact=[scored(0.9)]), exact_matcher=Matcher())
    result = await ask(pipeline(retriever))
    # 용어 검색의 점수를 밀집 검색의 유사도로 적지 않는다.
    assert signals(result) == (None, 0, 0, 1, False)
    assert result.grounded


@pytest.mark.asyncio
async def test_failed_sparse_search_is_not_recorded_as_zero_results():
    retriever = Retriever(
        Backend([scored(0.5)]), sparse_backend=Backend([], error=RuntimeError("down"))
    )
    assert signals(await ask(pipeline(retriever))) == (0.5, 1, None, 0, False)


@pytest.mark.asyncio
async def test_rewrite_fallback_is_recorded():
    history = [
        {"role": "user", "content": "기회비용이 뭐야?"},
        {"role": "assistant", "content": BODY},
    ]
    target = pipeline(Retriever(Backend([scored(0.5)])))
    assert signals(await ask(target, "그게 무슨 관계야?", history))[-1] is True
    assert signals(await ask(target))[-1] is False


@pytest.mark.asyncio
async def test_reused_retriever_does_not_keep_the_previous_request():
    backend = Backend([scored(0.7)])
    target = pipeline(Retriever(backend, sparse_backend=Backend([scored(0.1)])))
    assert signals(await ask(target)) == (0.7, 1, 1, 0, False)

    blocked = VerifiedTutorContext(verificationStatus="BLOCKED", sourceDocumentIds=[])
    result = await ask(target, verified_context=blocked)
    assert signals(result) == (None,) * 5
    assert result.grounding["hold_reason"] == "RETRIEVAL_BLOCKED"
    assert result.answer == NO_EVIDENCE_TEXT

    backend.documents = []
    target.retriever.sparse_backend = None
    result = await ask(target)
    assert signals(result) == (None, 0, 0, 0, False)
    assert result.grounding["hold_reason"] == "NO_EVIDENCE"
    assert result.answer == NO_EVIDENCE_TEXT


@pytest.mark.asyncio
async def test_retrieval_that_did_not_run_is_null():
    retriever = Retriever(Backend([scored(0.7)]))
    await retriever.retrieve("기회비용")
    retriever.top_k = 0
    assert signals(await ask(pipeline(retriever))) == (None,) * 5


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [0.3, 0.95])
@pytest.mark.parametrize(
    "answer,reason", [(GOOD, "NONE"), (BODY, "CITATION_MISSING")]
)
async def test_signals_do_not_change_the_answer_or_the_verdict(score, answer, reason):
    result = await ask(pipeline(Retriever(Backend([scored(score)])), answer))
    assert result.grounding["hold_reason"] == reason
    assert result.grounded is (reason == "NONE")
    assert result.answer == (GOOD if reason == "NONE" else HOLD_TEXT)
    assert len(result.citations) == (1 if reason == "NONE" else 0)


@pytest.mark.asyncio
async def test_log_line_has_the_signals_and_no_text(monkeypatch):
    captured = _Capture()
    logger = logging.getLogger("app.services.tutor_service")
    monkeypatch.setattr(logger, "handlers", [*logger.handlers, captured])
    monkeypatch.setattr(logger, "isEnabledFor", lambda level: True)
    document = scored(0.44, content=f"{BODY} 문서내용표식")
    retriever = Retriever(Backend([document]), sparse_backend=Backend([document]))
    response = await TutorService(pipeline(retriever)).answer_internal(
        _internal_request()
    )
    assert response.grounding_status == "GROUNDED"
    text = "\n".join(captured.messages)
    (line,) = [m for m in captured.messages if m.startswith("tutor_grounding ")]
    record = json.loads(line.split(" ", 1)[1])
    assert tuple(record[name] for name in SIGNALS) == (0.44, 1, 1, 0, False)
    for secret in ("질문원문표식", "문서내용표식", "이전질문표식", "기회비용"):
        assert secret not in text
    # 새 값은 로그에만 있고 응답에는 나가지 않는다.
    body = response.model_dump_json(by_alias=True)
    assert not any(name in body for name in SIGNALS)
