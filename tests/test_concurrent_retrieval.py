"""검색 호출 동시 실행 (지연 진단 D3-다).

호출마다 지연을 넣은 가짜 백엔드로, 검색 단계 시간이 호출 시간의 합이 아니라
가장 긴 호출에 가깝다는 것과, 결과·오류의 뜻이 예전과 같다는 것을 확인한다.
실제 외부 호출은 하지 않는다.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from time import perf_counter

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from app.core.config import get_settings
from app.core.exceptions import RetrievalError
from app.rag.retrieval.llamaindex_retriever import LlamaIndexRetriever
from app.rag.retrieval.retriever import Retriever
from app.rag.retrieval.types import RetrievedDocument
from tests.test_tutor_call_counts import _matches

APPROVED = get_settings().approved_review_status
DELAY = 0.1
SCOPE = {"concept_codes": ["C1"]}


def _doc(doc_id: str, *, scope: str = "scoped", term: str | None = None, method="v"):
    return RetrievedDocument(
        content=f"{doc_id} 본문",
        source="fixture",
        score=0.9,
        document_id=doc_id,
        chunk_id=f"{doc_id}:0",
        concept_code="C1" if scope == "scoped" else None,
        knowledge_scope=scope,
        review_status=APPROVED,
        term=term,
        retrieval_method=method,
    )


class _Tracker:
    def __init__(self):
        self.active = 0
        self.peak = 0
        self.calls: list[str] = []

    async def run(self, name: str, delay: float):
        self.calls.append(name)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(delay)
        finally:
            self.active -= 1


class _Dense:
    def __init__(self, tracker, delays=None, fail=None):
        self.tracker = tracker
        self.delays = delays or {}
        self.fail = fail or set()

    async def retrieve(
        self,
        query,
        top_k=5,
        concept_id=None,
        stage_id=None,
        concept_codes=None,
        document_ids=None,
    ):
        kind = "dense_scoped" if concept_codes else "dense_global"
        await self.tracker.run(kind, self.delays.get(kind, DELAY))
        if kind in self.fail:
            raise RuntimeError(kind)
        if concept_codes:
            return [_doc("S1"), _doc("S2")]
        return [_doc("G1", scope="global"), _doc("S1")]

    async def retrieve_exact(
        self,
        terms,
        top_k=5,
        concept_id=None,
        stage_id=None,
        concept_codes=None,
        document_ids=None,
    ):
        kind = "exact_scoped" if concept_codes else "exact_global"
        await self.tracker.run(kind, self.delays.get(kind, DELAY))
        if kind in self.fail:
            raise RetrievalError("exact term retrieval failed")
        return [_doc("T1", scope="global", term="T", method="exact")]


class _Sparse:
    def __init__(self, tracker, delays=None, fail=None):
        self.tracker = tracker
        self.delays = delays or {}
        self.fail = fail or set()

    async def retrieve(
        self,
        query,
        top_k=5,
        concept_id=None,
        stage_id=None,
        concept_codes=None,
        document_ids=None,
    ):
        kind = "sparse_scoped" if concept_codes else "sparse_global"
        await self.tracker.run(kind, self.delays.get(kind, DELAY))
        if kind in self.fail:
            raise RuntimeError(kind)
        return [_doc("S2"), _doc("G1", scope="global")]


class _Catalog:
    def match(self, query):
        return ["T"]


def _retriever(tracker, delays=None, fail=None, sparse=True):
    return Retriever(
        _Dense(tracker, delays, fail),
        5,
        exact_matcher=_Catalog(),
        sparse_backend=_Sparse(tracker, delays, fail) if sparse else None,
    )


def _keys(documents):
    return [(item.document_id, item.chunk_id) for item in documents]


@pytest.mark.asyncio
async def test_retrieval_time_is_close_to_the_longest_call_not_the_sum():
    tracker = _Tracker()
    started = perf_counter()
    documents = await _retriever(tracker).retrieve("q", **SCOPE)
    elapsed = perf_counter() - started

    assert sorted(tracker.calls) == sorted(
        [
            "dense_scoped",
            "dense_global",
            "sparse_scoped",
            "sparse_global",
            "exact_scoped",
            "exact_global",
        ]
    )
    # 순서대로라면 6 × 0.1초. 동시 실행이면 가장 긴 호출 하나(0.1초)에 가깝다.
    assert elapsed < DELAY * 2.5
    assert tracker.peak == 6
    assert documents


@pytest.mark.asyncio
async def test_result_order_does_not_depend_on_which_call_finishes_first():
    kinds = ["dense_scoped", "dense_global", "sparse_scoped", "sparse_global"]
    kinds += ["exact_scoped", "exact_global"]
    outcomes = set()
    strategies = set()
    for permutation in itertools.islice(itertools.permutations(kinds), 0, 720, 97):
        delays = {kind: 0.005 * rank for rank, kind in enumerate(permutation)}
        retriever = _retriever(_Tracker(), delays)
        outcomes.add(tuple(_keys(await retriever.retrieve("q", **SCOPE))))
        strategies.add(retriever.last_strategy)
    assert len(outcomes) == 1
    assert strategies == {"HYBRID_RRF"}


@pytest.mark.asyncio
async def test_unscoped_request_runs_dense_sparse_and_exact_together():
    tracker = _Tracker()
    started = perf_counter()
    await _retriever(tracker).retrieve("q")
    assert sorted(tracker.calls) == ["dense_global", "exact_global", "sparse_global"]
    assert perf_counter() - started < DELAY * 2
    assert tracker.peak == 3


@pytest.mark.asyncio
async def test_dense_failure_is_retrieval_error_even_if_others_succeed():
    for failing in ("dense_scoped",):
        with pytest.raises(RetrievalError, match="retrieval failed"):
            await _retriever(_Tracker(), fail={failing}).retrieve("q", **SCOPE)
    with pytest.raises(RetrievalError, match="retrieval failed"):
        await _retriever(_Tracker(), fail={"dense_global"}).retrieve("q")


@pytest.mark.asyncio
async def test_optional_global_dense_failure_keeps_scoped_results():
    retriever = _retriever(_Tracker(), fail={"dense_global"})
    documents = await retriever.retrieve("q", **SCOPE)
    assert documents
    assert retriever.last_trace["global_error"] == "RuntimeError"


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.mark.asyncio
async def test_sparse_failure_warns_and_continues_with_dense():
    # 앱 로깅 설정이 전파를 끌 수 있어 caplog 대신 로거에 직접 붙인다.
    records = _Records()
    retriever_logger = logging.getLogger("app.rag.retrieval.retriever")
    retriever_logger.addHandler(records)
    try:
        failing = _retriever(_Tracker(), fail={"sparse_scoped"})
        documents = await failing.retrieve("q", **SCOPE)
    finally:
        retriever_logger.removeHandler(records)
    without_sparse = _retriever(_Tracker(), sparse=False)
    expected = await without_sparse.retrieve("q", **SCOPE)

    assert _keys(documents) == _keys(expected)
    assert failing.last_trace["sparse_error"] == "RuntimeError"
    assert failing.last_strategy == "HYBRID_EXACT_VECTOR"
    assert records.messages == ["sparse retrieval unavailable; using dense results"]


@pytest.mark.asyncio
async def test_exact_errors_keep_their_meaning():
    # 범위 용어 검색 실패는 그대로 올라간다.
    with pytest.raises(RetrievalError, match="exact term retrieval failed"):
        await _retriever(_Tracker(), fail={"exact_scoped"}).retrieve("q", **SCOPE)
    # 전역 용어 검색 실패는 trace에만 남고 범위 결과로 계속한다.
    retriever = _retriever(_Tracker(), fail={"exact_global"})
    assert await retriever.retrieve("q", **SCOPE)
    assert retriever.last_trace["exact_global_error"] == "RetrievalError"


# ----------------------------------------------- LlamaIndexRetriever 내부


class _DelayedIndex:
    def __init__(self, tracker, fail_global=False):
        self.tracker = tracker
        self.fail_global = fail_global
        self.nodes = [
            NodeWithScore(
                node=TextNode(
                    text=node_id,
                    id_=node_id,
                    metadata={
                        "document_id": node_id,
                        "chunk_id": f"{node_id}:0",
                        "review_status": APPROVED,
                        "concept_code": code,
                        "knowledge_scope": scope,
                    },
                ),
                score=score,
            )
            for node_id, score, code, scope in [
                ("S1", 0.9, "C1", "scoped"),
                ("G1", 0.8, None, "global"),
                ("S2", 0.7, "C1", "scoped"),
            ]
        ]

    def as_retriever(self, similarity_top_k, filters):
        index = self
        is_global = any(item.key == "knowledge_scope" for item in filters.filters)

        class _R:
            async def aretrieve(self, query):
                await index.tracker.run("global" if is_global else "scoped", DELAY)
                if is_global and index.fail_global:
                    raise RuntimeError("global down")
                return [
                    item
                    for item in index.nodes
                    if _matches(item.node.metadata, filters)
                ][:similarity_top_k]

        return _R()


class _Manager:
    def __init__(self, index):
        self.index = index

    def get_or_create(self, collection=None):
        return self.index


@pytest.mark.asyncio
async def test_llamaindex_scoped_and_global_queries_run_together():
    tracker = _Tracker()
    retriever = LlamaIndexRetriever(
        _Manager(_DelayedIndex(tracker)), settings=get_settings()
    )
    started = perf_counter()
    documents = await retriever.retrieve("q", 5, concept_codes=["C1"])
    assert perf_counter() - started < DELAY * 1.8
    assert tracker.peak == 2
    assert [item.document_id for item in documents] == ["S1", "G1", "S2"]


@pytest.mark.asyncio
async def test_llamaindex_global_failure_is_still_vector_retrieval_error():
    retriever = LlamaIndexRetriever(
        _Manager(_DelayedIndex(_Tracker(), fail_global=True)),
        settings=get_settings(),
    )
    with pytest.raises(RetrievalError, match="vector retrieval failed"):
        await retriever.retrieve("q", 5, concept_codes=["C1"])
