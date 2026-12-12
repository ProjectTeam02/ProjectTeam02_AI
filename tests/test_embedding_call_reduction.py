"""임베딩 호출 줄이기 (지연 진단 D3-나): 질의 임베딩 캐시와 임베딩 없는 용어 검색.

실제 외부 호출은 하지 않는다.
"""

from __future__ import annotations

import asyncio

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError, RetrievalError
from app.rag.indexing.query_embedding_cache import (
    CachedQueryEmbedding,
    QueryEmbeddingCache,
    cache_key_prefix,
    with_query_cache,
)
from app.rag.retrieval.llamaindex_retriever import LlamaIndexRetriever
from tests.test_tutor_call_counts import _matches

APPROVED = get_settings().approved_review_status
DIM = 4
KEY = ("openrouter", "test/embed", DIM)


def _vector(value: float = 1.0) -> list[float]:
    return [value] + [0.0] * (DIM - 1)


class _Calls:
    def __init__(self, result=None, delay: float = 0.0, error: Exception | None = None):
        self.count = 0
        self.result = result or _vector()
        self.delay = delay
        self.error = error

    async def __call__(self):
        self.count += 1
        await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return list(self.result)


# ---------------------------------------------------------------- 캐시


@pytest.mark.asyncio
async def test_cache_hits_after_first_call_and_returns_copies():
    cache = QueryEmbeddingCache(8)
    compute = _Calls()
    first = await cache.get((*KEY, "q"), compute)
    first[0] = 99.0  # 호출자가 바꿔도 저장된 값은 그대로
    second = await cache.get((*KEY, "q"), compute)
    assert compute.count == 1
    assert second == _vector()
    assert (cache.hits, cache.misses) == (1, 1)


@pytest.mark.asyncio
async def test_concurrent_same_text_calls_external_once():
    cache = QueryEmbeddingCache(8)
    compute = _Calls(delay=0.02)
    results = await asyncio.gather(*[cache.get((*KEY, "q"), compute) for _ in range(5)])
    assert compute.count == 1
    assert results == [_vector()] * 5


@pytest.mark.asyncio
async def test_failures_are_not_cached_and_reach_every_waiter():
    cache = QueryEmbeddingCache(8)
    failing = _Calls(delay=0.01, error=RuntimeError("provider down"))
    outcomes = await asyncio.gather(
        cache.get((*KEY, "q"), failing),
        cache.get((*KEY, "q"), failing),
        return_exceptions=True,
    )
    assert failing.count == 1
    assert all(isinstance(item, RuntimeError) for item in outcomes)
    ok = _Calls()
    assert await cache.get((*KEY, "q"), ok) == _vector()
    assert ok.count == 1


@pytest.mark.asyncio
async def test_cancelled_caller_does_not_cancel_shared_call():
    cache = QueryEmbeddingCache(8)
    compute = _Calls(delay=0.05)
    waiter = asyncio.ensure_future(cache.get((*KEY, "q"), compute))
    other = asyncio.ensure_future(cache.get((*KEY, "q"), compute))
    await asyncio.sleep(0.01)
    waiter.cancel()
    assert await other == _vector()
    assert compute.count == 1


@pytest.mark.asyncio
async def test_lru_eviction_and_zero_disables_cache():
    cache = QueryEmbeddingCache(2)
    compute = _Calls()
    for text in ("a", "b", "a", "c"):  # c가 들어오면 가장 오래 안 쓴 b가 빠진다
        await cache.get((*KEY, text), compute)
    assert len(cache) == 2
    await cache.get((*KEY, "a"), compute)
    assert compute.count == 3
    await cache.get((*KEY, "b"), compute)
    assert compute.count == 4

    off = QueryEmbeddingCache(0)
    calls = _Calls()
    await off.get((*KEY, "q"), calls)
    await off.get((*KEY, "q"), calls)
    assert calls.count == 2 and len(off) == 0


@pytest.mark.asyncio
async def test_key_separates_provider_model_and_dimension():
    cache = QueryEmbeddingCache(8)
    compute = _Calls()
    await cache.get(("openrouter", "test/embed", DIM, "q"), compute)
    await cache.get(("openai", "test/embed", DIM, "q"), compute)
    await cache.get(("openrouter", "test/other", DIM, "q"), compute)
    assert compute.count == 3
    with pytest.raises(ConfigurationError):  # 차원이 다른 키는 저장된 값도 막힌다
        await cache.get(("openrouter", "test/embed", 8, "q"), _Calls())


@pytest.mark.asyncio
async def test_dimension_check_applies_to_cached_values_and_hides_the_query():
    cache = QueryEmbeddingCache(8)
    with pytest.raises(ConfigurationError) as raised:
        await cache.get((*KEY, "기준금리가 뭐야?"), _Calls(result=[1.0, 0.0]))
    assert "기준금리" not in str(raised.value)
    assert len(cache) == 0
    # 잘못된 차원 값이 저장됐더라도 꺼낼 때 다시 막는다.
    cache._values[(*KEY, "q")] = (1.0, 0.0)
    with pytest.raises(ConfigurationError):
        await cache.get((*KEY, "q"), _Calls())


class _InnerEmbedding:
    model_name = "inner"
    embed_batch_size = 10

    def __init__(self):
        self.query_calls = 0
        self.text_calls = 0

    async def aget_query_embedding(self, query):
        self.query_calls += 1
        return _vector()

    async def aget_text_embedding(self, text):
        self.text_calls += 1
        return _vector(2.0)


@pytest.mark.asyncio
async def test_wrapper_caches_queries_only_and_follows_setting():
    settings = Settings(
        _env_file=None,
        embedding_provider="openrouter",
        embedding_model="test/embed",
        embedding_dimension=DIM,
        query_embedding_cache_max_entries=4,
    )
    inner = _InnerEmbedding()
    wrapped = with_query_cache(inner, settings, QueryEmbeddingCache(4))
    assert isinstance(wrapped, CachedQueryEmbedding)
    assert wrapped.key_prefix == cache_key_prefix(settings) == KEY
    await wrapped.aget_query_embedding("q")
    await wrapped.aget_query_embedding("q")
    await wrapped.aget_text_embedding("doc")
    await wrapped.aget_text_embedding("doc")
    assert (inner.query_calls, inner.text_calls) == (1, 2)
    assert with_query_cache(inner, settings, QueryEmbeddingCache(0)) is inner


# ---------------------------------------------------------- 용어 검색


def _node(chunk_id: str, term: str, **metadata) -> TextNode:
    values = {
        "document_id": chunk_id.split(":")[0],
        "chunk_id": chunk_id,
        "term": term,
        "knowledge_scope": "global",
        "review_status": APPROVED,
        **metadata,
    }
    return TextNode(text=chunk_id, id_=chunk_id, metadata=values)


class _Index:
    """``vector_scores``는 용어 임베딩과의 유사도(pgvector 거리 순서) 자리."""

    def __init__(self, nodes, vector_scores):
        self.nodes = nodes
        self.vector_scores = vector_scores
        self.embedded: list[str] = []
        self.bundles: list[str] = []

    def as_retriever(self, similarity_top_k, filters):
        index = self

        class _Retriever:
            async def aretrieve(self, query):
                if getattr(query, "embedding", None) is None:
                    index.embedded.append(query)
                else:
                    index.bundles.append(query.query_str)
                await asyncio.sleep(0)
                hits = [
                    NodeWithScore(node=node, score=index.vector_scores[node.node_id])
                    for node in index.nodes
                    if _matches(node.metadata, filters)
                ]
                hits.sort(key=lambda item: item.score, reverse=True)
                return hits[:similarity_top_k]

        return _Retriever()


class _Manager:
    """운영 IndexManager처럼 용어 임베딩을 용어 캐시로 얻는다."""

    def __init__(self, index, with_term_cache=True, fail_term=None):
        self.index = index
        self.term_calls: list[str] = []
        self.fail_term = fail_term
        self.cache = QueryEmbeddingCache(16)
        if not with_term_cache:
            self.aget_term_embedding = None

    def get_or_create(self, collection=None):
        return self.index

    async def aget_term_embedding(self, term):
        async def compute():
            self.term_calls.append(term)
            if term == self.fail_term:
                raise RuntimeError("embedding down")
            return [1.0] + [0.0] * (get_settings().embedding_dimension - 1)

        return await self.cache.get((*cache_key_prefix(get_settings()), term), compute)


NODES = [
    _node("D1:h:0", "T1"),
    _node("D1:h:1", "T1"),
    _node("D1:h:2", "T1"),
    _node("D2:h:0", "T2"),
    _node("D2:h:1", "T2"),
    _node("D3:h:0", "T3"),
    _node("D4:h:0", "T1", review_status="draft"),
    _node("D5:h:0", "T1", knowledge_scope="scoped"),
]
SCORES = {
    "D1:h:0": 0.8,
    "D1:h:1": 0.5,
    "D1:h:2": 0.9,
    "D2:h:0": 0.6,
    "D2:h:1": 0.7,
    "D3:h:0": 0.9,
    "D4:h:0": 0.99,
    "D5:h:0": 0.99,
}


async def _exact(terms, *, manager=None, top_k=5, document_ids=None):
    manager = manager or _Manager(_Index(NODES, SCORES))
    retriever = LlamaIndexRetriever(manager, settings=get_settings())
    documents = await retriever.retrieve_exact(terms, top_k, document_ids=document_ids)
    return [item.chunk_id for item in documents], manager


CASES = [
    (["T1"], 5),
    (["T2"], 5),
    (["T3"], 5),
    (["T3", "T1", "T2"], 3),
    (["T1", "T2", "T3"], 10),
    (["T2", "T3"], 2),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("terms,top_k", CASES)
async def test_term_lookup_matches_the_previous_path_including_order(terms, top_k):
    """용어 캐시 경로와 예전 경로(용어마다 임베딩)가 순서까지 같다."""
    new, manager = await _exact(terms, top_k=top_k)
    old, old_manager = await _exact(
        terms,
        top_k=top_k,
        manager=_Manager(_Index(NODES, SCORES), with_term_cache=False),
    )
    assert new == old
    assert manager.index.embedded == []  # 인덱스 쪽에서 다시 임베딩하지 않음
    assert old_manager.index.embedded == list(terms)


@pytest.mark.asyncio
async def test_similarity_order_is_kept_for_multi_chunk_terms():
    chunks, _ = await _exact(["T1"])
    assert chunks == ["D1:h:2", "D1:h:0"]  # 거리 순 상위 2 (청크 순서가 아님)
    chunks, _ = await _exact(["T2"])
    assert chunks == ["D2:h:1", "D2:h:0"]


@pytest.mark.asyncio
async def test_term_embeddings_are_cached_across_calls_and_shared_concurrently():
    manager = _Manager(_Index(NODES, SCORES))
    await asyncio.gather(
        _exact(["T1", "T2"], manager=manager), _exact(["T1"], manager=manager)
    )
    await _exact(["T2", "T3"], manager=manager)
    assert sorted(manager.term_calls) == ["T1", "T2", "T3"]


@pytest.mark.asyncio
async def test_filters_keep_approval_scope_and_document_ids():
    chunks, _ = await _exact(["T1", "T2"], top_k=10)
    assert "D4:h:0" not in chunks  # 승인 상태가 아님
    assert "D5:h:0" not in chunks  # global이 아님
    scoped, _ = await _exact(["T1", "T2"], top_k=10, document_ids=["D2"])
    assert scoped == ["D2:h:1", "D2:h:0"]


@pytest.mark.asyncio
async def test_term_embedding_failure_is_exact_retrieval_error():
    manager = _Manager(_Index(NODES, SCORES), fail_term="T2")
    with pytest.raises(RetrievalError, match="exact term retrieval failed"):
        await _exact(["T1", "T2"], manager=manager)
    # 실패는 저장하지 않으므로 다음 요청에서 다시 시도한다.
    manager.fail_term = None
    assert (await _exact(["T2"], manager=manager))[0] == ["D2:h:1", "D2:h:0"]


@pytest.mark.asyncio
async def test_index_manager_term_cache_is_separate_from_query_cache():
    from app.rag.indexing.index_manager import IndexManager

    settings = Settings(
        _env_file=None,
        embedding_provider="deterministic",
        embedding_dimension=8,
        query_embedding_cache_max_entries=1,
        term_embedding_cache_max_entries=4,
    )
    manager = IndexManager(settings)
    await manager.aget_term_embedding("T1")
    await manager.embed_model().aget_query_embedding("question")
    await manager.aget_term_embedding("T1")
    assert (manager.term_cache.misses, manager.term_cache.hits) == (1, 1)
    assert (manager.query_cache.misses, len(manager.query_cache)) == (1, 1)
