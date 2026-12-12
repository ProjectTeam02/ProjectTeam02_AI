"""질의·용어 임베딩의 프로세스 내 캐시.

키는 ``(provider, model, dimension, 텍스트)``다. 텍스트는 사용자 질문이므로 로그,
예외 메시지, 지표 어디에도 남기지 않는다. 남기는 것은 적중·미적중 건수뿐이다.

- 같은 텍스트를 동시에 요청하면 외부 호출은 한 번만 나간다.
- 실패한 호출은 저장하지 않는다.
- 저장된 벡터도 꺼낼 때 차원을 다시 확인한다. 차원 검사를 건너뛰지 않는다.
- ``max_entries``가 0이면 캐시를 쓰지 않고 매번 호출한다.
"""

from __future__ import annotations

import asyncio
from array import array
from collections import OrderedDict
from typing import Any, Awaitable, Callable

from llama_index.core.embeddings import BaseEmbedding
from pydantic import Field, PrivateAttr

from app.core.config import Settings
from app.core.exceptions import ConfigurationError

CacheKey = tuple[str, str, int, str]


class QueryEmbeddingCache:
    def __init__(self, max_entries: int):
        self.max_entries = max(0, int(max_entries))
        # float64 배열로 저장한다(값은 그대로, 파이썬 float 리스트보다 메모리가 작다).
        self._values: OrderedDict[CacheKey, array] = OrderedDict()
        self._inflight: dict[CacheKey, asyncio.Future] = {}
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._values)

    async def get(
        self, key: CacheKey, compute: Callable[[], Awaitable[list[float]]]
    ) -> list[float]:
        if self.max_entries == 0:
            self.misses += 1
            return await compute()
        cached = self._values.get(key)
        if cached is not None:
            self._values.move_to_end(key)
            self.hits += 1
            return _checked(cached, key[2])
        task = self._inflight.get(key)
        if task is not None:
            self.hits += 1
        else:
            self.misses += 1
            task = asyncio.ensure_future(compute())
            self._inflight[key] = task
            task.add_done_callback(lambda done: self._finish(key, done))
        # 한 호출자가 취소돼도 같은 텍스트를 기다리는 다른 요청의 호출은 계속된다.
        value = await asyncio.shield(task)
        return _checked(value, key[2])

    def _finish(self, key: CacheKey, task: asyncio.Future) -> None:
        self._inflight.pop(key, None)
        if task.cancelled():
            return
        if task.exception() is not None:  # 실패는 저장하지 않는다(예외는 호출자에게).
            return
        value = task.result()
        # 차원이 틀린 값은 저장하지 않는다(호출자는 오류를 받는다).
        if len(value) != key[2]:
            return
        self._values[key] = array("d", value)
        self._values.move_to_end(key)
        while len(self._values) > self.max_entries:
            self._values.popitem(last=False)


def _checked(vector, expected: int) -> list[float]:
    if len(vector) != expected:
        raise ConfigurationError(
            f"embedding dimension mismatch: expected {expected}, received {len(vector)}"
        )
    return list(vector)


def cache_key_prefix(settings: Settings) -> tuple[str, str, int]:
    model = (
        "deterministic-local"
        if settings.embedding_provider == "deterministic"
        else settings.embedding_model
    )
    return (settings.embedding_provider, model, settings.embedding_dimension)


class CachedQueryEmbedding(BaseEmbedding):
    """질의 임베딩만 캐시하고 나머지(문서 임베딩 등)는 안쪽 모델에 그대로 넘긴다."""

    inner: Any = Field(exclude=True)
    key_prefix: tuple[str, str, int]
    _cache: QueryEmbeddingCache = PrivateAttr()

    def __init__(self, inner, cache: QueryEmbeddingCache, key_prefix, **kwargs):
        super().__init__(
            inner=inner,
            key_prefix=tuple(key_prefix),
            model_name=getattr(inner, "model_name", "unknown"),
            embed_batch_size=getattr(inner, "embed_batch_size", 10),
            **kwargs,
        )
        self._cache = cache

    @property
    def cache(self) -> QueryEmbeddingCache:
        return self._cache

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return await self._cache.get(
            (*self.key_prefix, query), lambda: self.inner.aget_query_embedding(query)
        )

    def _get_query_embedding(self, query: str) -> list[float]:
        return self.inner.get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self.inner.get_text_embedding(text)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return await self.inner.aget_text_embedding(text)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self.inner.get_text_embeddings(texts)

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return await self.inner.aget_text_embeddings(texts)


async def cached_query_embedding(
    cache: QueryEmbeddingCache, settings: Settings, embed_model, text: str
) -> list[float]:
    """``embed_model``의 질의 임베딩을 ``cache``를 거쳐 얻는다."""
    return await cache.get(
        (*cache_key_prefix(settings), text),
        lambda: embed_model.aget_query_embedding(text),
    )


def with_query_cache(embed_model, settings: Settings, cache: QueryEmbeddingCache):
    """설정에서 캐시를 켰으면 질의 임베딩 캐시로 감싼다."""
    if cache.max_entries == 0:
        return embed_model
    return CachedQueryEmbedding(embed_model, cache, cache_key_prefix(settings))
