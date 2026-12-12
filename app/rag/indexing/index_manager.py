# 파일 역할: LlamaIndex 기반 RAG 검색·생성·메모리·인덱싱 기능을 제공합니다.
from __future__ import annotations

from app.core.config import Settings, get_settings
from app.rag.indexing.embedding_model import EmbeddingModelFactory
from app.rag.indexing.query_embedding_cache import (
    QueryEmbeddingCache,
    with_query_cache,
)
from app.rag.indexing.vector_store import VectorStoreFactory


class IndexManager:
    """Create and cache LlamaIndex indexes for a pgvector collection."""

    def __init__(
        self,
        settings: Settings | None = None,
        vector_store_factory=None,
        embedding_factory=None,
    ):
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        self.settings = settings or get_settings()
        self.vector_store_factory = vector_store_factory or VectorStoreFactory(
            self.settings
        )
        self.embedding_factory = embedding_factory or EmbeddingModelFactory(
            self.settings
        )
        self._indexes = {}
        self._embed_model = None
        # 질의 임베딩 캐시. 관리자가 프로세스에서 공유되므로 요청 사이에 살아 있다.
        self.query_cache = QueryEmbeddingCache(
            self.settings.query_embedding_cache_max_entries
        )

    def embed_model(self):
        """이 관리자가 만드는 모든 인덱스가 함께 쓰는 임베딩 모델(한 번만 생성)."""
        if self._embed_model is None:
            self._embed_model = with_query_cache(
                self.embedding_factory.create(), self.settings, self.query_cache
            )
        return self._embed_model

    def get_or_create(self, collection: str | None = None):
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        collection = collection or self.settings.vector_store_collection
        if collection not in self._indexes:
            from llama_index.core import VectorStoreIndex

            vector_store = self.vector_store_factory.create(collection)
            self._indexes[collection] = VectorStoreIndex.from_vector_store(
                vector_store, embed_model=self.embed_model()
            )
        return self._indexes[collection]

    async def aclose(self) -> None:
        """만든 벡터 저장소의 연결 풀을 닫는다."""
        indexes, self._indexes = self._indexes, {}
        for index in indexes.values():
            close = getattr(getattr(index, "vector_store", None), "close", None)
            if close is not None:
                await close()
