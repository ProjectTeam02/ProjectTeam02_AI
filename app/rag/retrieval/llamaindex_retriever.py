# 파일 역할: LlamaIndex 기반 RAG 검색·생성·메모리·인덱싱 기능을 제공합니다.
from __future__ import annotations

import asyncio
import logging

from app.core.config import Settings, get_settings
from app.core.exceptions import RetrievalError
from app.rag.retrieval.types import RetrievedDocument

logger = logging.getLogger(__name__)


class LlamaIndexRetriever:
    # 클래스 역할: 관련 상태와 동작을 하나의 객체로 묶습니다.
    def __init__(self, index_manager=None, settings: Settings | None = None):
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        self.settings = settings or get_settings()
        self.index_manager = index_manager

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        concept_id: str | None = None,
        stage_id: str | None = None,
        concept_codes: list[str] | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedDocument]:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        try:
            manager = self.index_manager
            if manager is None:
                from app.rag.indexing.index_manager import IndexManager

                manager = IndexManager(self.settings)
                self.index_manager = manager
            index = manager.get_or_create(self.settings.vector_store_collection)
            from llama_index.core.vector_stores import MetadataFilters

            filters = self._filters(concept_id, stage_id, concept_codes, document_ids)
            llama_retriever = index.as_retriever(
                similarity_top_k=top_k, filters=MetadataFilters(filters=filters)
            )
            if not (concept_id or stage_id or concept_codes):
                nodes = await llama_retriever.aretrieve(query)
            else:
                from llama_index.core.vector_stores import MetadataFilter

                # Global Knowledge is a fallback/reference corpus. It is not
                # concept-coded, so a scoped concept code must not hide it.
                global_filters = self._filters(None, None, None, document_ids)
                global_filters.append(
                    MetadataFilter(key="knowledge_scope", value="global")
                )
                global_retriever = index.as_retriever(
                    similarity_top_k=top_k,
                    filters=MetadataFilters(filters=global_filters),
                )
                # 범위 검색과 전역 검색을 동시에 실행한다(같은 질의 임베딩은
                # 캐시가 한 번만 부른다). 병합 순서는 예전과 같다.
                nodes, global_nodes = await asyncio.gather(
                    llama_retriever.aretrieve(query),
                    global_retriever.aretrieve(query),
                    return_exceptions=True,
                )
                # 예전처럼 어느 쪽이 실패해도 밀집 검색 실패로 올린다(범위 쪽 우선).
                for outcome in (nodes, global_nodes):
                    if isinstance(outcome, BaseException):
                        raise outcome
                seen = {self._node_key(item) for item in nodes}
                nodes.extend(
                    item for item in global_nodes if self._node_key(item) not in seen
                )
                nodes = sorted(
                    nodes,
                    key=lambda item: item.score if item.score is not None else -1.0,
                    reverse=True,
                )[:top_k]
        except Exception as exc:
            logger.exception("LlamaIndex retrieval failed")
            raise RetrievalError("vector retrieval failed") from exc

        return [
            self._document(item, "vector")
            for item in nodes
            if item.score is not None
            and float(item.score) >= self.settings.retrieval_min_score
        ]

    async def retrieve_exact(
        self,
        terms: list[str],
        top_k: int = 5,
        concept_id: str | None = None,
        stage_id: str | None = None,
        concept_codes: list[str] | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedDocument]:
        """용어가 같은 승인 청크를 임베딩 없이 메타데이터로 찾는다.

        필터는 벡터 검색과 같은 승인 상태·``document_ids``에 ``term``과
        ``knowledge_scope=global``을 더한 것이다(용어 카탈로그는 Global Knowledge라
        개념 범위로 좁히지 않는다). 용어마다 청크 순서(chunk index, 그다음 chunk ID)로
        최대 ``per_term_limit``개를 쓴다. 벡터 저장소가 메타데이터 조회를 지원하지
        않으면 예전처럼 용어를 임베딩해 찾는다.
        """
        if not terms:
            return []
        try:
            manager = self.index_manager
            if manager is None:
                from app.rag.indexing.index_manager import IndexManager

                manager = IndexManager(self.settings)
                self.index_manager = manager
            index = manager.get_or_create(self.settings.vector_store_collection)
            from llama_index.core.vector_stores import (
                FilterOperator,
                MetadataFilter,
                MetadataFilters,
            )

            per_term_limit = max(1, min(2, top_k))
            base_filters = self._filters(None, None, None, document_ids)
            base_filters.append(MetadataFilter(key="knowledge_scope", value="global"))
            aget_nodes = getattr(
                getattr(index, "vector_store", None), "aget_nodes", None
            )
            if aget_nodes is None:
                return await self._retrieve_exact_by_vector(
                    index, terms, top_k, per_term_limit, base_filters
                )
            unique_terms = list(dict.fromkeys(terms))
            nodes = await aget_nodes(
                filters=MetadataFilters(
                    filters=[
                        *base_filters,
                        MetadataFilter(
                            key="term", value=unique_terms, operator=FilterOperator.IN
                        ),
                    ]
                )
            )
            by_term: dict[str, list] = {}
            for node in nodes:
                by_term.setdefault(str((node.metadata or {}).get("term")), []).append(
                    node
                )
            from llama_index.core.schema import NodeWithScore

            results: list[RetrievedDocument] = []
            for term in terms:
                chosen = sorted(by_term.get(term, []), key=_chunk_order)
                results.extend(
                    self._document(NodeWithScore(node=node, score=None), "exact")
                    for node in chosen[:per_term_limit]
                )
                if len(results) >= top_k:
                    break
            return results[:top_k]
        except Exception as exc:
            logger.exception("LlamaIndex exact term retrieval failed")
            raise RetrievalError("exact term retrieval failed") from exc

    async def _retrieve_exact_by_vector(
        self, index, terms, top_k, per_term_limit, base_filters
    ) -> list[RetrievedDocument]:
        from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

        results: list[RetrievedDocument] = []
        for term in terms:
            filters = [*base_filters, MetadataFilter(key="term", value=term)]
            retriever = index.as_retriever(
                similarity_top_k=per_term_limit,
                filters=MetadataFilters(filters=filters),
            )
            nodes = await retriever.aretrieve(term)
            results.extend(self._document(item, "exact") for item in nodes)
            if len(results) >= top_k:
                break
        return results[:top_k]

    def _filters(
        self,
        concept_id: str | None,
        stage_id: str | None,
        concept_codes: list[str] | None = None,
        document_ids: list[str] | None = None,
    ):
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        from llama_index.core.vector_stores import FilterOperator, MetadataFilter

        filters = [
            MetadataFilter(
                key="review_status", value=self.settings.approved_review_status
            )
        ]
        if concept_id:
            filters.append(MetadataFilter(key="concept_id", value=concept_id))
        if stage_id:
            filters.append(MetadataFilter(key="stage_id", value=stage_id))
        if concept_codes:
            filters.append(
                MetadataFilter(
                    key="concept_code",
                    value=concept_codes,
                    operator=FilterOperator.IN,
                )
            )
        if document_ids:
            filters.append(
                MetadataFilter(
                    key="document_id",
                    value=document_ids,
                    operator=FilterOperator.IN,
                )
            )
        return filters

    @staticmethod
    def _document(item, retrieval_method: str) -> RetrievedDocument:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        node = item.node
        metadata = node.metadata or {}
        printed_page = metadata.get("printed_page")
        return RetrievedDocument(
            content=node.get_content(),
            source=str(metadata.get("source", "unknown")),
            score=(
                1.0
                if retrieval_method == "exact"
                else float(item.score)
                if item.score is not None
                else None
            ),
            document_id=str(
                metadata.get("document_id", node.ref_doc_id or "unknown-document")
            ),
            chunk_id=str(metadata.get("chunk_id", node.node_id)),
            title=metadata.get("title"),
            version=metadata.get("document_version") or metadata.get("version") or None,
            source_id=metadata.get("source_id") or None,
            source_url=metadata.get("source_url") or None,
            concept_id=metadata.get("concept_id") or None,
            concept_code=metadata.get("concept_code") or None,
            stage_id=metadata.get("stage_id") or None,
            review_status=str(metadata.get("review_status", "")),
            license=metadata.get("license") or None,
            published_at=metadata.get("published_at") or None,
            updated_at=metadata.get("updated_at") or None,
            content_hash=metadata.get("content_hash") or None,
            term=metadata.get("term") or None,
            term_kr=metadata.get("term_kr") or None,
            term_en=metadata.get("term_en") or None,
            publisher=metadata.get("publisher") or None,
            document_name=metadata.get("document") or None,
            edition=metadata.get("edition") or None,
            printed_page=int(printed_page) if printed_page else None,
            related_terms=list(metadata.get("related_terms") or []),
            knowledge_scope=str(metadata.get("knowledge_scope", "scoped")),
            retrieval_method=retrieval_method,
        )

    @staticmethod
    def _node_key(item) -> tuple[str, str]:
        metadata = item.node.metadata or {}
        return (
            str(
                metadata.get("document_id", item.node.ref_doc_id or "unknown-document")
            ),
            str(metadata.get("chunk_id", item.node.node_id)),
        )


def _chunk_order(node) -> tuple[int, str]:
    """청크 ID ``document_id:content_hash:index``의 index 순, 그다음 청크 ID 순."""
    metadata = node.metadata or {}
    chunk_id = str(metadata.get("chunk_id", node.node_id))
    tail = chunk_id.rsplit(":", 1)[-1]
    return (int(tail) if tail.isdigit() else 1 << 30, chunk_id)
