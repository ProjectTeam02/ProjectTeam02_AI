"""튜터 요청 하나가 외부 API를 몇 번 부르는지 센다 (지연 진단 D0-4).

실제 외부 호출은 하지 않는다. 운영과 같은 객체(``TutorService``, ``MultiTurnRAG``,
``Retriever``, ``LlamaIndexRetriever``, ``BOKTermCatalog``, ``QueryRewriter``,
``AnswerGenerator``)를 쓰고, 바깥 경계만 호출을 세는 가짜로 바꾼다.

- 임베딩 모델: ``aget_query_embedding`` 호출 수를 센다.
- 벡터 인덱스: LlamaIndex ``VectorIndexRetriever``처럼 ``aretrieve`` 한 번에 질의
  임베딩을 한 번 부르고, 메타데이터 필터(EQ, IN)를 적용한 뒤 고정 점수 순으로 돌려준다.
  (LlamaIndex 메모리 저장소는 ``document_id`` 메타데이터를 덮어써 IN 필터를 재현할 수
  없어서 쓰지 않는다.)
- 희소 검색(PostgreSQL FTS): 임베딩 없이 DB 조회 수만 센다.
- LLM: ``acomplete`` 호출 수를 센다.

서비스는 운영 의존성 주입과 같은 ``build_tutor_service``로 만든다.

``BASELINE``은 지금 코드의 값이다. 호출 수를 줄이는 변경은 이 표의 호출 수만
바꾸고, 반환 문서와 순서(``documents``)는 그대로 두어야 한다.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import FilterOperator

from app.api.dependencies import build_tutor_service
from app.api.tutor_resources import TutorResources
from app.core.config import get_settings
from app.rag.indexing.query_embedding_cache import (
    QueryEmbeddingCache,
    cached_query_embedding,
    with_query_cache,
)
from app.rag.ingestion.bok_terms_loader import BOKTermCatalog
from app.rag.retrieval.llamaindex_retriever import LlamaIndexRetriever
from app.rag.retrieval.types import RetrievedDocument
from app.schemas.tutor import InternalTutorRequest
from app.services.tutor_service import TutorService

APPROVED = get_settings().approved_review_status

# (node_id, 고정 점수, 본문, 메타데이터). 점수는 질의와 무관하게 고정해 순서를
# 결정적으로 만든다. retrieval_min_score(기본 0.3) 아래인 청크는 밀집 검색에서
# 빠지고, 용어 문서는 용어 검색으로만 들어온다.
NODES = [
    (
        "DOC-RATE:0",
        0.90,
        "기준금리 중앙은행 정책금리",
        {
            "document_id": "DOC-RATE",
            "chunk_id": "DOC-RATE:0",
            "concept_code": "C-RATE",
            "knowledge_scope": "scoped",
            "related_terms": ["콜금리", "시장금리"],
        },
    ),
    (
        "BOK-BASE:0",
        0.85,
        "기준금리 정의",
        {
            "document_id": "BOK-BASE",
            "chunk_id": "BOK-BASE:0",
            "term": "기준금리",
            "knowledge_scope": "global",
            "related_terms": ["콜금리", "시장금리"],
        },
    ),
    (
        "DOC-OTHER:0",
        0.28,
        "환율 교환 비율",
        {
            "document_id": "DOC-OTHER",
            "chunk_id": "DOC-OTHER:0",
            "concept_code": "C-OTHER",
            "knowledge_scope": "scoped",
        },
    ),
    (
        "DOC-RATE:1",
        0.70,
        "기준금리 대출 금리",
        {
            "document_id": "DOC-RATE",
            "chunk_id": "DOC-RATE:1",
            "concept_code": "C-RATE",
            "knowledge_scope": "scoped",
        },
    ),
    (
        "BOK-CALL:0",
        0.25,
        "콜금리 정의",
        {
            "document_id": "BOK-CALL",
            "chunk_id": "BOK-CALL:0",
            "term": "콜금리",
            "knowledge_scope": "global",
        },
    ),
    (
        "BOK-MARKET:0",
        0.20,
        "시장금리 정의",
        {
            "document_id": "BOK-MARKET",
            "chunk_id": "BOK-MARKET:0",
            "term": "시장금리",
            "knowledge_scope": "global",
        },
    ),
    (
        "DOC-DRAFT:0",
        0.95,
        "기준금리 초안",
        {
            "document_id": "DOC-DRAFT",
            "chunk_id": "DOC-DRAFT:0",
            "concept_code": "C-RATE",
            "knowledge_scope": "scoped",
            "review_status": "draft",
        },
    ),
]


def _catalog_row(document_id: str, term: str) -> dict:
    content = f"용어: {term}\n정의: {term}의 검증용 정의"
    return {
        "id": document_id,
        "document_id": document_id,
        "source_id": "FIXTURE-TERMS",
        "document_version": "2026",
        "title": term,
        "term": term,
        "term_kr": term,
        "term_en": None,
        "definition": f"{term}의 검증용 정의",
        "content": content,
        "publisher": "fixture",
        "document": "fixture terms",
        "edition": "2026",
        "printed_page": 1,
        "related_terms": [],
        "review_flags": [],
        "review_status": APPROVED,
        "source_url": "https://example.invalid/terms",
        "license": "fixture",
        "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }


CATALOG_ROWS = [
    _catalog_row("BOK-BASE", "기준금리"),
    _catalog_row("BOK-CALL", "콜금리"),
    _catalog_row("BOK-MARKET", "시장금리"),
]


TERMS = {"기준금리", "콜금리", "시장금리"}


class CountingEmbedding:
    """호출 수만 센다. 텍스트는 용어인지 아닌지만 보고 저장하지 않는다."""

    def __init__(self):
        self.calls = 0
        self.term_calls = 0

    async def aget_query_embedding(self, query: str) -> list[float]:
        self.calls += 1
        if query in TERMS:
            self.term_calls += 1
        return [1.0] + [0.0] * (get_settings().embedding_dimension - 1)


def _matches(metadata: dict, filters) -> bool:
    for item in filters.filters:
        value = metadata.get(item.key)
        if item.operator == FilterOperator.IN:
            if value not in item.value:
                return False
        elif value != item.value:
            return False
    return True


class _FakeVectorRetriever:
    def __init__(self, index, top_k, filters):
        self.index = index
        self.top_k = top_k
        self.filters = filters

    async def aretrieve(self, query):
        # LlamaIndex처럼 QueryBundle에 임베딩이 있으면 다시 임베딩하지 않는다.
        if getattr(query, "embedding", None) is None:
            await self.index.embed_model.aget_query_embedding(
                getattr(query, "query_str", query)
            )
        self.index.vector_queries += 1
        hits = [
            NodeWithScore(node=node, score=score)
            for node, score in self.index.nodes
            if _matches(node.metadata, self.filters)
        ]
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[: self.top_k]


class FakeVectorIndex:
    def __init__(self, embed_model):
        self.embed_model = embed_model
        self.vector_queries = 0
        self.nodes = []
        for node_id, score, text, metadata in NODES:
            values = {"review_status": APPROVED, "source": "fixture", **metadata}
            node = TextNode(text=text, id_=node_id, metadata=values)
            self.nodes.append((node, score))

        self.counting = embed_model

    def as_retriever(self, similarity_top_k, filters):
        return _FakeVectorRetriever(self, similarity_top_k, filters)


class FakeIndexManager:
    """운영 IndexManager처럼 용어 임베딩을 용어 캐시로 얻는다."""

    def __init__(self, index, settings=None):
        self.index = index
        self.settings = settings or get_settings()
        self.term_cache = QueryEmbeddingCache(
            self.settings.term_embedding_cache_max_entries
        )

    def get_or_create(self, collection=None):
        return self.index

    async def aget_term_embedding(self, term):
        return await cached_query_embedding(
            self.term_cache, self.settings, self.index.counting, term
        )


class CountingSparse:
    """PostgreSQL FTS 자리. 임베딩을 부르지 않고 DB 조회 수만 센다.

    본문의 단어가 질의에 그대로 들어 있는 승인 청크를, 겹친 단어 수와 node_id 순으로
    돌려준다.
    """

    def __init__(self, index):
        self.index = index
        self.calls = 0

    async def retrieve(
        self,
        query,
        top_k=5,
        concept_id=None,
        stage_id=None,
        concept_codes=None,
        document_ids=None,
    ):
        self.calls += 1
        scored = []
        for node, _ in self.index.nodes:
            metadata = node.metadata
            if metadata["review_status"] != APPROVED:
                continue
            if concept_codes and metadata.get("concept_code") not in concept_codes:
                continue
            if document_ids and metadata["document_id"] not in document_ids:
                continue
            overlap = sum(1 for word in node.text.split() if word in query)
            if overlap:
                scored.append((-overlap, node.node_id, node))
        scored.sort(key=lambda item: item[:2])
        return [
            LlamaIndexRetriever._document(NodeWithScore(node=node, score=0.5), "sparse")
            for _, _, node in scored[:top_k]
        ]


class CountingLLM:
    model_id = "fake-model"

    def __init__(self):
        self.calls = 0

    async def acomplete(self, prompt: str):
        self.calls += 1
        # 재작성 프롬프트에는 한 줄짜리 검색어를, 답변 프롬프트에는 고정 답변을 준다.
        if "컨텍스트:" in prompt:
            text = "기준금리는 중앙은행이 정하는 정책금리예요.\n[출처: 1]"
        else:
            text = "기준금리를 쉬운 말로 설명"
        return SimpleNamespace(text=text, raw=None)


class _CapturingContextBuilder:
    """운영 ContextBuilder를 그대로 쓰고, 생성에 넘어간 문서만 기록한다."""

    def __init__(self, inner):
        self.inner = inner
        self.documents: list[RetrievedDocument] | None = None

    def build(self, *args, **kwargs):
        self.documents = list(kwargs.get("retrieved_context") or [])
        return self.inner.build(*args, **kwargs)


@dataclass
class Harness:
    service: TutorService
    embedding: CountingEmbedding
    index: FakeVectorIndex
    sparse: CountingSparse
    llm: CountingLLM
    context: _CapturingContextBuilder
    resources: TutorResources


def _catalog(tmp_path) -> BOKTermCatalog:
    catalog_path = tmp_path / "terms.jsonl"
    catalog_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in CATALOG_ROWS),
        encoding="utf-8",
    )
    return BOKTermCatalog(catalog_path, APPROVED)


def _resources(
    tmp_path, top_k: int | None = None, llm=None, cache_entries: int | None = None
) -> TutorResources:
    """운영 DI(build_tutor_service)에 넣을 공유 자원. 바깥 경계만 가짜다.

    임베딩 모델은 운영 IndexManager와 같은 ``with_query_cache``로 감싼다.
    """
    settings = get_settings()
    if top_k is not None:
        settings = settings.model_copy(update={"retrieval_top_k": top_k})
    if cache_entries is not None:
        settings = settings.model_copy(
            update={"query_embedding_cache_max_entries": cache_entries}
        )
    counting = CountingEmbedding()
    cache = QueryEmbeddingCache(settings.query_embedding_cache_max_entries)
    index = FakeVectorIndex(with_query_cache(counting, settings, cache))
    index.counting = counting
    return TutorResources(
        settings=settings,
        tutor_settings=settings,
        primary_llm=llm or CountingLLM(),
        index_manager=FakeIndexManager(index, settings),
        bok_catalog=_catalog(tmp_path),
        sparse_backend=CountingSparse(index),
    )


def _service(
    resources: TutorResources,
) -> tuple[TutorService, _CapturingContextBuilder]:
    service = build_tutor_service(resources)
    context = _CapturingContextBuilder(service.pipeline.context_builder)
    service.pipeline.context_builder = context
    return service, context


def _harness(
    tmp_path, top_k: int | None = None, cache_entries: int | None = None
) -> Harness:
    resources = _resources(tmp_path, top_k, cache_entries=cache_entries)
    service, context = _service(resources)
    index = resources.index_manager.index
    return Harness(
        service,
        index.counting,
        index,
        resources.sparse_backend,
        resources.primary_llm,
        context,
        resources,
    )


FOLLOW_UP_HISTORY = [
    {"sequenceNo": 1, "role": "USER", "content": "기준금리가 뭐야?"},
    {
        "sequenceNo": 2,
        "role": "ASSISTANT",
        "content": "기준금리는 중앙은행이 정하는 정책금리예요. 이해되셨나요?",
    },
]

SCENARIOS = {
    # (가) 범위 없는 첫 질문, 용어 1개 일치, 관련 용어 2개
    "first_unscoped": {"question": "기준금리가 뭐야?"},
    # (나) 개념 범위가 있는 같은 질문 (verifiedContext 없음)
    "first_scoped": {
        "question": "기준금리가 뭐야?",
        "knowledgeScope": {"conceptCodes": ["C-RATE"]},
    },
    # (다) 이어지는 질문
    "follow_up_easier": {
        "question": "더 쉽게 설명해줘",
        "history": FOLLOW_UP_HISTORY,
    },
    # 참고: 백엔드가 VERIFIED 범위를 보내는 운영 경로. 개념 범위 대신 문서 ID로 좁힌다.
    "first_verified": {
        "question": "기준금리가 뭐야?",
        "knowledgeScope": {"conceptCodes": ["C-RATE"]},
        "verifiedContext": {
            "verificationStatus": "VERIFIED",
            "sourceDocumentIds": ["DOC-RATE", "BOK-BASE", "BOK-CALL", "BOK-MARKET"],
        },
    },
}

# 지금 코드의 값. embedding = 질의 임베딩 호출 수(그중 term = 용어 검색·관련 용어 검색이
# 부른 수), llm = LLM 호출 수, sparse = 희소 검색 DB 조회 수,
# documents = 생성에 넘어간 (document_id, chunk_id) 순서.
EXPECTED_DOCUMENTS = [
    ("BOK-BASE", "BOK-BASE:0"),
    ("DOC-RATE", "DOC-RATE:0"),
    ("DOC-RATE", "DOC-RATE:1"),
    ("BOK-CALL", "BOK-CALL:0"),
    ("BOK-MARKET", "BOK-MARKET:0"),
]

# D0 기준선(PR #93, 바꾸기 전): (가) 임베딩 4(용어 3), (나) 7(용어 4), (다) 4(용어 3),
# VERIFIED 4(용어 3). 질의 임베딩 캐시와 용어 임베딩 캐시를 더해 아래가 됐다.
# 용어 검색은 예전처럼 용어 임베딩과의 거리로 고르므로 반환 문서와 순서는 그대로다.
# BASELINE은 캐시가 빈 첫 요청이다. 같은 용어가 다시 나오면 용어 임베딩은 0이다.
BASELINE = {
    # 밀집 1 + 용어 1 + 관련 용어 2
    "first_unscoped": {"embedding": 4, "term": 3, "llm": 1, "sparse": 1},
    # 밀집은 같은 질의 3회지만 질의 캐시로 1회. 범위·전역 용어 검색의 같은 용어는
    # 용어 캐시로 1회, 관련 용어 2
    "first_scoped": {"embedding": 4, "term": 3, "llm": 1, "sparse": 2},
    # 재작성 LLM 1 + 답변 LLM 1
    "follow_up_easier": {"embedding": 4, "term": 3, "llm": 2, "sparse": 1},
    "first_verified": {"embedding": 4, "term": 3, "llm": 1, "sparse": 1},
}


def _request(overrides: dict) -> InternalTutorRequest:
    value = {
        "requestId": str(uuid.uuid4()),
        "conversationId": str(uuid.uuid4()),
        "userId": str(uuid.uuid4()),
        "modelTier": "BASIC",
        "history": [],
        "summary": None,
        "summaryUntilSeq": None,
        "context": None,
        "knowledgeScope": {"conceptCodes": []},
        **overrides,
    }
    return InternalTutorRequest.model_validate(value)


async def _measure(tmp_path, name: str) -> dict:
    harness = _harness(tmp_path)
    await harness.service.answer_internal(_request(SCENARIOS[name]))
    return {
        "embedding": harness.embedding.calls,
        "term": harness.embedding.term_calls,
        "llm": harness.llm.calls,
        "sparse": harness.sparse.calls,
        "documents": [
            (item.document_id, item.chunk_id) for item in harness.context.documents
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(SCENARIOS))
async def test_external_call_counts_per_request(tmp_path, name):
    measured = await _measure(tmp_path, name)
    documents = measured.pop("documents")
    assert measured == BASELINE[name]
    assert documents == EXPECTED_DOCUMENTS


@pytest.mark.asyncio
async def test_cache_off_embeds_each_vector_query(tmp_path):
    """질의 캐시를 끄면(0) 밀집 벡터 조회마다 질의 임베딩이 나간다. 결과는 같다."""
    harness = _harness(tmp_path, cache_entries=0)
    await harness.service.answer_internal(_request(SCENARIOS["first_scoped"]))
    assert harness.embedding.calls - harness.embedding.term_calls == 3
    assert [
        (item.document_id, item.chunk_id) for item in harness.context.documents
    ] == EXPECTED_DOCUMENTS


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(SCENARIOS))
async def test_warm_caches_leave_one_query_embedding(tmp_path, name):
    """같은 용어가 다시 나오면 용어 임베딩은 0이고, 새 검색어의 질의 임베딩만 남는다.

    이어지는 질문은 가짜 LLM의 재작성 결과가 매번 같아 검색어도 같으므로 0회다.
    """
    resources = _resources(tmp_path)
    service, _ = _service(resources)
    await service.answer_internal(_request(SCENARIOS[name]))
    counting = resources.index_manager.index.counting
    before, before_terms = counting.calls, counting.term_calls

    service, context = _service(resources)
    second = dict(SCENARIOS[name])
    second["question"] = second["question"].replace("뭐야?", "무엇인가요?")
    second["question"] = second["question"].replace("설명해줘", "설명해 주세요")
    await service.answer_internal(_request(second))

    expected_query_embeddings = 0 if name == "follow_up_easier" else 1
    assert counting.calls - before == expected_query_embeddings
    assert counting.term_calls - before_terms == 0
    assert [
        (item.document_id, item.chunk_id) for item in context.documents
    ] == EXPECTED_DOCUMENTS


@pytest.mark.asyncio
async def test_identical_request_reuses_both_caches(tmp_path):
    resources = _resources(tmp_path)
    for _ in range(2):
        service, _ = _service(resources)
        await service.answer_internal(_request(SCENARIOS["first_unscoped"]))
    assert resources.index_manager.index.counting.calls == 4


@pytest.mark.asyncio
async def test_unapproved_chunk_never_reaches_generation(tmp_path):
    for name in SCENARIOS:
        harness = _harness(tmp_path)
        await harness.service.answer_internal(_request(SCENARIOS[name]))
        assert all(item.review_status == APPROVED for item in harness.context.documents)
        assert "DOC-DRAFT" not in {
            item.document_id for item in harness.context.documents
        }


@pytest.mark.asyncio
async def test_related_retrieval_still_embeds_when_top_k_is_full(tmp_path):
    """top-k가 이미 찼으면 관련 용어 결과는 버려진다.

    용어 캐시가 비었으면 그 용어의 임베딩은 나간다.
    """
    harness = _harness(tmp_path, top_k=3)
    await harness.service.answer_internal(_request(SCENARIOS["first_unscoped"]))
    assert [item.document_id for item in harness.context.documents] == [
        "BOK-BASE",
        "DOC-RATE",
        "DOC-RATE",
    ]
    assert harness.embedding.calls == 4
    assert harness.embedding.term_calls == 3
