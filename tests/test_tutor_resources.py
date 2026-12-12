"""튜터 공유 자원과 시작 시 예열 (지연 진단 D3-가).

- 무거운 자원은 요청 사이에 공유하고, 요청별 값을 가진 객체는 요청마다 새로 만든다.
- 동시 요청 두 개의 usage, 모델 ID, 재작성 결과가 섞이지 않는다.
- 예열은 외부 API를 부르지 않는다(설정으로 켤 때만 임베딩 1회).
실제 외부 호출은 하지 않는다.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import dependencies, tutor_resources
from app.api.dependencies import build_tutor_service, get_tutor_service
from app.api.tutor_resources import TutorResources, warm_up
from app.core.config import Settings, get_settings
from app.rag.generation.fallback_llm import FallbackLLM
from tests.test_tutor_call_counts import (
    FOLLOW_UP_HISTORY,
    _catalog,
    _request,
    _resources,
)


@pytest.fixture(autouse=True)
def _reset_shared_resources():
    tutor_resources.set_tutor_resources(None)
    yield
    tutor_resources.set_tutor_resources(None)


def _offline_settings(tmp_path, **overrides) -> Settings:
    """네트워크 없이 객체만 만들 수 있는 설정."""
    _catalog(tmp_path)  # tmp_path/terms.jsonl
    values = {
        "llm_provider": "openrouter",
        "llm_model": "test/primary",
        "openrouter_api_key": "sk-or-v1-test",
        "embedding_provider": "deterministic",
        "bok_terms_path": str(tmp_path / "terms.jsonl"),
        "bok_hybrid_search_enabled": True,
        "sparse_retrieval_enabled": True,
        **overrides,
    }
    return Settings(_env_file=None, **values)


@pytest.mark.asyncio
async def test_heavy_resources_are_shared_and_request_objects_are_new(
    tmp_path, monkeypatch
):
    settings = _offline_settings(tmp_path)
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)

    first = await get_tutor_service()
    second = await get_tutor_service()

    p1, p2 = first.pipeline, second.pipeline
    # 공유: LLM 클라이언트, 인덱스 관리자, 용어 카탈로그, 희소 검색기
    assert p1.answer_generator.llm is p2.answer_generator.llm
    assert p1.retriever.backend.index_manager is p2.retriever.backend.index_manager
    assert p1.retriever.exact_matcher is p2.retriever.exact_matcher
    assert p1.retriever.sparse_backend is p2.retriever.sparse_backend
    assert p1.retriever.exact_matcher is not None
    assert p1.retriever.sparse_backend is not None
    # 요청별: last_usage / last_trace / last_strategy를 가진 객체
    assert p1 is not p2
    assert p1.answer_generator is not p2.answer_generator
    assert p1.query_rewriter is not p2.query_rewriter
    assert p1.retriever is not p2.retriever
    assert p1.retriever.backend is not p2.retriever.backend


@pytest.mark.asyncio
async def test_fallback_wrapper_is_per_request_but_clients_are_shared(
    tmp_path, monkeypatch
):
    settings = _offline_settings(tmp_path, tutor_fallback_llm_model="test/fallback")
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)

    first = (await get_tutor_service()).pipeline.answer_generator.llm
    second = (await get_tutor_service()).pipeline.answer_generator.llm

    assert isinstance(first, FallbackLLM) and isinstance(second, FallbackLLM)
    assert first is not second
    assert first.primary is second.primary
    assert first.fallback is second.fallback
    assert (first.primary_model_id, first.fallback_model_id) == (
        "test/primary",
        "test/fallback",
    )


@pytest.mark.asyncio
async def test_settings_change_rebuilds_resources(tmp_path, monkeypatch):
    current = {"value": _offline_settings(tmp_path)}
    monkeypatch.setattr(dependencies, "get_settings", lambda: current["value"])
    first = await get_tutor_service()
    current["value"] = _offline_settings(tmp_path, llm_model="test/other")
    second = await get_tutor_service()
    assert first.pipeline.answer_generator.llm is not (
        second.pipeline.answer_generator.llm
    )


class _InterleavingLLM:
    """요청마다 다른 usage를 주고, 두 요청이 겹치도록 기다린다.

    첫 질문(A)은 기본 모델에서 실패해 대체 모델로 넘어가고, 이어지는 질문(B)은
    재작성과 답변 모두 기본 모델에서 성공한다.
    """

    def __init__(self, name: str, gate: asyncio.Event, fail_first: bool):
        self.name = name
        self.gate = gate
        self.fail_first = fail_first

    async def acomplete(self, prompt: str):
        follow_up = "더 쉽게 설명해줘" in prompt
        if follow_up:
            # B는 A가 시작된 뒤에야 진행해 두 요청이 겹치게 한다.
            await self.gate.wait()
            tokens = (22, 222)
        else:
            self.gate.set()
            await asyncio.sleep(0.05)
            if self.fail_first:
                raise RuntimeError("primary unavailable")
            tokens = (11, 111)
        if "컨텍스트:" in prompt:
            text = "기준금리는 중앙은행이 정하는 정책금리예요.\n[출처: 1]"
        else:
            text = "기준금리를 쉬운 말로 설명"
        usage = {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}
        return SimpleNamespace(text=text, raw={"usage": usage})


@pytest.mark.asyncio
async def test_concurrent_requests_do_not_mix_usage_model_or_rewrite(tmp_path):
    """두 요청이 공유 자원 위에서 겹쳐 실행돼도 usage·모델 ID·재작성이 섞이지 않는다.

    요청별 객체(QueryRewriter, AnswerGenerator)를 두 요청이 함께 쓰면 A의 usage에
    B의 재작성 토큰이 더해져 (33, 333)이 된다. 그래서 이 객체들은 요청마다 만든다.
    """
    gate = asyncio.Event()
    resources = _resources(
        tmp_path, llm=_InterleavingLLM("primary", gate, fail_first=True)
    )
    settings = resources.settings
    resources.fallback_llm = _InterleavingLLM("fallback", gate, fail_first=False)
    resources.fallback_settings = settings.model_copy(
        update={"llm_model": "test/fallback"}
    )

    first = build_tutor_service(resources)
    follow = build_tutor_service(resources)
    a, b = await asyncio.gather(
        first.answer_internal(_request({"question": "기준금리가 뭐야?"})),
        follow.answer_internal(
            _request({"question": "더 쉽게 설명해줘", "history": FOLLOW_UP_HISTORY})
        ),
    )

    # A: 재작성 없음, 대체 모델 답변 1회
    assert (a.usage.input_tokens, a.usage.output_tokens) == (11, 111)
    assert a.usage.model_id == "test/fallback"
    assert a.rewritten_query == "기준금리가 뭐야?"
    # B: 재작성 1회 + 답변 1회, 모두 기본 모델
    assert (b.usage.input_tokens, b.usage.output_tokens) == (44, 444)
    assert b.usage.model_id == settings.for_tutor().llm_model
    assert b.rewritten_query == "기준금리를 쉬운 말로 설명"


class _CountingEmbedModel:
    def __init__(self):
        self.texts: list[str] = []

    async def aget_query_embedding(self, text):
        self.texts.append(text)
        return [0.0]


class _WarmIndexManager:
    def __init__(self):
        self.created = 0
        self.embed = _CountingEmbedModel()

    def get_or_create(self, collection=None):
        self.created += 1
        return SimpleNamespace(vector_store=None)

    def embed_model(self):
        return self.embed


def _warm_resources(tmp_path, **overrides) -> TutorResources:
    settings = get_settings().model_copy(update=overrides)
    return TutorResources(
        settings=settings,
        tutor_settings=settings,
        primary_llm=None,
        index_manager=_WarmIndexManager(),
        bok_catalog=_catalog(tmp_path),
        sparse_backend=object(),
    )


@pytest.mark.asyncio
async def test_warm_up_prepares_index_catalog_and_db_without_external_calls(tmp_path):
    resources = _warm_resources(tmp_path)
    calls: list[str] = []

    async def vector_check(index):
        calls.append("vector_db")

    async def sparse_check():
        calls.append("sparse_db")

    result = await warm_up(
        resources, vector_store_check=vector_check, sparse_db_check=sparse_check
    )

    assert resources.settings.tutor_warmup_external is False
    assert resources.index_manager.created == 1
    assert resources.bok_catalog._aliases  # 카탈로그를 미리 읽었다
    assert calls == ["vector_db", "sparse_db"]
    assert resources.index_manager.embed.texts == []  # 외부 API 호출 없음
    assert {
        k: result[k] for k in ("index", "term_catalog", "vector_db", "sparse_db")
    } == {
        "index": "ok",
        "term_catalog": "ok",
        "vector_db": "ok",
        "sparse_db": "ok",
    }
    assert "embedding_api" not in result


@pytest.mark.asyncio
async def test_external_warm_up_is_opt_in_and_uses_fixed_text(tmp_path):
    resources = _warm_resources(tmp_path, tutor_warmup_external=True)

    async def noop(*_):
        return None

    result = await warm_up(resources, vector_store_check=noop, sparse_db_check=noop)

    assert resources.index_manager.embed.texts == [tutor_resources.WARMUP_TEXT]
    assert result["embedding_api"] == "ok"


@pytest.mark.asyncio
async def test_warm_up_failure_reports_type_only_and_does_not_raise(tmp_path):
    resources = _warm_resources(tmp_path)

    async def broken(*_):
        raise ConnectionRefusedError("db host details must not be logged")

    result = await warm_up(resources, vector_store_check=broken, sparse_db_check=broken)

    assert result["vector_db"] == "ConnectionRefusedError"
    assert result["sparse_db"] == "ConnectionRefusedError"
    assert "db host" not in str(result)


@pytest.mark.asyncio
async def test_vector_store_warm_up_only_initializes_engines():
    """perform_setup은 벡터 저장소가 정한다. 예열은 _initialize와 SELECT 1만 한다."""
    events: list[str] = []

    class _Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def execute(self, statement):
            events.append(str(statement))

    class _Engine:
        def connect(self):
            return _Connection()

    class _Store:
        _async_engine = _Engine()

        def _initialize(self):
            events.append("initialize")

    await tutor_resources._warm_vector_store(SimpleNamespace(vector_store=_Store()))
    assert events == ["initialize", "SELECT 1"]


def test_app_starts_when_provider_configuration_is_missing(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(
        main_module, "get_settings", lambda: Settings(openrouter_api_key=None)
    )
    with TestClient(main_module.app) as client:
        assert client.get("/").status_code == 200
    assert tutor_resources._resources is None
