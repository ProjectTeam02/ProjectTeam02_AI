"""튜터 요청이 함께 쓰는 무거운 자원과 시작 시 예열.

LLM 클라이언트, 인덱스(벡터 저장소 연결 풀과 임베딩 모델), 용어 카탈로그, 희소
검색기는 프로세스에서 한 번만 만든다. 요청마다 바뀌는 값(``last_usage``,
``last_trace``, ``last_strategy``, ``last_model_id``)을 가진 객체는 공유하지 않고
요청마다 새로 만들어 이 자원을 참조하게 한다.

예열은 외부 API를 부르지 않는다. 테이블도 만들지 않는다(벡터 저장소의
``perform_setup`` 설정을 그대로 따른다). 외부 연결까지 여는 예열은
``TUTOR_WARMUP_EXTERNAL``로 켜며 기본값은 꺼짐이다.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.rag.generation.fallback_llm import FallbackLLM
from app.rag.indexing.index_manager import IndexManager
from app.rag.indexing.llm_factory import LLMFactory
from app.rag.ingestion.bok_terms_loader import BOKTermCatalog
from app.rag.retrieval.postgres_sparse import PostgresSparseRetriever

logger = logging.getLogger(__name__)

# 외부 연결 예열에 쓰는 고정 문자열. 사용자 입력이 아니다.
WARMUP_TEXT = "warmup"


@dataclass(slots=True)
class TutorResources:
    settings: Settings
    tutor_settings: Settings
    primary_llm: Any
    fallback_llm: Any = None
    fallback_settings: Settings | None = None
    index_manager: Any = None
    bok_catalog: BOKTermCatalog | None = None
    sparse_backend: Any = None

    def tutor_llm(self):
        """요청마다 쓸 LLM. 대체 모델이 있으면 요청마다 새 래퍼로 감싼다.

        ``FallbackLLM.last_model_id``는 요청별 값이라 래퍼를 공유하지 않는다.
        안쪽 LLM 클라이언트(연결 풀)는 공유한다.
        """
        if self.fallback_llm is None or self.fallback_settings is None:
            return self.primary_llm
        tutor = self.tutor_settings
        return FallbackLLM(
            self.primary_llm,
            self.fallback_llm,
            primary_model_id=tutor.llm_model,
            fallback_model_id=self.fallback_settings.llm_model,
            attempt_timeout_seconds=min(
                tutor.llm_timeout_seconds,
                tutor.internal_request_timeout_seconds / 2,
            ),
        )


def _create_fallback_llm(
    settings_value: Settings, tutor_settings: Settings, primary_llm
) -> tuple[Any, Settings | None]:
    """설정으로 켠 대체 모델 클라이언트. 쓰지 않으면 ``(None, None)``."""

    fallback_model = settings_value.tutor_fallback_llm_model
    if (
        not settings_value.tutor_fallback_enabled
        or primary_llm is None
        or not fallback_model
        or fallback_model == tutor_settings.llm_model
    ):
        return None, None
    fallback_settings = tutor_settings.model_copy(
        update={
            "llm_provider": (
                settings_value.tutor_fallback_llm_provider
                or tutor_settings.llm_provider
            ),
            "llm_model": fallback_model,
        }
    )
    try:
        fallback_llm = LLMFactory(fallback_settings).create()
    except ConfigurationError as exc:
        logger.warning(
            "tutor_fallback_unavailable",
            extra={
                "fallback_model_id": fallback_settings.llm_model,
                "error_type": type(exc).__name__,
            },
        )
        return None, None
    if fallback_llm is None:
        return None, None
    return fallback_llm, fallback_settings


def build_tutor_resources(settings_value: Settings) -> TutorResources:
    """무거운 자원을 만든다. 외부 API를 부르지 않는다.

    provider 설정 오류는 ``ConfigurationError``로 그대로 올린다.
    """

    tutor_settings = settings_value.for_tutor()
    primary_llm = LLMFactory(tutor_settings).create()
    fallback_llm, fallback_settings = _create_fallback_llm(
        settings_value, tutor_settings, primary_llm
    )
    bok_catalog = None
    if (
        settings_value.bok_hybrid_search_enabled
        and Path(settings_value.bok_terms_path).is_file()
    ):
        bok_catalog = BOKTermCatalog(
            Path(settings_value.bok_terms_path),
            settings_value.approved_review_status,
        )
    return TutorResources(
        settings=settings_value,
        tutor_settings=tutor_settings,
        primary_llm=primary_llm,
        fallback_llm=fallback_llm,
        fallback_settings=fallback_settings,
        index_manager=IndexManager(settings_value),
        bok_catalog=bok_catalog,
        sparse_backend=(
            PostgresSparseRetriever(settings_value)
            if settings_value.sparse_retrieval_enabled
            else None
        ),
    )


_resources: TutorResources | None = None


def get_tutor_resources(settings_value: Settings) -> TutorResources:
    """프로세스에 하나인 자원. 설정 객체가 바뀌면(테스트 등) 새로 만든다."""

    global _resources
    if _resources is None or _resources.settings is not settings_value:
        _resources = build_tutor_resources(settings_value)
    return _resources


def set_tutor_resources(resources: TutorResources | None) -> None:
    global _resources
    _resources = resources


async def _select_one(engine) -> None:
    from sqlalchemy import text

    async with engine.connect() as connection:
        await connection.execute(text("SELECT 1"))


async def _warm_vector_store(index) -> None:
    vector_store = getattr(index, "vector_store", None)
    initialize = getattr(vector_store, "_initialize", None)
    if initialize is None:
        return
    # perform_setup=false이면 연결 엔진만 만들고 스키마·테이블은 건드리지 않는다.
    initialize()
    engine = getattr(vector_store, "_async_engine", None)
    if engine is not None:
        await _select_one(engine)


async def _warm_sparse_db() -> None:
    from app.db.connection import _engine

    await _select_one(_engine)


async def warm_up(
    resources: TutorResources,
    *,
    vector_store_check=_warm_vector_store,
    sparse_db_check=_warm_sparse_db,
) -> dict[str, object]:
    """인덱스 객체, 용어 카탈로그, DB 연결 풀을 미리 만든다.

    단계마다 실패해도 서버 시작을 막지 않는다. 결과에는 단계 이름, 상태,
    시간(ms), 예외 종류만 담는다.
    """

    settings_value = resources.settings
    timeout = settings_value.rag_stage_timeout_seconds
    result: dict[str, object] = {"event": "tutor_warmup"}

    async def step(name: str, operation) -> None:
        started = perf_counter()
        try:
            value = operation()
            if asyncio.iscoroutine(value):
                await asyncio.wait_for(value, timeout)
            result[name] = "ok"
        except Exception as exc:  # 예열 실패는 첫 요청에서 다시 시도된다.
            result[name] = type(exc).__name__
        result[f"{name}_ms"] = round((perf_counter() - started) * 1000)

    index_holder: dict[str, Any] = {}

    def build_index():
        index_holder["index"] = resources.index_manager.get_or_create(
            settings_value.vector_store_collection
        )

    await step("index", build_index)
    if resources.bok_catalog is not None:
        await step("term_catalog", lambda: resources.bok_catalog.match(""))
    if "index" in index_holder:
        await step(
            "vector_db", lambda: vector_store_check(index_holder["index"])
        )
    if resources.sparse_backend is not None:
        await step("sparse_db", sparse_db_check)
    if settings_value.tutor_warmup_external and resources.index_manager is not None:
        embed_model = resources.index_manager.embed_model()
        await step(
            "embedding_api",
            lambda: embed_model.aget_query_embedding(WARMUP_TEXT),
        )
    logger.info("tutor_warmup %s", result)
    return result


async def startup(settings_value: Settings) -> None:
    """FastAPI 시작 시 자원을 만들고 예열한다. 실패해도 시작은 계속한다."""

    try:
        resources = get_tutor_resources(settings_value)
    except ConfigurationError as exc:
        logger.warning(
            "tutor_resources_unavailable", extra={"error_type": type(exc).__name__}
        )
        return
    await warm_up(resources)


async def shutdown() -> None:
    """종료 시 벡터 저장소와 DB 연결 풀을 닫는다."""

    global _resources
    resources, _resources = _resources, None
    if resources is not None and resources.index_manager is not None:
        aclose = getattr(resources.index_manager, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception as exc:
                logger.warning(
                    "tutor_resources_close_failed",
                    extra={"error_type": type(exc).__name__},
                )
    from app.db.connection import dispose_engine

    try:
        await dispose_engine()
    except Exception as exc:
        logger.warning(
            "db_engine_dispose_failed", extra={"error_type": type(exc).__name__}
        )
