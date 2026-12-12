# 파일 역할: HTTP API 계층의 의존성 또는 라우터를 정의합니다.
import logging
import secrets

from fastapi import Depends, Header, HTTPException

from app.api.tutor_resources import (
    TutorResources,
    get_tutor_resources,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError
from app.question_generation.evidence import (
    JsonlEvidenceProvider,
    JsonlExistingQuestionProvider,
)
from app.question_generation.jobs import (
    InMemoryQuestionJobRepository,
    QuestionGenerationJobService,
)
from app.question_generation.llm import OpenAICompatibleJsonLLM
from app.question_generation.service import QuestionGenerationService
from app.rag.generation.answer_generator import AnswerGenerator
from app.rag.grounding.citation_validator import CitationValidator
from app.rag.memory.concept_graph import ConceptGraphContextBuilder
from app.rag.memory.context_builder import ContextBuilder
from app.rag.memory.history_manager import (
    HistoryManager,
    InMemoryConversationRepository,
)
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.llamaindex_retriever import LlamaIndexRetriever
from app.rag.retrieval.query_rewriter import QueryRewriter
from app.rag.retrieval.reranker import LexicalReranker
from app.rag.retrieval.retriever import Retriever
from app.services.tutor_service import TutorService

# The legacy public-compatible route is retained for local compatibility only.
# The internal Node.js contract never uses this repository or persists backend
# conversation tables; Node.js supplies history and owns its ERD tables.
_legacy_history_repository = InMemoryConversationRepository()
_question_job_repository = InMemoryQuestionJobRepository()
logger = logging.getLogger(__name__)


def settings() -> Settings:
    # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
    return get_settings()


def _verify_internal_token(
    x_internal_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
    configured_token = get_settings().internal_api_token
    supplied_token = x_internal_api_key
    if (
        not supplied_token
        and authorization
        and authorization.lower().startswith("bearer ")
    ):
        supplied_token = authorization[7:].strip()
    if (
        not configured_token
        or not supplied_token
        or not secrets.compare_digest(supplied_token, configured_token)
    ):
        raise HTTPException(
            status_code=401, detail="valid internal authentication is required"
        )


async def get_current_user_id(
    x_internal_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> str:
    # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
    _verify_internal_token(x_internal_api_key, authorization)
    if not x_user_id:
        raise HTTPException(status_code=401, detail="X-User-ID is required")
    return x_user_id


async def require_internal_api(
    x_internal_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
    _verify_internal_token(x_internal_api_key, authorization)


async def get_tutor_service() -> TutorService:
    """요청마다 가벼운 튜터 서비스를 만든다.

    무거운 자원(LLM 클라이언트, 인덱스, 용어 카탈로그, 희소 검색기)은
    ``tutor_resources``에서 공유하고, 요청별 값을 가진 객체만 새로 만든다.
    """
    settings_value = get_settings()
    try:
        resources = get_tutor_resources(settings_value)
    except ConfigurationError as exc:
        # Dependency resolution happens before the route handler's try/except.
        # Convert provider configuration failures into the same safe 503 used
        # for runtime model failures, without exposing a key or secret.
        raise HTTPException(
            status_code=503,
            detail="AI provider configuration is unavailable",
        ) from exc
    return build_tutor_service(resources)


def build_tutor_service(resources: TutorResources) -> TutorService:
    """공유 자원을 참조하는 요청별 파이프라인을 만든다(외부 호출 없음)."""
    settings_value = resources.settings
    tutor_settings = resources.tutor_settings
    llm = resources.tutor_llm()
    history = HistoryManager(
        _legacy_history_repository,
        max_messages=settings_value.history_max_messages,
        max_tokens=settings_value.history_max_tokens,
    )
    pipeline = MultiTurnRAG(
        history_manager=history,
        query_rewriter=QueryRewriter(llm, tutor_settings.llm_timeout_seconds),
        retriever=Retriever(
            LlamaIndexRetriever(resources.index_manager, settings=settings_value),
            settings_value.retrieval_top_k,
            exact_matcher=resources.bok_catalog,
            related_term_top_k=settings_value.related_term_top_k,
            sparse_backend=resources.sparse_backend,
            reranker=(LexicalReranker() if settings_value.reranking_enabled else None),
            fusion_k=settings_value.retrieval_fusion_k,
        ),
        context_builder=ContextBuilder(
            settings_value.context_max_tokens,
            concept_graph_builder=ConceptGraphContextBuilder(
                max_depth=settings_value.concept_graph_max_depth,
                max_nodes=settings_value.concept_graph_max_nodes,
                max_tokens=settings_value.concept_graph_max_tokens,
            ),
        ),
        answer_generator=AnswerGenerator(llm, tutor_settings),
        citation_validator=CitationValidator(
            settings_value.approved_review_status,
            settings_value.grounding_min_overlap,
        ),
    )
    return TutorService(pipeline)


def get_question_generation_service() -> QuestionGenerationService:
    current_settings = get_settings()
    question_settings = current_settings.for_question_generation()
    return QuestionGenerationService(
        settings=question_settings,
        llm=OpenAICompatibleJsonLLM(question_settings),
        evidence_provider=JsonlEvidenceProvider(
            current_settings.question_evidence_path,
            approval_label_path=current_settings.question_approval_label_path,
        ),
        existing_question_provider=JsonlExistingQuestionProvider(
            current_settings.question_existing_path
        ),
    )


def get_question_job_service(
    service: QuestionGenerationService = Depends(get_question_generation_service),
) -> QuestionGenerationJobService:
    """Build the job runner while keeping the idempotency repository singleton."""
    return QuestionGenerationJobService(service, _question_job_repository)
