# 파일 역할: API와 RAG·저장소 사이의 서비스 업무 흐름을 조정합니다.
from __future__ import annotations

import asyncio
import json
import logging
import time

from app.core.config import get_settings
from app.core.exceptions import (
    ConfigurationError,
    ConversationAccessError,
    GenerationTimeoutError,
)
from app.rag.generation.answer_generator import (
    TUTOR_PROMPT_VERSION,
    AnswerGenerator,
)
from app.rag.harness import aggregate_stage_statuses, aggregate_stage_timings
from app.rag.pipeline import MultiTurnRAG
from app.schemas.tutor import (
    Citation,
    GroundingStatus,
    InternalTutorRequest,
    InternalTutorResponse,
    InternalTutorSource,
    InternalTutorUsage,
    TutorRequest,
    TutorResponse,
)
from app.services.tutor_recommendation import recommend

logger = logging.getLogger(__name__)


class TutorService:
    # 클래스 역할: 관련 상태와 동작을 하나의 객체로 묶습니다.
    def __init__(self, pipeline: MultiTurnRAG | None = None):
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        self.pipeline = pipeline or MultiTurnRAG()

    async def answer(
        self, request: TutorRequest, authenticated_user_id: str | None = None
    ) -> TutorResponse:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        if (
            authenticated_user_id is not None
            and request.user_id != authenticated_user_id
        ):
            raise ConversationAccessError(
                "request user_id does not match authenticated user"
            )
        self._ensure_llm_available()
        result = await self.pipeline.run(
            user_id=authenticated_user_id or request.user_id,
            message=request.message,
            conversation_id=request.conversation_id,
            learning_concept=request.learning_concept,
            incorrect_answer=request.incorrect_answer,
        )
        return TutorResponse(
            answer=result.answer,
            conversation_id=result.conversation_id,
            citations=[
                Citation(
                    document_id=item.document_id,
                    chunk_id=item.chunk_id,
                    title=item.title,
                    source=item.source,
                    source_id=item.source_id or item.document_id,
                    url=item.source_url or item.source,
                    version=item.version,
                    score=item.score,
                )
                for item in result.citations
            ],
            grounded=result.grounded,
        )

    async def answer_internal(
        self, request: InternalTutorRequest
    ) -> InternalTutorResponse:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        settings = get_settings()
        generator = self.pipeline.answer_generator
        self._ensure_llm_available()

        learning_context = request.context
        stage_id = (
            str(learning_context.stage_id)
            if learning_context and learning_context.stage_id
            else None
        )
        concept_id = (
            str(learning_context.concept_id)
            if learning_context and learning_context.concept_id
            else None
        )
        concept_code = learning_context.concept_code if learning_context else None
        knowledge_scope = request.knowledge_scope
        concept_codes = list(knowledge_scope.concept_codes) if knowledge_scope else []
        if concept_code and concept_code not in concept_codes:
            concept_codes.insert(0, concept_code)
        history, history_from_seq = self.pipeline.history_manager.from_external(
            conversation_id=str(request.conversation_id),
            user_id=str(request.user_id),
            messages=request.history,
            summary=request.summary,
            summary_until_seq=request.summary_until_seq,
            stage_id=stage_id,
            concept_id=concept_id,
        )

        query_rewriter = self.pipeline.query_rewriter
        query_rewriter.last_usage = None
        # 생성 단계를 건너뛴 요청(검색 차단·근거 0건)에 지난 요청 값이 남지 않게 한다.
        if hasattr(generator, "last_output_truncated"):
            generator.last_output_truncated = None
        started = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                self.pipeline.run_external(
                    user_id=str(request.user_id),
                    message=request.question,
                    conversation_id=str(request.conversation_id),
                    history=history,
                    learning_concept=concept_code,
                    stage_id=stage_id,
                    concept_id=concept_id,
                    concept_codes=concept_codes or None,
                    history_from_seq=history_from_seq,
                    personalized_context=request.personalized_context,
                    verified_context=request.verified_context,
                ),
                timeout=settings.internal_request_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            self._log_latency(
                request_id=str(request.request_id),
                status="failed",
                end_to_end_ms=max(0, round((time.perf_counter() - started) * 1000)),
                failure_code="TIMEOUT",
            )
            logger.warning(
                "tutor_workflow_failed",
                extra={
                    "request_id": str(request.request_id),
                    "workflow_stage": "generation",
                    "evidence_document_ids": [],
                    "prompt_version": TUTOR_PROMPT_VERSION,
                    "model_id": getattr(generator, "model_id", settings.llm_model),
                    "latency_ms": max(0, round((time.perf_counter() - started) * 1000)),
                    "attempt_count": 1,
                    "failure_code": "TIMEOUT",
                },
            )
            raise GenerationTimeoutError("internal tutor request timed out") from exc
        except Exception as exc:
            self._log_latency(
                request_id=str(request.request_id),
                status="failed",
                end_to_end_ms=max(0, round((time.perf_counter() - started) * 1000)),
                trace=getattr(exc, "trace", None),
                failure_code=type(exc).__name__,
            )
            raise

        latency_ms = max(0, round((time.perf_counter() - started) * 1000))
        self._log_latency(
            request_id=str(request.request_id),
            status="completed",
            end_to_end_ms=latency_ms,
            trace=result.trace,
        )
        logger.info(
            "tutor_workflow_completed",
            extra={
                "request_id": str(request.request_id),
                "workflow_stage": "citation_validation",
                "evidence_document_ids": [
                    item.document_id for item in result.retrieved_documents
                ],
                "prompt_version": TUTOR_PROMPT_VERSION,
                "model_id": getattr(generator, "model_id", settings.llm_model),
                "latency_ms": latency_ms,
                "attempt_count": 1,
                "failure_code": None,
            },
        )
        grounding_status = (
            GroundingStatus.GROUNDED
            if result.grounded
            else GroundingStatus.INSUFFICIENT
        )
        self._log_grounding(
            request_id=str(request.request_id),
            grounding_status=grounding_status.value,
            grounding=result.grounding,
            output_truncated=getattr(generator, "last_output_truncated", None),
            model_id=getattr(generator, "model_id", settings.llm_model),
        )
        usage = self._usage(
            result=result,
            latency_ms=latency_ms,
            generator=generator,
            query_rewriter=query_rewriter,
            retriever=self.pipeline.retriever,
            settings=settings,
        )
        tutoring_meta, proposed_action = recommend(request)
        return InternalTutorResponse(
            requestId=request.request_id,
            answer=result.answer,
            rewrittenQuery=result.rewritten_query,
            groundingStatus=grounding_status,
            historyFromSeq=result.history_from_seq,
            sources=self._internal_sources(
                request, result.citations,
                getattr(result, "paragraph_ids", None) if result.grounded else None,
            ),
            usage=usage,
            tutoringMeta=tutoring_meta,
            proposedAction=proposed_action,
        )

    @staticmethod
    def _internal_sources(
        request, citations, paragraph_ids=None
    ) -> list[InternalTutorSource]:
        """Map citations to the Backend source contract (docs/contract.md §4)."""
        license_by_document: dict[str, str | None] = {}
        if request.verified_context:
            license_by_document = {
                item.document_id: item.license_review_status
                for item in request.verified_context.sources
            }

        def clip(value: str | None, limit: int) -> str | None:
            return value[:limit] if value else value

        return [
            InternalTutorSource(
                documentId=item.document_id,
                documentVersion=clip(item.version, 100),
                chunkId=item.chunk_id,
                paragraphIds=(paragraph_ids or {}).get(
                    (item.document_id, item.chunk_id)
                ),
                titleSnapshot=clip(item.title, 500),
                conceptCode=(
                    item.concept_code
                    if item.concept_code and len(item.concept_code) <= 30
                    else None
                ),
                rank=rank,
                relevanceScore=TutorService._safe_score(item.score),
                reviewStatus=clip(item.review_status or None, 30),
                licenseReviewStatus=clip(
                    license_by_document.get(item.document_id), 30
                ),
            )
            for rank, item in enumerate(citations, start=1)
        ]

    @staticmethod
    def _log_latency(
        *,
        request_id: str,
        status: str,
        end_to_end_ms: int,
        trace: list[dict[str, object]] | None = None,
        failure_code: str | None = None,
    ) -> None:
        """Emit one safe, machine-readable latency record per internal request."""

        payload: dict[str, object] = {
            "event": "tutor_latency",
            "request_id": request_id,
            "status": status,
            "end_to_end_ms": end_to_end_ms,
            # Streaming is not part of the current internal contract.
            "ttft_ms": None,
            "ttft_status": "NOT_MEASURED_NON_STREAMING",
        }
        payload.update(aggregate_stage_timings(trace))
        if trace:
            payload["stage_statuses"] = aggregate_stage_statuses(trace)
        if failure_code:
            payload["failure_code"] = failure_code
        logger.info(
            "tutor_latency %s",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        )

    @staticmethod
    def _log_grounding(
        *,
        request_id: str,
        grounding_status: str,
        grounding: dict[str, object] | None,
        output_truncated: bool | None,
        model_id: str | None,
    ) -> None:
        """Emit one safe grounding record: reason codes and counts only.

        Question, answer, history, and the ID strings a model wrote are never
        included. ``tutor_latency`` keeps its own fields unchanged.
        """

        payload: dict[str, object] = {
            "event": "tutor_grounding",
            "request_id": request_id,
            "grounding_status": grounding_status,
        }
        payload.update(grounding or {})
        payload["output_truncated"] = output_truncated
        payload["prompt_version"] = TUTOR_PROMPT_VERSION
        payload["model_id"] = model_id
        logger.info(
            "tutor_grounding %s",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        )

    @staticmethod
    def _safe_score(score: float | None) -> float | None:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        if score is None:
            return None
        score = float(score)
        return score if 0.0 <= score <= 1.0 else None

    def _ensure_llm_available(self) -> None:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        if isinstance(self.pipeline.answer_generator, AnswerGenerator):
            if self.pipeline.answer_generator.llm is None:
                raise ConfigurationError(
                    "an LLM provider is required for the tutor API"
                )

    @classmethod
    def _usage(
        cls,
        *,
        result,
        latency_ms: int,
        generator,
        query_rewriter,
        retriever,
        settings,
    ) -> InternalTutorUsage:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        raw_usages = [
            getattr(query_rewriter, "last_usage", None),
            getattr(generator, "last_usage", None),
        ]
        input_tokens = cls._sum_usage(raw_usages, "prompt_tokens", "input_tokens")
        output_tokens = cls._sum_usage(raw_usages, "completion_tokens", "output_tokens")
        retrieval_strategy = (
            "NONE"
            if not result.retrieved_documents
            else getattr(retriever, "last_strategy", None)
        )
        if not retrieval_strategy:
            methods = {item.retrieval_method for item in result.retrieved_documents}
            if not methods:
                retrieval_strategy = "NONE"
            elif {"exact", "vector"}.issubset(methods):
                retrieval_strategy = "HYBRID_EXACT_VECTOR"
            elif "exact" in methods:
                retrieval_strategy = "EXACT"
            else:
                retrieval_strategy = "VECTOR"

        model_id = getattr(generator, "model_id", None)
        if model_id is None and getattr(generator, "llm", None) is not None:
            model_id = settings.llm_model
        backend = getattr(retriever, "backend", None)
        embedding_model_id = None
        if backend is not None and hasattr(backend, "settings"):
            backend_settings = backend.settings
            embedding_model_id = (
                "deterministic-local"
                if backend_settings.embedding_provider == "deterministic"
                else backend_settings.embedding_model
            )

        return InternalTutorUsage(
            modelId=model_id,
            embeddingModelId=embedding_model_id,
            inputTokens=input_tokens,
            outputTokens=output_tokens,
            latencyMs=latency_ms,
            cacheHit=False,
            retrievalStrategy=retrieval_strategy,
            estimatedCost=cls._estimated_cost(input_tokens, output_tokens, settings),
            currency=(
                "USD"
                if cls._estimated_cost(input_tokens, output_tokens, settings)
                is not None
                else None
            ),
        )

    @staticmethod
    def _estimated_cost(
        input_tokens: int | None, output_tokens: int | None, settings
    ) -> float | None:
        if input_tokens is None or output_tokens is None:
            return None
        if (
            settings.llm_input_cost_per_1k is None
            or settings.llm_output_cost_per_1k is None
        ):
            return None
        return round(
            input_tokens / 1000 * settings.llm_input_cost_per_1k
            + output_tokens / 1000 * settings.llm_output_cost_per_1k,
            8,
        )

    @staticmethod
    def _sum_usage(usages: list[dict | None], *keys: str) -> int | None:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        values: list[int] = []
        for usage in usages:
            if not usage:
                continue
            for key in keys:
                value = usage.get(key) if isinstance(usage, dict) else None
                if value is not None:
                    values.append(int(value))
                    break
        return sum(values) if values else None
