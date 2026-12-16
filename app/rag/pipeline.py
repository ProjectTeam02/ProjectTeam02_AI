# 파일 역할: LlamaIndex 기반 RAG 검색·생성·메모리·인덱싱 기능을 제공합니다.
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from app.core.config import get_settings
from app.rag.generation.answer_generator import AnswerGenerator
from app.rag.grounding.citation_markers import strip_citation_markers
from app.rag.grounding.citation_validator import (
    HOLD_NO_EVIDENCE,
    HOLD_RETRIEVAL_BLOCKED,
    CitationValidator,
)
from app.rag.grounding.reviewed_starters import reviewed_starter_answer
from app.rag.harness import ExecutionHarness, StageContract
from app.rag.memory.context_builder import ContextBuilder
from app.rag.memory.history_manager import HistoryManager
from app.rag.retrieval.query_rewriter import QueryRewriter
from app.rag.retrieval.retriever import Retriever
from app.rag.retrieval.types import RetrievedDocument
from app.schemas.tutor import PersonalizedTutorContext, VerifiedTutorContext


@dataclass(slots=True)
class RAGResult:
    # 클래스 역할: 관련 상태와 동작을 하나의 객체로 묶습니다.
    conversation_id: str
    answer: str
    citations: list[RetrievedDocument]
    rewritten_query: str
    retrieved_documents: list[RetrievedDocument]
    grounded: bool = False
    history_from_seq: int | None = None
    trace: list[dict[str, object]] | None = None
    # 보류 사유와 건수 등 로그용 진단값. 질문·답변·ID 문자열은 담지 않는다.
    grounding: dict[str, object] | None = None
    paragraph_ids: dict[tuple[str, str], list[str]] | None = None


def _retrieval_signals(retriever, query_rewriter) -> dict[str, object]:
    """검색 직후의 판단용 값. 숫자와 참·거짓만 고른다.

    ``last_trace``에는 질문 원문도 있으므로 통째로 넘기지 않는다. 검색이 실행되지
    않았으면 모두 None이다.
    """
    signals: dict[str, object] = dict.fromkeys(
        (
            "top_dense_score",
            "dense_count",
            "sparse_count",
            "exact_count",
            "rewrite_fallback",
        )
    )
    trace = getattr(retriever, "last_trace", None) or {}
    if "dense_count" not in trace:
        return signals
    for name in ("top_dense_score", "dense_count", "sparse_count", "exact_count"):
        signals[name] = trace.get(name)
    if trace.get("sparse_error"):
        # 희소 검색이 실패한 요청을 "찾았지만 0건"과 섞지 않는다.
        signals["sparse_count"] = None
    fallback = (getattr(query_rewriter, "last_trace", None) or {}).get("fallback")
    signals["rewrite_fallback"] = fallback if isinstance(fallback, bool) else None
    return signals


class MultiTurnRAG:
    # 클래스 역할: 관련 상태와 동작을 하나의 객체로 묶습니다.
    def __init__(
        self,
        history_manager: HistoryManager | None = None,
        query_rewriter: QueryRewriter | None = None,
        retriever: Retriever | None = None,
        context_builder: ContextBuilder | None = None,
        answer_generator: AnswerGenerator | None = None,
        citation_validator: CitationValidator | None = None,
    ):
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        self.history_manager = history_manager or HistoryManager()
        self.query_rewriter = query_rewriter or QueryRewriter()
        self.retriever = retriever or Retriever()
        self.context_builder = context_builder or ContextBuilder()
        self.answer_generator = answer_generator or AnswerGenerator()
        self.citation_validator = citation_validator or CitationValidator()
        settings = get_settings()
        self.harness = ExecutionHarness(
            settings.rag_stage_timeout_seconds, settings.rag_max_retries
        )

    async def run(
        self,
        user_id: str,
        message: str,
        conversation_id: str | None = None,
        learning_concept: str | None = None,
        incorrect_answer: str | None = None,
        stage_id: str | None = None,
        concept_id: str | None = None,
        request_id: str | None = None,
    ) -> RAGResult:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        if request_id:
            previous = await self.history_manager.find_turn_by_request_id(
                user_id, request_id
            )
            if previous is not None:
                return RAGResult(
                    conversation_id=previous.conversation_id,
                    answer=previous.answer,
                    citations=previous.citations,
                    rewritten_query=message,
                    retrieved_documents=[],
                    grounded=previous.grounded,
                )
        if conversation_id:
            history = await self.history_manager.load(conversation_id, user_id)
        else:
            history = await self.history_manager.create(user_id, stage_id, concept_id)

        result = await self._execute(
            conversation_id=history.conversation_id,
            message=message,
            history=history,
            learning_concept=learning_concept,
            incorrect_answer=incorrect_answer,
            stage_id=stage_id,
            concept_id=concept_id,
        )
        # Persist only after generation and validation completed. append_turn is
        # atomic, so a failed write cannot leave only one side of the exchange.
        persisted = await self.history_manager.append_turn(
            history.conversation_id,
            user_id,
            message,
            result.answer,
            request_id=request_id,
            sources=result.citations,
            grounded=result.grounded,
        )
        if persisted.answer != result.answer:
            result.answer = persisted.answer
            result.citations = persisted.citations
        result.conversation_id = persisted.conversation_id
        result.grounded = persisted.grounded
        return result

    async def run_external(
        self,
        *,
        user_id: str,
        conversation_id: str,
        message: str,
        history,
        learning_concept: str | None = None,
        incorrect_answer: str | None = None,
        stage_id: str | None = None,
        concept_id: str | None = None,
        concept_codes: list[str] | None = None,
        history_from_seq: int | None = None,
        personalized_context: PersonalizedTutorContext | None = None,
        verified_context: VerifiedTutorContext | None = None,
    ) -> RAGResult:
        """Run with Node.js-supplied context without touching conversation tables."""
        return await self._execute(
            conversation_id=conversation_id,
            message=message,
            history=history,
            learning_concept=learning_concept,
            incorrect_answer=incorrect_answer,
            stage_id=stage_id,
            concept_id=concept_id,
            concept_codes=concept_codes,
            history_from_seq=history_from_seq,
            personalized_context=personalized_context,
            verified_context=verified_context,
        )

    async def _execute(
        self,
        *,
        conversation_id: str,
        message: str,
        history,
        learning_concept: str | None,
        incorrect_answer: str | None,
        stage_id: str | None,
        concept_id: str | None,
        concept_codes: list[str] | None = None,
        history_from_seq: int | None = None,
        personalized_context: PersonalizedTutorContext | None = None,
        verified_context: VerifiedTutorContext | None = None,
    ) -> RAGResult:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        trace: list[dict[str, object]] = []
        rewritten_query = await self.harness.run(
            StageContract("query_rewriting", "question + bounded history", "query"),
            lambda: self.query_rewriter.rewrite(message, history),
            trace,
        )
        verified_status = (
            verified_context.verification_status.casefold()
            if verified_context
            else None
        )
        allowed_document_ids = (
            list(dict.fromkeys(verified_context.source_document_ids))
            if verified_context and verified_status == "verified"
            else []
        )
        # Backend VERIFIED context is the retrieval boundary: its approved
        # source document IDs define the scope. Chunk metadata (concept_code,
        # concept_id, stage_id) is often absent on indexed source documents, so
        # filtering on it would drop every Backend-approved document and turn
        # each concept-scoped question into an INSUFFICIENT answer.
        verified_scope = bool(
            verified_context and verified_status == "verified" and allowed_document_ids
        )
        scope_concept_id = None if verified_scope else concept_id
        scope_stage_id = None if verified_scope else stage_id
        scope_concept_codes = None if verified_scope else concept_codes
        retrieval_blocked = bool(
            verified_context
            and (verified_status != "verified" or not allowed_document_ids)
        )
        retrieval_signals = _retrieval_signals(None, None)
        if retrieval_blocked:
            documents = []
            trace.append(
                {
                    "stage": "retrieval",
                    "status": "blocked",
                    "reason": "backend_verification_blocked",
                }
            )
        else:
            documents = await self.harness.run(
                StageContract("retrieval", "rewritten query + scope", "documents"),
                lambda: self.retriever.retrieve(
                    rewritten_query,
                    concept_id=scope_concept_id,
                    stage_id=scope_stage_id,
                    concept_codes=scope_concept_codes,
                    document_ids=allowed_document_ids,
                ),
                trace,
            )
            retrieval_signals = _retrieval_signals(
                self.retriever, self.query_rewriter
            )
            documents = await self.harness.run(
                StageContract(
                    "related_retrieval", "retrieved documents + scope", "documents"
                ),
                lambda: self.retriever.retrieve_related(
                    documents,
                    concept_id=scope_concept_id,
                    stage_id=scope_stage_id,
                    concept_codes=scope_concept_codes,
                    document_ids=allowed_document_ids,
                ),
                trace,
            )
        if verified_context:
            allowed = set(allowed_document_ids)
            documents = [
                document
                for document in documents
                if document.document_id in allowed
                and document.review_status
                == get_settings().approved_review_status
            ]
        if verified_scope:
            trace.append(
                {"stage": "retrieval_scope", "status": "backend_verified_documents"}
            )
        elif concept_codes:
            allowed_codes = set(concept_codes)
            documents = [
                document
                for document in documents
                if document.concept_code in allowed_codes
                or (document.knowledge_scope or "").casefold() == "global"
            ]
        context_started = perf_counter()
        context = self.context_builder.build(
            history=history,
            retrieved_context=documents,
            current_question=message,
            rewritten_query=rewritten_query,
            learning_concept=learning_concept,
            incorrect_answer=incorrect_answer,
            stage_id=stage_id,
            concept_id=concept_id,
            personalized_context=personalized_context,
            learning_concept_title=(
                verified_context.title if verified_status == "verified" else None
            ),
        )
        trace.append(
            {
                "stage": "context",
                "status": "ok",
                "latency_ms": max(0, round((perf_counter() - context_started) * 1000)),
                "document_count": len(documents),
            }
        )
        if documents:
            answer = await self.harness.run(
                StageContract(
                    "answer_generation", "question + evidence context", "answer"
                ),
                lambda: self.answer_generator.generate(message, context),
                trace,
            )
        else:
            # A model must not improvise when retrieval found no approved evidence.
            answer = (
                "현재 확인된 학습자료가 없어 정확하게 설명하기 어려워요. "
                "질문과 관련된 학습자료를 먼저 확인해 주세요."
            )
        grounding_started = perf_counter()
        # '[출처: N]' 번호는 이 요청의 근거 블록에 실제로 실린 것만 대응한다.
        labels = getattr(context, "citation_labels", None) or {}
        positions = getattr(context, "paragraph_labels", {}) or {}
        validation = self.citation_validator.validate_and_build(
            answer, documents, labels
        )
        starter_diagnostics = {}
        if (
            documents
            and not retrieval_blocked
            and not (validation.valid and validation.grounded)
        ):
            candidate = reviewed_starter_answer(
                message,
                learning_concept=learning_concept,
                concept_codes=concept_codes,
                verified_context=verified_context,
                documents=documents,
                labels=labels,
                positions=positions,
            )
            if candidate:
                # 검수 문장으로 구성한 대체 답변도 기존 인용·근거 검증을 통과해야 한다.
                checked = self.citation_validator.validate_and_build(
                    candidate, documents, labels
                )
                if checked.valid and checked.grounded:
                    starter_diagnostics = {
                        "reviewed_starter_used": True,
                        "initial_hold_reason": validation.hold_reason,
                    }
                    answer, validation = candidate, checked
        trace.append(
            {
                "stage": "groundedness_validation",
                "status": "ok" if validation.grounded else "insufficient",
                "latency_ms": max(
                    0, round((perf_counter() - grounding_started) * 1000)
                ),
                "citation_valid": validation.valid,
                "citation_count": len(validation.citations),
                "hold_reason": validation.hold_reason,
            }
        )
        if retrieval_blocked:
            hold_reason = HOLD_RETRIEVAL_BLOCKED
        elif not documents:
            hold_reason = HOLD_NO_EVIDENCE
        else:
            hold_reason = validation.hold_reason
        grounding = {
            **validation.diagnostics(),
            **starter_diagnostics,
            "hold_reason": hold_reason,
            "verified_context": (
                "absent"
                if verified_context is None
                else "verified"
                if verified_status == "verified"
                else "not_verified"
            ),
            "allowed_document_count": len(allowed_document_ids),
            "evidence_document_count": len(
                {document.document_id for document in documents}
            ),
            "evidence_chunk_count": len(documents),
            **retrieval_signals,
        }
        # 범위(VERIFIED의 sourceDocumentIds)가 있으면, 최종 인용 문서가 모두 그 안인지.
        final_citations = validation.citations if validation.valid else []
        allowed_set = set(allowed_document_ids)
        grounding["citations_within_allowed"] = (
            all(item.document_id in allowed_set for item in final_citations)
            if verified_scope
            else None
        )
        if not validation.valid or not validation.grounded:
            # Remove unsupported reference markers. Identity validation cannot
            # prove facts, and an ungrounded answer must not reach the client.
            if validation.unsupported_references:
                answer = strip_citation_markers(
                    answer,
                    documents,
                    labels,
                    when=lambda marker: bool(marker.unknown),
                )
            citations = validation.citations if validation.valid else []
            if documents:
                answer = (
                    "확인된 학습자료만으로는 이 질문에 대한 답변을 충분히 "
                    "검증하기 어려워요. 관련 자료를 더 확인한 뒤 다시 질문해 주세요."
                )
        else:
            citations = validation.citations
            # 앱과 다음 턴이 한 가지 표기만 보도록 표준 형태로 다시 쓴다.
            answer = validation.normalized_answer or answer
        # 실제 인용 번호를 원문 변경 없이 문서·청크별로 합친다.
        paragraph_ids: dict[tuple[str, str], list[str]] = {}
        if validation.valid and validation.grounded:
            for number in dict.fromkeys(validation.cited_numbers):
                if number in positions and number in labels:
                    ids = paragraph_ids.setdefault(labels[number], [])
                    ids.append(positions[number])
        return RAGResult(
            conversation_id=conversation_id,
            answer=answer,
            citations=citations,
            rewritten_query=rewritten_query,
            retrieved_documents=documents,
            grounded=validation.grounded,
            history_from_seq=history_from_seq,
            trace=trace,
            grounding=grounding,
            paragraph_ids=paragraph_ids,
        )
