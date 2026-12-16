"""Input and output contracts for the model comparison batch."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from app.rag.retrieval.types import RetrievedDocument
from app.schemas.tutor import PersonalizedTutorContext


@dataclass(slots=True)
class ComparisonCase:
    case_id: str
    question: str
    corpus: list[RetrievedDocument]
    history: list[dict[str, Any]] = field(default_factory=list)
    learning_concept: str | None = None
    incorrect_answer: str | None = None
    stage_id: str | None = None
    concept_id: str | None = None
    concept_codes: list[str] | None = None
    personalized_context: PersonalizedTutorContext | None = None
    context_variant: str | None = None

    def __post_init__(self) -> None:
        normalized_history: list[dict[str, Any]] = []
        for index, item in enumerate(self.history, start=1):
            normalized = dict(item)
            normalized["sequence_no"] = int(
                normalized.get("sequence_no", normalized.get("sequenceNo", index))
            )
            normalized_history.append(normalized)
        self.history = normalized_history

    @classmethod
    def from_dict(
        cls, payload: dict[str, Any], line_number: int = 0
    ) -> "ComparisonCase":
        if not isinstance(payload, dict):
            raise ValueError(f"line {line_number}: case must be a JSON object")
        case_id = str(_first_value(payload, "case_id", "caseId") or "").strip()
        question = str(
            _first_value(payload, "question", "studentQuestion") or ""
        ).strip()
        if not case_id:
            raise ValueError(f"line {line_number}: case_id is required")
        if not question:
            raise ValueError(f"line {line_number}: question is required")

        raw_history = _first_value(
            payload, "history", "conversationHistory", default=[]
        )
        if not isinstance(raw_history, list):
            raise ValueError(f"line {line_number}: history must be a list")
        history: list[dict[str, Any]] = []
        for item in raw_history:
            if not isinstance(item, dict):
                raise ValueError(f"line {line_number}: history item must be an object")
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", "")).strip()
            if role not in {"user", "assistant", "summary"} or not content:
                raise ValueError(f"line {line_number}: history role/content is invalid")
            sequence_no = item.get("sequence_no", item.get("sequenceNo"))
            try:
                sequence_no = int(sequence_no or len(history) + 1)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"line {line_number}: history sequence number is invalid"
                ) from exc
            history.append(
                {"role": role, "content": content, "sequence_no": sequence_no}
            )

        raw_corpus = _first_value(payload, "corpus", "approvedEvidence", default=[])
        if not isinstance(raw_corpus, list):
            raise ValueError(f"line {line_number}: corpus must be a list")
        corpus = [_document_from_dict(document, line_number) for document in raw_corpus]
        personal = _first_value(payload, "personalized_context", "personalizedContext")
        personalized_context = (
            PersonalizedTutorContext.model_validate(personal)
            if personal is not None
            else None
        )
        concept_codes = _first_value(payload, "concept_codes", "conceptCodes")
        if concept_codes is not None:
            if not isinstance(concept_codes, list) or any(
                not isinstance(value, str) or not value.strip()
                for value in concept_codes
            ):
                raise ValueError(f"line {line_number}: concept_codes is invalid")
            concept_codes = [value.strip() for value in concept_codes]

        context_variant = _optional_string(
            _first_value(payload, "context_variant", "contextVariant")
        )

        return cls(
            case_id=case_id,
            question=question,
            corpus=corpus,
            history=history,
            learning_concept=_optional_string(
                _first_value(payload, "learning_concept", "learningConcept")
            ),
            incorrect_answer=_optional_string(
                _first_value(payload, "incorrect_answer", "incorrectAnswer")
            ),
            stage_id=_optional_string(_first_value(payload, "stage_id", "stageId")),
            concept_id=_optional_string(
                _first_value(payload, "concept_id", "conceptId")
            ),
            concept_codes=concept_codes,
            personalized_context=personalized_context,
            context_variant=context_variant,
        )

    def fingerprint(self) -> str:
        """Return a stable, non-reversible identifier for the case input."""

        payload = {
            "case_id": self.case_id,
            "question": self.question,
            "history": self.history,
            "corpus": [
                {
                    "document_id": document.document_id,
                    "chunk_id": document.chunk_id,
                    "content": document.content,
                    "review_status": document.review_status,
                }
                for document in self.corpus
            ],
            "learning_concept": self.learning_concept,
            "incorrect_answer": self.incorrect_answer,
            "stage_id": self.stage_id,
            "concept_id": self.concept_id,
            "concept_codes": self.concept_codes,
            "context_variant": self.context_variant,
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(slots=True)
class ComparisonResult:
    case_id: str
    model_id: str
    mode: str
    status: str
    latency_ms: int
    input_hash: str
    prompt_version: str
    answer: str | None = None
    rewritten_query: str | None = None
    grounding_status: str | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int | None] = field(default_factory=dict)
    estimated_cost_usd: float | None = None
    error_type: str | None = None
    error_code: str | None = None
    provider_status: int | None = None
    model_metadata: dict[str, Any] | None = None
    context_variant: str | None = None
    # Streaming timing of the answer-generation call. None when not measured.
    ttft_ms: int | None = None
    generation_ms: int | None = None
    output_tokens_per_second: float | None = None
    tpot_ms: float | None = None
    first_reasoning_ms: int | None = None
    content_chunk_count: int | None = None
    chunk_gap_median_ms: float | None = None
    chunk_gap_p95_ms: float | None = None
    chunk_gap_max_ms: float | None = None
    # 보류 사유와 인용 건수(tutor_grounding과 같은 항목). 답변·ID 문자열은 없다.
    grounding: dict[str, Any] | None = None
    output_truncated: bool | None = None
    # Call conditions (schema 2). A latency value is only comparable with values
    # measured under the same conditions; see docs/model_comparison.md.
    repetition: int = 1
    started_at: str | None = None
    run_location: str | None = None
    route: str | None = None
    requested_model_id: str | None = None
    response_model: str | None = None
    response_provider: str | None = None
    first_call_for_model: bool | None = None
    retry_count: int | None = None
    streamed: bool | None = None
    # How the first attempt ended. A retried row's own times belong to a later
    # attempt, so a first-attempt timeout would otherwise disappear.
    timeout_ms: int | None = None
    first_attempt_outcome: str | None = None
    first_attempt_ttft_ms: int | None = None
    first_attempt_provider: str | None = None
    # Routing (schema 3). The slug is what was requested; the name is how the
    # catalog says responses call that provider.
    routing_mode: str | None = None
    requested_provider: str | None = None
    requested_provider_name: str | None = None
    generation_id: str | None = None
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None
    finish_reason: str | None = None
    # RECORD sends the production prompt; AVOID puts a random value before it.
    cache_mode: str | None = None
    # Set when the row belongs to an experiment plan.
    plan_sha256: str | None = None
    time_block: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 3,
            "case_id": self.case_id,
            "model_id": self.model_id,
            "mode": self.mode,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "ttft_ms": self.ttft_ms,
            "generation_ms": self.generation_ms,
            "output_tokens_per_second": self.output_tokens_per_second,
            "tpot_ms": self.tpot_ms,
            "first_reasoning_ms": self.first_reasoning_ms,
            "content_chunk_count": self.content_chunk_count,
            "chunk_gap_median_ms": self.chunk_gap_median_ms,
            "chunk_gap_p95_ms": self.chunk_gap_p95_ms,
            "chunk_gap_max_ms": self.chunk_gap_max_ms,
            "input_hash": self.input_hash,
            "prompt_version": self.prompt_version,
            "answer": self.answer,
            "rewritten_query": self.rewritten_query,
            "grounding_status": self.grounding_status,
            "grounding": self.grounding,
            "output_truncated": self.output_truncated,
            "citations": self.citations,
            "usage": self.usage,
            "estimated_cost_usd": self.estimated_cost_usd,
            "error": (
                {
                    "type": self.error_type,
                    "code": self.error_code,
                    "provider_status": self.provider_status,
                }
                if self.error_type or self.error_code
                else None
            ),
            "model_metadata": self.model_metadata,
            "context_variant": self.context_variant,
            "conditions": {
                "repetition": self.repetition,
                "started_at": self.started_at,
                "run_location": self.run_location,
                "route": self.route,
                "requested_model_id": self.requested_model_id or self.model_id,
                "response_model": self.response_model,
                "response_provider": self.response_provider,
                "first_call_for_model": self.first_call_for_model,
                "retry_count": self.retry_count,
                "streamed": self.streamed,
                "timeout_ms": self.timeout_ms,
                "first_attempt_outcome": self.first_attempt_outcome,
                "first_attempt_ttft_ms": self.first_attempt_ttft_ms,
                "first_attempt_provider": self.first_attempt_provider,
                "routing_mode": self.routing_mode,
                "requested_provider": self.requested_provider,
                "requested_provider_name": self.requested_provider_name,
                "generation_id": self.generation_id,
                "cached_input_tokens": self.cached_input_tokens,
                "cache_write_tokens": self.cache_write_tokens,
                "finish_reason": self.finish_reason,
                "cache_mode": self.cache_mode,
                "plan_sha256": self.plan_sha256,
                "time_block": self.time_block,
            },
        }


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _first_value(payload: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in payload:
            return payload[key]
    return default


def _document_from_dict(payload: Any, line_number: int) -> RetrievedDocument:
    if not isinstance(payload, dict):
        raise ValueError(f"line {line_number}: corpus item must be an object")
    document_id = _first_value(payload, "document_id", "documentId", "sourceId")
    chunk_id = _first_value(payload, "chunk_id", "chunkId")
    source = _first_value(payload, "source", "publisher")
    required = {
        "content": payload.get("content"),
        "source": source,
        "document_id": document_id,
        "chunk_id": chunk_id,
    }
    missing = [key for key, value in required.items() if not str(value or "").strip()]
    if missing:
        raise ValueError(
            f"line {line_number}: corpus item missing {', '.join(missing)}"
        )
    allowed = set(RetrievedDocument.__dataclass_fields__)
    values = {key: value for key, value in payload.items() if key in allowed}
    values["document_id"] = document_id
    values["chunk_id"] = chunk_id
    values["source"] = source
    values["review_status"] = _first_value(
        payload, "review_status", "sourceReviewStatus", default="approved"
    )
    values["license"] = _first_value(payload, "license", "licenseStatus")
    values["content_hash"] = _first_value(payload, "content_hash", "contentHash")
    values["content"] = str(values["content"])
    values["source"] = str(values["source"])
    values["document_id"] = str(values["document_id"])
    values["chunk_id"] = str(values["chunk_id"])
    return RetrievedDocument(**values)
