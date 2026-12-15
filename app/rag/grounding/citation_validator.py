# 파일 역할: LlamaIndex 기반 RAG 검색·생성·메모리·인덱싱 기능을 제공합니다.
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from app.rag.grounding.citation_markers import (
    normalize_citations,
    parse_citations,
    strip_citation_markers,
)
from app.rag.grounding.opportunity_cost import contradicts_opportunity_cost
from app.rag.retrieval.types import RetrievedDocument

# 보류 사유 코드. 로그(tutor_grounding)에만 남고 응답 스키마에는 나가지 않는다.
# 검증기가 정하는 사유는 아래 순서에서 처음 해당하는 하나다.
HOLD_CITATION_MISSING = "CITATION_MISSING"
HOLD_CITATION_UNREADABLE = "CITATION_UNREADABLE"
HOLD_CITATION_UNKNOWN_ID = "CITATION_UNKNOWN_ID"
HOLD_CITATION_NOT_APPROVED = "CITATION_NOT_APPROVED"
HOLD_OVERLAP_INSUFFICIENT = "OVERLAP_INSUFFICIENT"
HOLD_OPPORTUNITY_COST_CONFLICT = "OPPORTUNITY_COST_CONFLICT"
HOLD_NONE = "NONE"
# 검증보다 앞에서 파이프라인이 정하는 사유.
HOLD_RETRIEVAL_BLOCKED = "RETRIEVAL_BLOCKED"
HOLD_NO_EVIDENCE = "NO_EVIDENCE"


@dataclass(slots=True)
class CitationValidationResult:
    # 클래스 역할: 관련 상태와 동작을 하나의 객체로 묶습니다.
    valid: bool
    grounded: bool
    citations: list[RetrievedDocument]
    unsupported_references: list[str]
    # 진단용 값. 위 네 필드의 판정에는 영향을 주지 않는다.
    hold_reason: str = HOLD_NONE
    marker_count: int = 0  # 출처 표기("출처:"/"source:") 수
    parsed_count: int = 0  # 문서ID/청크ID로 읽은 인용 수
    matched_count: int = 0  # 검색 결과와 일치한 인용 수
    unknown_document_count: int = 0  # 문서 ID부터 검색 결과에 없는 인용 수
    unknown_chunk_count: int = 0  # 문서 ID는 있는데 청크 ID가 다른 인용 수
    dropped_count: int = 0  # 일치한 인용이 함께 있어 버린 없는 번호·ID 인용 수
    # 통과한 답변의 출처 표기를 [출처: 문서ID/청크ID]로 다시 쓴 답변. 보류면 None.
    normalized_answer: str | None = None
    cited_numbers: tuple[int, ...] = ()

    def diagnostics(self) -> dict[str, object]:
        """로그에 남길 수 있는 값만 돌려준다. 답변·ID 문자열은 넣지 않는다."""
        return {
            "hold_reason": self.hold_reason,
            "citation_marker_count": self.marker_count,
            "citation_parsed_count": self.parsed_count,
            "citation_matched_count": self.matched_count,
            "citation_unknown_document_count": self.unknown_document_count,
            "citation_unknown_chunk_count": self.unknown_chunk_count,
            "citation_dropped_count": self.dropped_count,
        }


class CitationValidator:
    """Validate citation identity, not factual truth.

    Matching a document/chunk identifier proves only that the reference came from
    retrieved evidence. It does not replace human or model-based fact checking.
    """

    def __init__(self, approved_status: str = "approved", min_overlap: float = 0.08):
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        self.approved_status = approved_status
        self.min_overlap = min_overlap

    def validate(
        self, answer: str, sources: list[RetrievedDocument] | list[str]
    ) -> bool:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        if not answer.strip():
            return False
        if not sources:
            return False
        if all(isinstance(source, str) for source in sources):
            return all(source in answer for source in sources)
        result = self._result(answer, sources)  # type: ignore[arg-type]
        return result.valid and result.grounded

    def validate_and_build(
        self,
        answer: str,
        sources: list[RetrievedDocument],
        labels: Mapping[int, tuple[str, str]] | None = None,
    ) -> CitationValidationResult:
        """Validate an answer's citations.

        ``labels`` maps the ``[출처: N]`` numbers shown in this request's evidence
        block to (document_id, chunk_id); without it only full IDs are read.
        """
        return self._result(answer, sources, labels)

    def _result(
        self,
        answer: str,
        sources: list[RetrievedDocument],
        labels: Mapping[int, tuple[str, str]] | None = None,
    ) -> CitationValidationResult:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        source_by_key = {source.citation_key(): source for source in sources}
        parsed = parse_citations(answer, sources, labels)
        references = parsed.references
        unknown_known_document = parsed.unknown_known_document
        counts = {
            "marker_count": len(parsed.markers),
            "parsed_count": len(references) + len(parsed.unknown),
            "matched_count": len(references),
            "unknown_document_count": unknown_known_document.count(False),
            "unknown_chunk_count": unknown_known_document.count(True),
        }
        unsupported = parsed.unknown
        if unsupported and not references:
            # 검색 결과와 일치한 인용이 하나도 없으면 답 전체를 보류한다.
            return CitationValidationResult(
                False, False, [], unsupported, HOLD_CITATION_UNKNOWN_ID, **counts
            )
        # 일치한 인용이 있으면 없는 번호·ID의 인용만 버리고(본문에서 표기를 지움) 남은
        # 인용으로 판정한다. 겹침도 남은 인용의 근거만으로 계산한다.
        checked_answer = (
            normalize_citations(answer, parsed, drop_unknown=True)
            if unsupported
            else answer
        )
        counts["dropped_count"] = len(unsupported)

        referenced = []
        seen_keys: set[tuple[str, str]] = set()
        for document_id, chunk_id in references:
            key = (document_id, chunk_id)
            if key not in seen_keys:
                referenced.append(source_by_key[key])
                seen_keys.add(key)
        approved = [
            source
            for source in referenced
            if source.review_status == self.approved_status
        ]
        if not references:
            reason = (
                HOLD_CITATION_UNREADABLE
                if counts["marker_count"]
                else HOLD_CITATION_MISSING
            )
            return CitationValidationResult(
                False, False, approved, [], reason, **counts
            )
        if len(approved) != len(referenced):
            return CitationValidationResult(
                False, False, approved, [], HOLD_CITATION_NOT_APPROVED, **counts
            )
        grounded = self._has_claim_overlap(checked_answer, approved)
        reason = HOLD_NONE if grounded else HOLD_OVERLAP_INSUFFICIENT
        # 뒤의 올바른 예문 때문에 앞 문장의 반대 주장이 겹침 검사를 통과할 수 있다.
        if grounded and contradicts_opportunity_cost(checked_answer, approved):
            grounded = False
            reason = HOLD_OPPORTUNITY_COST_CONFLICT
        return CitationValidationResult(
            True,
            grounded,
            approved,
            [],
            reason,
            **counts,
            normalized_answer=(
                normalize_citations(answer, parsed, drop_unknown=True)
                if grounded
                else None
            ),
            cited_numbers=tuple(n for marker in parsed.markers for n in marker.numbers)
            if grounded else (),
        )

    def _has_claim_overlap(self, answer: str, sources: list[RetrievedDocument]) -> bool:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        answer_without_citations = strip_citation_markers(answer)
        answer_tokens = self._tokens(answer_without_citations)
        source_tokens = self._tokens(" ".join(source.content for source in sources))
        if not answer_tokens or not source_tokens:
            return False
        shared = answer_tokens & source_tokens
        overlap = len(shared) / len(answer_tokens)
        minimum_shared_terms = 1 if len(answer_tokens) <= 2 else 2
        return len(shared) >= minimum_shared_terms and overlap >= self.min_overlap

    @staticmethod
    def _tokens(text: str) -> set[str]:
        # 함수 역할: 입력을 처리하고 필요한 결과를 반환합니다.
        return set(re.findall(r"[A-Za-z0-9]{2,}|[가-힣]{2,}", text.lower()))
