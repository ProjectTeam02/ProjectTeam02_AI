"""두 추천 질문에서만 현재 근거 블록의 검수 문장을 재검증 후보로 구성한다."""

from dataclasses import dataclass

from app.rag.grounding.citation_markers import LABEL_FORMAT
from app.rag.grounding.paragraphs import reviewed_sentences
from app.rag.retrieval.types import RetrievedDocument
from app.schemas.tutor import VerifiedTutorContext


@dataclass(frozen=True, slots=True)
class _Starter:
    code: str
    document_id: str
    version: str
    paragraphs: tuple[int, ...]

    def allowed_by(self, context: VerifiedTutorContext) -> bool:
        """백엔드가 검증한 경우 해당 판본과 승인 상태도 일치해야 한다."""
        sources = [s for s in context.sources if s.document_id == self.document_id]
        return (
            context.verification_status.casefold() == "verified"
            and not context.blocking_reasons
            and context.concept_code == self.code
            and self.document_id in context.source_document_ids
            and len(sources) == 1
            and sources[0].document_version == self.version
            and (sources[0].review_status or "").casefold() == "approved"
            and (sources[0].license_review_status or "").casefold() == "approved"
        )


_STARTERS = {
    "기회비용이 뭔가요?": _Starter(
        "C0103", "SUP_R01_LEREN_OPPORTUNITY_COST", "2026-12-07.1", (3, 4)
    ),
    (
        "화폐의 세 가지 기능인 교환의 매개, 가치의 척도, 가치의 저장은 "
        "각각 무슨 뜻인가요? 쉽게 설명해 주세요."
    ): _Starter(
        "C1001",
        "SUP_R01_FED_MONEY",
        "sha256:9bc2744c927fe7b4686f2915cc1d1fefdda2ce76666aa123e0ad787b5cf61723",
        (1, 2, 3),
    ),
}


def reviewed_starter_answer(
    message: str,
    *,
    learning_concept: str | None,
    concept_codes: list[str] | None,
    verified_context: VerifiedTutorContext | None,
    documents: list[RetrievedDocument],
    labels: dict[int, tuple[str, str]],
    positions: dict[int, str],
) -> str | None:
    """승인된 전체 본문 중 이번 요청에서 실제로 제시한 문장만 사용한다."""
    starter = _STARTERS.get(message)
    if (
        not starter
        or learning_concept != starter.code
        or concept_codes != [starter.code]
        or (verified_context and not starter.allowed_by(verified_context))
    ):
        return None

    for doc in documents:
        if doc.document_id != starter.document_id or doc.version != starter.version:
            continue
        # 문서에 개념 코드가 없는 인덱스는 백엔드가 직접 승인한 범위만 허용한다.
        if doc.concept_code != starter.code and (
            doc.concept_code or not verified_context
        ):
            continue
        sentences = reviewed_sentences(doc)
        if len(sentences) < max(starter.paragraphs):
            continue
        numbers = {
            paragraph: number
            for number, paragraph in positions.items()
            if labels.get(number) == doc.citation_key()
        }
        if all(f"p{i}" in numbers for i in starter.paragraphs):
            return "\n\n".join(
                sentences[i - 1] + " " + LABEL_FORMAT.format(number=numbers[f"p{i}"])
                for i in starter.paragraphs
            )
    return None
