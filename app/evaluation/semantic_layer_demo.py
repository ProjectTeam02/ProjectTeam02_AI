# 파일 역할: 학습 기록만 다른 합성 학습자 둘을 같은 내부 튜터 경로에 넣어
# 시맨틱 레이어의 효과를 나란히 보여 준다.
"""Semantic layer demo with synthetic learners (no real user data).

Two synthetic learners ask the same question with the same knowledge scope.
Only their learning records differ (Backend-computed 0~1 values, misconception
hypotheses, Backend-validated question candidates). Both requests go through
``TutorService.answer_internal`` with an in-memory retriever and a fixed mock
generator, and the demo compares

- the personalized and concept-graph blocks placed in the context,
- ``tutoringMeta`` (diagnosis, strategy) and ``proposedAction``,
- the retrieved evidence documents, which must be identical: facts come only
  from approved documents and never change with the learner.

The default mock generator returns a fixed sentence, so it cannot show
differences in the answer body. ``run_demo(llm=...)`` sends each request to a
real tutor model instead (explicit approval needed). Those answers pass the same
grounding validation and leak check and are shown as returned, including holds.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings
from app.core.exceptions import GenerationError
from app.rag.generation.answer_generator import AnswerGenerator
from app.rag.indexing.llm_factory import LLMFactory
from app.rag.memory.context_builder import ContextBundle
from app.rag.memory.history_manager import HistoryManager
from app.rag.pipeline import MultiTurnRAG
from app.rag.retrieval.retriever import InMemoryRetriever, Retriever
from app.rag.retrieval.types import RetrievedDocument
from app.schemas.tutor import InternalTutorRequest
from app.services.tutor_recommendation import recommend
from app.services.tutor_service import TutorService

SYNTHETIC_NOTICE = (
    "이 시연의 학습자·문서·문항은 모두 합성 픽스처입니다. "
    "실제 사용자 데이터가 아닙니다."
)
MOCK_NOTICE = (
    "답변은 고정 문장을 돌려주는 모의 모델이 만들었습니다. "
    "답변 본문의 차이는 보여 주지 않습니다."
)
LIVE_NOTICE = (
    "답변은 실제 튜터 모델이 만들었고 고르거나 다듬지 않았습니다. "
    "학습자마다 한 번만 답했으므로, 본문 차이가 학습 기록 때문인지 "
    "모델의 변동인지는 이 결과로 가를 수 없습니다."
)
# The candidate list, not the AI, decides which question can be recommended.
ACTION_REASON = (
    "추천 문항이 다른 이유: 백엔드가 두 학습자에게 서로 다른 후보 문항을 보냈습니다. "
    "AI는 받은 후보 안에서만 고르며, 취약 개념을 찾아 추천한 것이 아닙니다."
)
STRATEGY_NOTE = (
    "교수 전략은 응답(tutoringMeta)에만 있습니다. 이 시연의 요청에는 백엔드가 보내는 "
    "teachingStrategy가 없어 전략이 답변 프롬프트에 들어가지 않습니다."
)

CURRENT_CONCEPT = "SYN_RATE"
PREREQUISITE_CONCEPT = "SYN_MONEY"
CONCEPT_TITLES = {CURRENT_CONCEPT: "기준금리", PREREQUISITE_CONCEPT: "통화량"}
QUESTION = "기준금리가 오르면 대출금리는 왜 같이 오르나요?"

PERSONALIZED_HEADER = "[개인화 학습정보"
GRAPH_HEADER = "[검수된 개념 그래프"

# 합성 식별자. 실제 DB 값이 아니다.
_IDS = {
    "conversation": "00000000-0000-4000-8000-000000000001",
    "learner_weak": "00000000-0000-4000-8000-0000000000a1",
    "learner_familiar": "00000000-0000-4000-8000-0000000000b1",
    "stage": "00000000-0000-4000-8000-000000000010",
    "attempt_weak": "00000000-0000-4000-8000-000000000021",
    "attempt_familiar": "00000000-0000-4000-8000-000000000022",
    "question_prereq": "00000000-0000-4000-8000-000000000031",
    "question_apply": "00000000-0000-4000-8000-000000000032",
    "evidence_q1": "00000000-0000-4000-8000-000000000041",
    "evidence_q2": "00000000-0000-4000-8000-000000000042",
}


def synthetic_documents() -> list[RetrievedDocument]:
    """Approved synthetic documents. The same corpus serves both learners."""
    return [
        RetrievedDocument(
            content=(
                "기준금리가 오르면 은행의 자금 조달 비용이 높아져 대출금리 상승 압력이 "
                "생길 수 있습니다."
            ),
            source="synthetic-fixture",
            source_id="SRC-SYN-RATE",
            document_id="DOC-SYN-RATE",
            chunk_id="DOC-SYN-RATE:1",
            title="합성 학습자료: 기준금리와 대출금리",
            version="v1",
            concept_code=CURRENT_CONCEPT,
            review_status="approved",
        ),
        RetrievedDocument(
            content="통화량은 시중에 돌고 있는 돈의 양을 말합니다.",
            source="synthetic-fixture",
            source_id="SRC-SYN-MONEY",
            document_id="DOC-SYN-MONEY",
            chunk_id="DOC-SYN-MONEY:1",
            title="합성 학습자료: 통화량",
            version="v1",
            concept_code=PREREQUISITE_CONCEPT,
            review_status="approved",
        ),
    ]


FIXED_ANSWER = (
    "기준금리가 오르면 은행의 자금 조달 비용이 높아져 대출금리 상승 압력이 "
    "생길 수 있습니다.\n"
    "[출처: DOC-SYN-RATE/DOC-SYN-RATE:1]"
)


class _CaptureGenerator:
    """Mock generator: keeps the context it was given and returns a fixed answer."""

    llm = object()
    model_id = "mock/semantic-layer-demo"
    last_usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def __init__(self) -> None:
        self.context: ContextBundle | None = None

    async def generate(self, query: str, context: ContextBundle) -> str:
        del query
        self.context = context
        return FIXED_ANSWER


class _LiveGenerator(AnswerGenerator):
    """The production answer generator, also keeping the context it was given."""

    context: ContextBundle | None = None

    async def generate(self, query: str, context: ContextBundle) -> str:
        self.context = context
        return await super().generate(query, context)


class CallLimitedLLM:
    """Count and cap provider calls. One instance is shared by both learners."""

    def __init__(self, inner, max_calls: int):
        self.inner = inner
        self.model_id = getattr(inner, "model", "unknown")
        self.max_calls = max_calls
        self.calls = 0

    async def acomplete(self, prompt: str):
        if self.calls >= self.max_calls:
            raise RuntimeError("maximum demo calls reached")
        self.calls += 1
        return await self.inner.acomplete(prompt)


def max_live_calls(settings: Settings) -> int:
    """Most provider calls a live demo can make, pipeline retries included."""
    return len(learner_requests()) * (settings.rag_max_retries + 1)


def build_live_llm(settings: Settings, max_calls: int) -> CallLimitedLLM:
    """The configured tutor model, without the fallback model."""
    llm = LLMFactory(settings.for_tutor()).create()
    if llm is None:
        raise ValueError("a live demo needs a configured tutor LLM provider")
    # The client's own retries would not be counted against max_calls.
    llm.max_retries = 0
    return CallLimitedLLM(llm, max_calls)


def _graph(prerequisite_mastery: float) -> dict[str, Any]:
    return {
        "currentConceptCode": CURRENT_CONCEPT,
        "prerequisiteConcepts": [
            {
                "conceptCode": PREREQUISITE_CONCEPT,
                "title": "통화량",
                "relationshipType": "PREREQUISITE",
                "relationReviewStatus": "approved",
                "depth": 1,
            }
        ],
        "relatedConcepts": [],
        "learnerConceptMastery": {PREREQUISITE_CONCEPT: prerequisite_mastery},
    }


def _base_request(user_id: str, attempt_id: str) -> dict[str, Any]:
    return {
        "requestId": str(uuid.UUID(int=uuid.UUID(user_id).int + 1)),
        "conversationId": _IDS["conversation"],
        "userId": user_id,
        "question": QUESTION,
        "modelTier": "BASIC",
        "history": [],
        "context": {
            "entryPoint": "STAGE",
            "stageId": _IDS["stage"],
            "conceptCode": CURRENT_CONCEPT,
            "attemptId": attempt_id,
        },
        "knowledgeScope": {"conceptCodes": [CURRENT_CONCEPT]},
        # Backend가 검증한 개념과 승인 문서 목록. 두 학습자에게 같다.
        # 검색 범위 = 승인 문서.
        "verifiedContext": {
            "verificationStatus": "VERIFIED",
            "conceptCode": CURRENT_CONCEPT,
            "title": "기준금리",
            "sourceDocumentIds": ["DOC-SYN-RATE"],
            "sources": [
                {
                    "documentId": "DOC-SYN-RATE",
                    "documentVersion": "v1",
                    "title": "합성 학습자료: 기준금리와 대출금리",
                    "reviewStatus": "approved",
                    "licenseReviewStatus": "approved",
                }
            ],
        },
    }


def learner_requests() -> dict[str, InternalTutorRequest]:
    """Two synthetic learners: same question and scope, different records."""
    weak = _base_request(_IDS["learner_weak"], _IDS["attempt_weak"])
    weak["personalizedContext"] = {
        "learnerProfile": {
            "conceptCode": CURRENT_CONCEPT,
            "accuracyRate": 0.35,
            "recentIncorrectCount": 3,
            "estimatedMastery": 0.30,
            "weaknessScore": 0.75,
            "currentStageId": _IDS["stage"],
            "dataSufficiency": "SUFFICIENT",
        },
        "misconceptionHypotheses": [
            {
                "hypothesisType": "KNOWLEDGE_GAP",
                "status": "UNCONFIRMED",
                "conceptCode": PREREQUISITE_CONCEPT,
                "evidenceIds": ["SYN-EVIDENCE-1", "SYN-EVIDENCE-2"],
                "observationCount": 3,
                "confidence": 0.6,
            }
        ],
        "diagnosisEvidence": [
            {
                "evidenceId": "SYN-EVIDENCE-1",
                "evidenceType": "INCORRECT_ANSWER",
                "reviewStatus": "approved",
                "questionId": _IDS["evidence_q1"],
            },
            {
                "evidenceId": "SYN-EVIDENCE-2",
                "evidenceType": "INCORRECT_ANSWER",
                "reviewStatus": "approved",
                "questionId": _IDS["evidence_q2"],
            },
        ],
        "recentAssessments": [],
        "conceptGraphContext": _graph(prerequisite_mastery=0.20),
    }
    # Backend가 검증해 보낸 후보: 선수 개념 복습 문항
    weak["eligibleQuestionCandidates"] = [
        {
            "questionId": _IDS["question_prereq"],
            "conceptCode": PREREQUISITE_CONCEPT,
            "stageId": _IDS["stage"],
            "attemptId": _IDS["attempt_weak"],
        }
    ]

    familiar = _base_request(_IDS["learner_familiar"], _IDS["attempt_familiar"])
    familiar["personalizedContext"] = {
        "learnerProfile": {
            "conceptCode": CURRENT_CONCEPT,
            "accuracyRate": 0.90,
            "recentIncorrectCount": 0,
            "estimatedMastery": 0.85,
            "weaknessScore": 0.10,
            "currentStageId": _IDS["stage"],
            "dataSufficiency": "SUFFICIENT",
        },
        "misconceptionHypotheses": [],
        "diagnosisEvidence": [],
        "recentAssessments": [],
        "conceptGraphContext": _graph(prerequisite_mastery=0.90),
    }
    # Backend가 검증해 보낸 후보: 현재 개념 응용 문항
    familiar["eligibleQuestionCandidates"] = [
        {
            "questionId": _IDS["question_apply"],
            "conceptCode": CURRENT_CONCEPT,
            "stageId": _IDS["stage"],
            "attemptId": _IDS["attempt_familiar"],
        }
    ]
    return {
        "선수 개념이 취약한 학습자": InternalTutorRequest.model_validate(weak),
        "선수 개념에 익숙한 학습자": InternalTutorRequest.model_validate(familiar),
    }


def context_block(text: str, header: str) -> str | None:
    """The context section that starts with ``header`` (sections are separated
    by blank lines), or None if the section is absent."""
    for section in text.split("\n\n"):
        if section.startswith(header):
            return section
    return None


_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")
_DECIMAL_RE = re.compile(r"(?<![\d.])[01]\.\d+")
_STRATEGY_RE = re.compile(r"\b[A-Z]+(?:_[A-Z]+)+_V\d+\b")


def leaked_internal_values(answer: str, request: InternalTutorRequest) -> list[str]:
    """Scores and internal codes that appear in the answer body.

    The trailing citation line is excluded because it is the agreed source
    marker format, not body text.
    """
    body = "\n".join(
        line for line in answer.splitlines() if not line.strip().startswith("[출처:")
    )
    found: list[str] = []
    codes = {CURRENT_CONCEPT, PREREQUISITE_CONCEPT}
    if request.context and request.context.concept_code:
        codes.add(request.context.concept_code)
    found += [code for code in sorted(codes) if code in body]
    found += _UUID_RE.findall(body)
    found += _DECIMAL_RE.findall(body)
    found += _STRATEGY_RE.findall(body)
    for marker in ("정답률", "숙련도", "취약도", "weaknessScore", "estimatedMastery"):
        if marker in body:
            found.append(marker)
    return found


@dataclass(slots=True)
class LearnerDemoResult:
    label: str
    weakness: float | None
    prerequisite_mastery: float | None
    personalized_block: str | None
    graph_block: str | None
    diagnosis: str
    needs_followup: bool
    strategy: str
    action_type: str
    action_concept: str | None
    action_question_id: str | None
    action_priority: str
    source_document_ids: list[str] = field(default_factory=list)
    grounding_status: str = ""
    answer: str = ""
    leaks: list[str] = field(default_factory=list)


async def run_demo(llm: Any = None) -> list[LearnerDemoResult]:
    """Run both learners. ``llm=None`` uses the fixed mock generator."""
    results: list[LearnerDemoResult] = []
    for label, request in learner_requests().items():
        generator = _CaptureGenerator() if llm is None else _LiveGenerator(llm=llm)
        pipeline = MultiTurnRAG(
            history_manager=HistoryManager(),
            retriever=Retriever(InMemoryRetriever(synthetic_documents())),
            answer_generator=generator,
        )
        personalized = request.personalized_context
        mastery = personalized.concept_graph_context.learner_concept_mastery
        try:
            response = await TutorService(pipeline).answer_internal(request)
        except GenerationError as exc:
            # Show the failure; do not replace it with another answer.
            response, error = None, type(exc).__name__
        else:
            error = None
        meta, action = recommend(request)
        context = generator.context
        text = context.text if context else ""
        answer = response.answer if response else ""
        results.append(
            LearnerDemoResult(
                label=label,
                weakness=personalized.learner_profile.weakness_score,
                prerequisite_mastery=mastery.get(PREREQUISITE_CONCEPT),
                personalized_block=context_block(text, PERSONALIZED_HEADER),
                graph_block=context_block(text, GRAPH_HEADER),
                diagnosis=meta.diagnosis.misconception_type.value,
                needs_followup=meta.diagnosis.needs_followup,
                strategy=f"{meta.strategy.strategy_id}/{meta.strategy.strategy_version}",
                action_type=action.type.value,
                action_concept=action.concept_code,
                action_question_id=action.question_id,
                action_priority=action.priority.value,
                # Retrieved, not cited: a held answer has no citations.
                source_document_ids=sorted(
                    {item.document_id for item in context.documents} if context else ()
                ),
                grounding_status=(
                    response.grounding_status.value if response else f"실패({error})"
                ),
                answer=answer,
                leaks=leaked_internal_values(answer, request),
            )
        )
    return results


def _connection_lines(results: list[LearnerDemoResult]) -> list[str]:
    """Learning record -> explanation input -> review question, one line each."""

    def joined(describe) -> str:
        return " / ".join(f"{r.label}: {describe(r)}" for r in results)

    def explanation_input(r: LearnerDemoResult) -> str:
        hypothesis = "미확정 오개념 가설" in (r.personalized_block or "")
        return "지표" + (" + 미확정 오개념 가설과 진단 근거" if hypothesis else "만")

    def review_question(r: LearnerDemoResult) -> str:
        return f"{CONCEPT_TITLES.get(r.action_concept, '—')} 문항"

    def record(r: LearnerDemoResult) -> str:
        return f"취약도 {r.weakness}, 선수 개념 숙련도 {r.prerequisite_mastery}"

    return [
        f"1. 학습 기록 — {joined(record)}",
        f"2. 달라진 설명 입력 — {joined(explanation_input)}",
        f"3. 달라진 복습 문항 — {joined(review_question)}",
    ]


def _leak_cell(result: LearnerDemoResult) -> str:
    if not result.answer:
        return "검사할 답변 없음"
    return ", ".join(result.leaks) or "없음"


def _answer_cell(result: LearnerDemoResult) -> str:
    if not result.answer:
        return "답변 없음"
    # Table formatting only; the wording is the returned answer.
    text = result.answer.replace("|", "\\|").replace("\n", "<br>")
    return text if result.grounding_status == "GROUNDED" else f"**보류** — {text}"


def format_report(results: list[LearnerDemoResult], *, live: bool = False) -> str:
    lines = [
        "# 시맨틱 레이어 시연 (합성 픽스처)",
        "",
        *_connection_lines(results),
        "",
        ACTION_REASON,
        "",
        SYNTHETIC_NOTICE,
        LIVE_NOTICE if live else MOCK_NOTICE,
        f"공통 질문: {QUESTION}",
        f"공통 범위: knowledgeScope.conceptCodes=[{CURRENT_CONCEPT}], "
        "verifiedContext.sourceDocumentIds=[DOC-SYN-RATE]",
        "",
        "## 1. tutoringMeta와 proposedAction",
        "",
        "| 항목 | " + " | ".join(r.label for r in results) + " |",
        "|---|" + "---|" * len(results),
    ]
    rows = [
        ("진단 유형", lambda r: r.diagnosis),
        ("추가 확인 필요", lambda r: "예" if r.needs_followup else "아니오"),
        ("교수 전략", lambda r: r.strategy),
        ("proposedAction 유형", lambda r: r.action_type),
        ("proposedAction 개념", lambda r: r.action_concept or "—"),
        ("proposedAction 문항", lambda r: r.action_question_id or "—"),
        ("우선순위", lambda r: r.action_priority),
        ("검색된 근거 문서", lambda r: ", ".join(r.source_document_ids) or "—"),
        ("근거 검증", lambda r: r.grounding_status),
        ("답변 본문 내부 값 노출", _leak_cell),
    ]
    for name, getter in rows:
        lines.append(f"| {name} | " + " | ".join(getter(r) for r in results) + " |")
    same_sources = len({tuple(r.source_document_ids) for r in results}) == 1
    lines += [
        "",
        "근거 문서 동일 여부: "
        + (
            "같음 (사실의 출처는 학습자에 따라 바뀌지 않음)"
            if same_sources
            else "다름 (확인 필요)"
        ),
        "",
        STRATEGY_NOTE,
        "",
    ]
    if live:
        lines += [
            "## 답변 본문",
            "",
            "| " + " | ".join(r.label for r in results) + " |",
            "|" + "---|" * len(results),
            "| " + " | ".join(_answer_cell(r) for r in results) + " |",
            "",
        ]
    lines.append("## 2. 컨텍스트에 실린 블록")
    for result in results:
        lines += [
            "",
            f"### {result.label}",
            "",
            "```text",
            result.personalized_block or "(개인화 블록 없음)",
            "",
            result.graph_block or "(개념 그래프 블록 없음)",
            "```",
        ]
    return "\n".join(lines)
