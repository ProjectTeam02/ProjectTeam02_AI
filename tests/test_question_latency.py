"""문제 생성의 단계별 시간 로그(question_latency)와 집계를 검사한다 (외부 호출 없음)."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid

import httpx
import pytest

from app.core.config import Settings
from app.question_generation.jobs import (
    InMemoryQuestionJobRepository,
    QuestionGenerationJobService,
)
from app.question_generation.llm import LLMRequestError
from app.question_generation.service import QuestionGenerationService
from app.schemas.question_generation import GenerationJobRequest, GenerationRequest
from scripts import summarize_question_latency as script
from scripts.summarize_tutor_latency import parse_latency_lines
from tests.test_question_generation import (
    StaticEvidence,
    approved_response,
    evidence,
    generated_question,
    generation_response,
)

REVISE = {
    "decision": "REVISE",
    "independentAnswerIndex": 0,
    "issues": ["검증문제표식"],
    "feedback": "검증의견표식",
}
REJECT = {**REVISE, "decision": "REJECT"}


class TimedLLM:
    """(지연, 응답) 목록을 순서대로 돌려준다. 응답이 예외면 던진다."""

    def __init__(self, *steps):
        self.steps = list(steps)

    async def complete_json(self, *, system_prompt, user_payload):
        delay, response = self.steps.pop(0)
        await asyncio.sleep(delay)
        if isinstance(response, BaseException):
            raise response
        return response


class SlowEvidence(StaticEvidence):
    async def search(self, request):
        await asyncio.sleep(0.03)
        return self.sources


@pytest.fixture()
def lines(monkeypatch):
    """app 로거는 propagate=False일 수 있어 로거에 직접 붙인다."""
    found: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            found.append(record.getMessage())

    logger = logging.getLogger("app.question_generation.service")
    monkeypatch.setattr(logger, "handlers", [Capture(logging.INFO)])
    monkeypatch.setattr(logger, "isEnabledFor", lambda level: True)
    return found


def service(llm, sources=None, revisions=1):
    return QuestionGenerationService(
        settings=Settings(
            _env_file=None, question_max_revision_attempts=revisions, llm_model="m/x"
        ),
        llm=llm,
        evidence_provider=SlowEvidence(evidence() if sources is None else sources),
    )


def request(count=1) -> GenerationRequest:
    return GenerationRequest(
        topic="인플레이션", difficulty="MEDIUM", questionCount=count,
        learningObjectives=["물가상승률의 의미를 설명한다"],
    )


def batch(*names):
    questions = [
        {**generated_question(), "question": f"{name} 가장 적절한 것은 무엇인가?"}
        for name in names
    ]
    return {**generation_response({}), "questions": questions}


def records(lines):
    return parse_latency_lines(lines, "question_latency")


def near(value, expected):
    return expected - 2 <= value < expected + 60


@pytest.mark.asyncio
async def test_each_stage_has_its_own_time(lines):
    llm = TimedLLM((0.08, batch("질문원문표식?")), (0.05, approved_response()))
    result = await service(llm).generate(request())
    assert result.status == "COMPLETED"
    (record,) = records(lines)
    assert near(record["evidence_lookup_ms"], 30)
    assert near(record["qg_ms"], 80) and near(record["qv_ms"], 50)
    assert record["code_validation_ms"] < 20 and record["existing_lookup_ms"] < 20
    assert near(record["end_to_end_ms"], 160)
    assert record["qv_rounds_ms"] == [[record["qv_ms"]]]
    # 일어나지 않은 단계는 0이 아니라 없음이다.
    assert "revision_ms" not in record and "revision_rounds_ms" not in record
    assert record["status"] == "completed" and "failure_code" not in record
    assert record["model_id"] == "m/x" and record["question_count"] == 1
    assert set(record["stage_statuses"].values()) == {"ok"}


@pytest.mark.asyncio
async def test_rounds_keep_every_call_apart(lines):
    llm = TimedLLM(
        (0, batch("가?", "나?")),
        (0.02, REVISE), (0.06, batch("다?")), (0.04, approved_response()),
        (0.03, approved_response()),
    )
    result = await service(llm).generate(request(2))
    assert result.status == "COMPLETED"
    (record,) = records(lines)
    first, second = record["qv_rounds_ms"]
    # 첫 회차는 두 문항, 둘째 회차는 고친 문항 하나다.
    assert near(first[0], 20) and near(first[1], 30) and near(second[0], 40)
    assert len(record["revision_rounds_ms"]) == 1
    assert near(record["revision_rounds_ms"][0][0], 60)
    assert abs(record["qv_ms"] - sum(first) - sum(second)) <= 2


TIMEOUT = LLMRequestError("LLM request failed")
TIMEOUT.__cause__ = httpx.ReadTimeout("slow")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "steps,stage,status,code",
    [
        ([TIMEOUT], "qg_ms", "timeout", "GENERATION_FAILED"),
        ([LLMRequestError("x")], "qg_ms", "error", "GENERATION_FAILED"),
        (["not json"], "qg_ms", "invalid_response", "GENERATION_FAILED"),
        ([{**batch(), "error": "CONFLICTING_EVIDENCE"}], "qg_ms", "declined",
         "CONFLICTING_EVIDENCE"),
        ([batch("가?", "나?")], "code_validation_ms", "rejected", "GENERATION_FAILED"),
        ([batch("가?"), TIMEOUT], "qv_ms", "timeout", "GENERATION_FAILED"),
        ([batch("가?"), REJECT], "qv_ms", "rejected", "GENERATION_FAILED"),
        ([batch("가?"), {**approved_response(), "independentAnswerIndex": 2}],
         "qv_ms", "answer_mismatch", "GENERATION_FAILED"),
        ([batch("가?"), REVISE, LLMRequestError("x")], "revision_ms", "error",
         "GENERATION_FAILED"),
        ([batch("가?"), REVISE, batch("나?"), REVISE], "qv_ms", "revision_limit",
         "GENERATION_FAILED"),
    ],
)
async def test_failures_name_the_stage(lines, steps, stage, status, code):
    result = await service(TimedLLM(*[(0, s) for s in steps])).generate(request())
    assert result.status == "FAILED" and result.error.value == code
    (record,) = records(lines)
    assert record["status"] == "failed" and record["failure_code"] == code
    assert record["stage_statuses"][stage] == status
    others = {v for k, v in record["stage_statuses"].items() if k != stage}
    assert others <= {"ok"}


@pytest.mark.asyncio
async def test_missing_evidence_stops_before_any_call(lines):
    await service(TimedLLM(), sources=[]).generate(request())
    (record,) = records(lines)
    assert record["failure_code"] == "INSUFFICIENT_EVIDENCE"
    assert record["stage_statuses"] == {"evidence_lookup_ms": "insufficient"}
    assert "qg_ms" not in record


@pytest.mark.asyncio
async def test_interrupted_run_is_logged_and_still_raises(lines):
    task = asyncio.create_task(
        service(TimedLLM((5, batch("가?")))).generate(request())
    )
    await asyncio.sleep(0.08)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    (record,) = records(lines)
    assert record["failure_code"] == "CancelledError"
    assert record["stage_statuses"]["qg_ms"] == "cancelled"


@pytest.mark.asyncio
async def test_job_logs_its_request_id_and_the_response_is_unchanged(lines):
    llm = TimedLLM((0, batch("질문원문표식?")), (0, approved_response()))
    jobs = QuestionGenerationJobService(service(llm), InMemoryQuestionJobRepository())
    request_id = uuid.uuid4()
    payload = {**request().model_dump(), "request_id": request_id}
    job = await jobs.submit(GenerationJobRequest(**payload))
    (record,) = records(lines)
    assert record["request_id"] == str(request_id)
    body = job.response().model_dump_json(by_alias=True)
    assert job.execution_status == "COMPLETED"
    assert not any(name in body for name in ("qg_ms", "rounds_ms", "end_to_end"))


@pytest.mark.asyncio
async def test_no_text_reaches_the_log(lines):
    llm = TimedLLM(
        (0, batch("질문원문표식?")), (0, REVISE), (0, batch("수정질문표식?")),
        (0, REJECT),
    )
    result = await service(llm).generate(request())
    (line,) = [text for text in lines if text.startswith("question_latency ")]
    secrets = ["질문원문표식", "수정질문표식", "검증문제표식", "검증의견표식",
               "인플레이션", "물가상승률", "DOC-1", "BOK-1", result.error_detail]
    assert not [secret for secret in secrets if secret in line]


# --- 집계 ------------------------------------------------------------------------


def line(total=100, status="completed", count=1, **extra):
    return "2026 INFO app question_latency " + json.dumps({
        "event": "question_latency", "status": status, "end_to_end_ms": total,
        "question_count": count, "model_id": "m", "prompt_versions": {"qg": "1"},
        "stage_statuses": {}, **extra,
    })


def test_summary_separates_conditions_outcomes_and_rounds():
    found = [
        line(100, qg_ms=60, qv_ms=30, qv_rounds_ms=[[10, 20], [30]],
             revision_rounds_ms=[[40]], revision_ms=40,
             stage_statuses={"qg_ms": "ok"}),
        line(300, qg_ms=80, qv_rounds_ms=[[30]], stage_statuses={"qg_ms": "ok"}),
        line(5, status="failed", failure_code="GENERATION_FAILED", qg_ms=4,
             stage_statuses={"qg_ms": "timeout"}),
        line(900, count=5),
        "tutor_latency " + json.dumps({"event": "tutor_latency", "end_to_end_ms": 1}),
    ]
    summary = script.summarize(
        parse_latency_lines(found, "question_latency"), min_samples=2, label="staging"
    )
    assert summary["run_count"] == 4 and summary["source_label"] == "staging"
    one, five = summary["groups"]
    assert (one["condition"]["question_count"], one["run_count"]) == (1, 3)
    assert five["run_count"] == 1
    assert one["end_to_end_ms"]["completed"]["p50_ms"] == 200
    assert one["end_to_end_ms"]["failed"]["max_ms"] == 5
    assert one["failure_codes"] == {"GENERATION_FAILED": 1}
    assert one["metrics"]["qg_ms"]["statuses"] == {"ok": 2, "timeout": 1}
    assert one["metrics"]["existing_lookup_ms"]["p50_ms"] is None
    first, second = one["calls"]["qv_rounds_ms"]
    assert first["sample_count"] == 3 and first["p50_ms"] == 20
    assert second["sample_count"] == 1 and second["insufficient_samples"] is True
    assert one["revised_run_count"] == 1


def test_summary_command_reads_a_log_file(tmp_path, capsys):
    path = tmp_path / "log.txt"
    path.write_text(line() + "\n" + "다른 로그\n", "utf-8")
    assert script.main([str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["run_count"] == 1
    path.write_text("", "utf-8")
    script.main([str(path)])
    assert json.loads(capsys.readouterr().out)["groups"] == []
    with pytest.raises(SystemExit):
        script.main([str(path), "--min-samples", "0"])
