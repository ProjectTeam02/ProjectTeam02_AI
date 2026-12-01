"""G1: 비교 실행기의 첫 토큰 시간·생성 시간·출력 속도 계측 (외부 호출 없음)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.evaluation.model_selection import _model_summary
from app.model_comparison.catalog import MODEL_SPECS
from app.model_comparison.runner import ModelComparisonRunner
from app.model_comparison.timing import TimedLLM, tokens_per_second
from app.rag.generation.answer_generator import AnswerGenerator
from tests.test_model_comparison import comparison_case

ANSWER_CHUNKS = [
    "GDP는 일정 기간 한 나라 안에서 생산된 ",
    "최종 재화와 서비스의 가치예요.\n",
    "[출처: DOC-1/DOC-1:1]",
]
USAGE = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
FIRST_DELAY = 0.08
CHUNK_DELAY = 0.04


class FakeStreamingLLM:
    """조각마다 지연을 넣는 가짜 스트리밍 LLM. 마지막 조각에만 usage가 있다."""

    model_id = "fake/streaming"

    def __init__(self, usage: dict | None = USAGE):
        self.usage = usage

    async def acomplete(self, prompt: str):
        return SimpleNamespace(text="".join(ANSWER_CHUNKS), raw={"usage": self.usage})

    async def astream_complete(self, prompt: str):
        async def gen():
            text = ""
            await asyncio.sleep(FIRST_DELAY)
            for index, delta in enumerate(ANSWER_CHUNKS):
                if index:
                    await asyncio.sleep(CHUNK_DELAY)
                text += delta
                yield SimpleNamespace(delta=delta, text=text, raw={"choices": [1]})
            # OpenAI 호환 API처럼 내용 없는 마지막 조각에 usage가 온다.
            yield SimpleNamespace(delta="", text=text, raw={"usage": self.usage})

        return gen()


class FakeOneShotLLM:
    model_id = "fake/one-shot"

    async def acomplete(self, prompt: str):
        await asyncio.sleep(0.03)
        return SimpleNamespace(text="".join(ANSWER_CHUNKS), raw={"usage": USAGE})


@pytest.mark.asyncio
async def test_ttft_and_generation_time_match_fake_delays():
    timed = TimedLLM(FakeStreamingLLM())
    await timed.acomplete("prompt")
    timing = timed.last_timing
    expected_total = FIRST_DELAY + CHUNK_DELAY * (len(ANSWER_CHUNKS) - 1)
    assert FIRST_DELAY * 1000 <= timing.ttft_ms < FIRST_DELAY * 1000 + 60
    assert expected_total * 1000 <= timing.generation_ms < expected_total * 1000 + 80
    assert timing.ttft_ms < timing.generation_ms
    # 30 tokens over the time after the first chunk.
    assert timing.output_tokens_per_second == tokens_per_second(
        30, timing.ttft_ms, timing.generation_ms
    )
    assert timing.output_tokens_per_second is not None


@pytest.mark.asyncio
async def test_streamed_answer_and_usage_equal_one_shot_answer():
    llm = FakeStreamingLLM()
    one_shot = await llm.acomplete("prompt")
    streamed = await TimedLLM(llm).acomplete("prompt")
    assert streamed.text == one_shot.text
    assert AnswerGenerator._extract_usage(streamed) == AnswerGenerator._extract_usage(
        one_shot
    )


@pytest.mark.asyncio
async def test_stream_without_usage_leaves_usage_and_speed_null():
    timed = TimedLLM(FakeStreamingLLM(usage=None))
    response = await timed.acomplete("prompt")
    assert AnswerGenerator._extract_usage(response) is None
    assert timed.last_timing.ttft_ms is not None
    assert timed.last_timing.output_tokens_per_second is None


@pytest.mark.asyncio
async def test_non_streaming_llm_has_null_ttft_and_does_not_fail():
    timed = TimedLLM(FakeOneShotLLM())
    response = await timed.acomplete("prompt")
    assert response.text == "".join(ANSWER_CHUNKS)
    assert timed.last_timing.ttft_ms is None
    assert timed.last_timing.output_tokens_per_second is None
    assert timed.last_timing.generation_ms is not None


def test_tokens_per_second_needs_all_inputs():
    assert tokens_per_second(None, 10, 100) is None
    assert tokens_per_second(30, None, 100) is None
    assert tokens_per_second(30, 100, 100) is None
    assert tokens_per_second(30, 100, 1100) == 30.0


@pytest.mark.asyncio
async def test_runner_writes_timing_fields_and_keeps_cost(tmp_path: Path):
    output = tmp_path / "results.jsonl"
    runner = ModelComparisonRunner(
        settings=Settings(_env_file=None),
        model_specs=MODEL_SPECS[:1],
        llm_builder=lambda spec, settings: FakeStreamingLLM(),
    )
    results = await runner.run([comparison_case()], str(output), execute=True)

    assert len(results) == 1
    row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert row["status"] == "ok"
    assert row["answer"].startswith("GDP는")
    assert row["ttft_ms"] >= FIRST_DELAY * 1000
    assert row["generation_ms"] >= row["ttft_ms"]
    assert row["output_tokens_per_second"] is not None
    # 실행기는 usage를 input/output_tokens로 정리해 저장한다(기존 동작).
    assert row["usage"]["output_tokens"] == 30
    assert row["usage"]["input_tokens"] == 120
    assert row["latency_ms"] >= row["generation_ms"]


@pytest.mark.asyncio
async def test_runner_non_streaming_row_has_null_ttft(tmp_path: Path):
    output = tmp_path / "results.jsonl"
    runner = ModelComparisonRunner(
        settings=Settings(_env_file=None),
        model_specs=MODEL_SPECS[:1],
        llm_builder=lambda spec, settings: FakeOneShotLLM(),
    )
    await runner.run([comparison_case()], str(output), execute=True)
    row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert row["status"] == "ok"
    assert row["ttft_ms"] is None
    assert row["generation_ms"] is not None


def test_gate_counts_only_measured_ttft():
    model_id = MODEL_SPECS[0].model_id
    base = {"model_id": model_id, "mode": "live", "status": "ok", "latency_ms": 900}
    unmeasured = _model_summary(model_id, [{**base, "ttft_ms": None}], [])
    measured = _model_summary(model_id, [{**base, "ttft_ms": 310}], [])
    assert unmeasured["ttftAvailable"] is False
    assert measured["ttftAvailable"] is True
