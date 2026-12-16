"""P3: TPOT, 조각 간격, 첫 추론 조각 시간 (외부 호출 없음)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.model_comparison.catalog import MODEL_SPECS
from app.model_comparison.runner import ModelComparisonRunner
from app.model_comparison.timing import TimedLLM, has_reasoning
from tests.test_model_comparison import comparison_case

STREAM_FIELDS = (
    "tpot_ms", "first_reasoning_ms", "content_chunk_count",
    "chunk_gap_median_ms", "chunk_gap_p95_ms", "chunk_gap_max_ms",
)


def usage(tokens, **details):
    value = {"prompt_tokens": 10, "completion_tokens": tokens, "total_tokens": 0}
    return {**value, "completion_tokens_details": details} if details else value


class ChunkLLM:
    """(지연, 내용, 추론) 목록을 그대로 흘려보낸다. usage는 마지막 빈 조각에 온다."""

    model_id = "fake/chunks"

    def __init__(self, chunks, usage=None, tail=0.0):
        self.chunks, self.usage, self.tail = chunks, usage, tail

    async def astream_complete(self, prompt: str):
        async def gen():
            text = ""
            for delay, content, reasoning in self.chunks:
                await asyncio.sleep(delay)
                text += content
                delta = {"content": content, "reasoning": reasoning}
                yield SimpleNamespace(
                    delta=content, text=text, raw={"choices": [{"delta": delta}]}
                )
            await asyncio.sleep(self.tail)
            yield SimpleNamespace(delta="", text=text, raw={"usage": self.usage})

        return gen()


async def measure(*args, **kwargs):
    timed = TimedLLM(ChunkLLM(*args, **kwargs))
    await timed.acomplete("p")
    return timed.last_timing


def near(value, expected, slack=60):
    return expected - 2 <= value < expected + slack


@pytest.mark.asyncio
async def test_gaps_follow_each_chunk_delay():
    delays = [0.05, 0.02, 0.1, 0.04]
    timing = await measure([(d, "가", None) for d in delays], usage(4))
    assert timing.content_chunk_count == 4
    assert near(timing.chunk_gap_median_ms, 40)
    # 간격이 3개이면 p95는 가장 큰 값이다.
    assert near(timing.chunk_gap_max_ms, 100)
    assert timing.chunk_gap_p95_ms == timing.chunk_gap_max_ms
    assert timing.tpot_ms == round((timing.generation_ms - timing.ttft_ms) / 3, 2)
    assert timing.first_reasoning_ms is None


@pytest.mark.asyncio
async def test_empty_first_chunk_is_not_the_first_content():
    chunks = [(0.0, "", None), (0.06, "가", None), (0.0, "", None), (0.04, "나", None)]
    timing = await measure(chunks, usage(2))
    assert near(timing.ttft_ms, 60)
    assert timing.content_chunk_count == 2
    # 빈 조각은 간격을 나누지 않는다.
    assert near(timing.chunk_gap_max_ms, 40)


@pytest.mark.asyncio
async def test_reasoning_before_content_has_its_own_time_and_no_tpot():
    chunks = [
        (0.03, "", "생각"), (0.05, "", "생각"), (0.02, "가", None), (0.02, "나", None),
    ]
    timing = await measure(chunks, usage(40, reasoning_tokens=38))
    assert near(timing.first_reasoning_ms, 30)
    assert near(timing.ttft_ms, 100)
    assert timing.content_chunk_count == 2
    # 추론 토큰 38개를 첫 조각 뒤의 시간으로 나누면 실제보다 훨씬 빠르게 나온다.
    assert timing.tpot_ms is None


@pytest.mark.asyncio
async def test_reported_reasoning_tokens_without_chunks_also_leave_tpot_null():
    chunks = [(0.02, "가", None), (0.02, "나", None)]
    hidden = await measure(chunks, usage(40, reasoning_tokens=38))
    assert hidden.first_reasoning_ms is None and hidden.tpot_ms is None
    none = await measure(chunks, usage(40, reasoning_tokens=0))
    assert none.tpot_ms is not None


@pytest.mark.asyncio
async def test_reasoning_marker_after_the_answer_is_not_reasoning_time():
    """Gemini는 추론 토큰이 0이어도 답이 끝날 때 추론 서명 조각을 하나 보낸다."""
    chunks = [(0.02, "가", None), (0.02, "나", None), (0.0, "", "서명")]
    timing = await measure(chunks, usage(40, reasoning_tokens=0))
    assert timing.first_reasoning_ms is None
    assert timing.tpot_ms == round((timing.generation_ms - timing.ttft_ms) / 39, 2)
    # 추론 토큰 수를 알려 주지 않으면 출력 토큰에 섞였는지 알 수 없다.
    unknown = await measure(chunks, usage(40))
    assert unknown.tpot_ms is None
    counted = await measure(chunks, usage(40, reasoning_tokens=5))
    assert counted.tpot_ms is None


@pytest.mark.asyncio
async def test_chunks_with_many_tokens_use_the_reported_count():
    chunks = [(0.0, "가나다라", None), (0.1, "마바사아", None)]
    timing = await measure(chunks, usage(51))
    assert timing.content_chunk_count == 2
    assert near(timing.chunk_gap_median_ms, 100)
    assert timing.tpot_ms == round((timing.generation_ms - timing.ttft_ms) / 50, 2)


@pytest.mark.asyncio
async def test_without_usage_only_tpot_is_null():
    timing = await measure([(0.01, "가", None), (0.02, "나", None)], None)
    assert timing.tpot_ms is None
    assert timing.content_chunk_count == 2
    assert timing.chunk_gap_median_ms is not None


@pytest.mark.asyncio
async def test_single_chunk_has_no_gap_and_no_tpot():
    timing = await measure([(0.02, "가나다", None)], usage(30), tail=0.03)
    assert timing.content_chunk_count == 1
    assert timing.chunk_gap_median_ms is None
    assert timing.chunk_gap_p95_ms is None and timing.chunk_gap_max_ms is None
    # 조각 뒤의 30ms는 출력이 없는 시간이다.
    assert timing.tpot_ms is None


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [0, 1])
async def test_one_token_or_less_has_no_tpot(tokens):
    timing = await measure([(0.0, "가", None), (0.02, "나", None)], usage(tokens))
    assert timing.tpot_ms is None


def test_reasoning_field_names_and_objects():
    def chunk(**delta):
        return {"choices": [{"delta": delta}]}

    assert has_reasoning(chunk(reasoning="x"))
    assert has_reasoning(chunk(reasoning_content="x"))
    assert has_reasoning(chunk(reasoning_details=[{"type": "reasoning.encrypted"}]))
    assert not has_reasoning(chunk(reasoning=None, reasoning_details=[], content="x"))
    assert not has_reasoning({"choices": []}) and not has_reasoning(None)
    delta = SimpleNamespace(content="", reasoning="x")
    assert has_reasoning(SimpleNamespace(choices=[SimpleNamespace(delta=delta)]))


@pytest.mark.asyncio
async def test_reused_timer_does_not_keep_the_previous_call():
    chunks = [(0.0, "", "생각"), (0.0, "가", None), (0.01, "나", None)]
    inner = ChunkLLM(chunks, usage(5))
    timed = TimedLLM(inner)
    await timed.acomplete("p")
    inner.chunks = [(0.0, "가", None)]
    await timed.acomplete("p")
    timing = timed.last_timing
    assert timing.first_reasoning_ms is None and timing.chunk_gap_max_ms is None


@pytest.mark.asyncio
async def test_rows_have_the_numbers_but_no_chunk_data(tmp_path):
    answer = "GDP는 한 나라 안에서 생산된 최종 재화와 서비스의 가치예요. [출처: 1]"
    chunks = [
        (0.0, "", "추론원문표식"), (0.0, answer[:20], None), (0.02, answer[20:], None),
    ]
    output = tmp_path / "r.jsonl"
    await ModelComparisonRunner(
        settings=Settings(_env_file=None),
        model_specs=MODEL_SPECS[:1],
        llm_builder=lambda spec, settings: ChunkLLM(chunks, usage(20)),
    ).run([comparison_case()], str(output), execute=True)
    text = output.read_text("utf-8")
    row = json.loads(text)
    assert set(STREAM_FIELDS) <= row.keys()
    assert row["content_chunk_count"] == 2 and row["first_reasoning_ms"] is not None
    assert all(not isinstance(row[name], (list, dict)) for name in STREAM_FIELDS)
    assert "추론원문표식" not in text
