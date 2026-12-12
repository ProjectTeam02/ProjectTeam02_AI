# 파일 역할: 모델 비교 실행에서 답변 생성 호출의 첫 토큰 시간과 출력 속도를 잰다.
"""Generation timing for the model comparison runner (evaluation only).

``TimedLLM`` wraps the LLM adapter used by the comparison runner. When the
adapter can stream, the call is received as a stream so the time to the first
output chunk can be measured; the returned object still exposes ``text`` and
``raw`` like a regular completion so ``AnswerGenerator`` behaves the same.
The production path never uses this wrapper.

Values that cannot be measured stay ``None``. Output tokens are taken only from
provider usage; they are never estimated from the text.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

# OpenAI-compatible APIs send usage on the final stream chunk only when asked.
_STREAM_USAGE_KWARGS = {"stream_options": {"include_usage": True}}


@dataclass(slots=True)
class GenerationTiming:
    ttft_ms: int | None = None
    generation_ms: int | None = None
    output_tokens_per_second: float | None = None
    # Call conditions. None means the call did not happen or the value was not
    # returned by the provider; nothing here is inferred.
    streamed: bool | None = None
    response_model: str | None = None
    response_provider: str | None = None


@dataclass(slots=True)
class _StreamedResponse:
    text: str
    raw: Any = None


def _ms(seconds: float) -> int:
    return max(0, round(seconds * 1000))


def _usage_of(raw: Any) -> Any:
    usage = getattr(raw, "usage", None)
    if usage is None and isinstance(raw, dict):
        usage = raw.get("usage")
    return usage


def _text_field(raw: Any, key: str) -> str | None:
    """A string field of a provider response (dict or SDK object), else None."""
    if raw is None:
        return None
    value = raw.get(key) if isinstance(raw, dict) else getattr(raw, key, None)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def response_route(raw: Any) -> tuple[str | None, str | None]:
    """Model and provider names the response itself reports (OpenRouter adds
    ``provider``). Missing values stay None."""
    return _text_field(raw, "model"), _text_field(raw, "provider")


def output_tokens(usage: Any) -> int | None:
    """Completion/output token count reported by the provider, if any."""
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    if not isinstance(usage, dict):
        return None
    for key in ("completion_tokens", "output_tokens"):
        value = usage.get(key)
        if isinstance(value, int) and value >= 0:
            return value
    return None


def tokens_per_second(
    tokens: int | None, ttft_ms: int | None, generation_ms: int | None
) -> float | None:
    """Output tokens divided by the time after the first chunk."""
    if tokens is None or ttft_ms is None or generation_ms is None:
        return None
    streaming_ms = generation_ms - ttft_ms
    if streaming_ms <= 0:
        return None
    return round(tokens / (streaming_ms / 1000), 2)


class TimedLLM:
    """Measure TTFT and generation time around ``acomplete`` for one call."""

    def __init__(self, inner: Any):
        self.inner = inner
        self.model_id = getattr(inner, "model_id", "unknown")
        self.last_timing = GenerationTiming()

    def reset(self) -> None:
        self.last_timing = GenerationTiming()

    @property
    def last_model_id(self) -> str:
        return getattr(self.inner, "last_model_id", self.model_id)

    async def acomplete(self, prompt: str):
        self.reset()
        started = time.perf_counter()
        stream = getattr(self.inner, "astream_complete", None)
        if stream is None:
            response = await self.inner.acomplete(prompt)
            model, provider = response_route(getattr(response, "raw", None))
            self.last_timing = GenerationTiming(
                generation_ms=_ms(time.perf_counter() - started),
                streamed=False,
                response_model=model,
                response_provider=provider,
            )
            return response

        first_chunk_at: float | None = None
        text = ""
        usage_raw: Any = None
        response_model: str | None = None
        response_provider: str | None = None
        kwargs = _STREAM_USAGE_KWARGS if _accepts_api_kwargs(self.inner) else {}
        async for chunk in await stream(prompt, **kwargs):
            delta = getattr(chunk, "delta", None) or ""
            if delta and first_chunk_at is None:
                first_chunk_at = time.perf_counter()
            # LlamaIndex chunks carry the cumulative text; fall back to deltas.
            cumulative = getattr(chunk, "text", None)
            text = cumulative if isinstance(cumulative, str) else text + delta
            raw = getattr(chunk, "raw", None)
            model, provider = response_route(raw)
            response_model = response_model or model
            response_provider = response_provider or provider
            if _usage_of(raw) is not None:
                usage_raw = raw
        finished = time.perf_counter()

        ttft_ms = _ms(first_chunk_at - started) if first_chunk_at else None
        generation_ms = _ms(finished - started)
        self.last_timing = GenerationTiming(
            ttft_ms=ttft_ms,
            generation_ms=generation_ms,
            output_tokens_per_second=tokens_per_second(
                output_tokens(_usage_of(usage_raw)), ttft_ms, generation_ms
            ),
            streamed=True,
            response_model=response_model,
            response_provider=response_provider,
        )
        return _StreamedResponse(text=text, raw=usage_raw)


def _accepts_api_kwargs(llm: Any) -> bool:
    # Only real LlamaIndex OpenAI-compatible adapters forward extra API kwargs.
    return hasattr(llm, "_get_model_kwargs")


def find_timed(llm: Any) -> TimedLLM | None:
    """Return the TimedLLM inside a chain of ``.inner`` wrappers, if any."""
    current = llm
    for _ in range(5):
        if isinstance(current, TimedLLM):
            return current
        current = getattr(current, "inner", None)
        if current is None:
            return None
    return None
