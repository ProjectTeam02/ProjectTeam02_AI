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
    generation_id: str | None = None
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None
    finish_reason: str | None = None

    def observe(self, raw: Any) -> None:
        """Keep what a response or stream chunk reports about itself."""
        model, provider = response_route(raw)
        self.response_model = self.response_model or model
        self.response_provider = self.response_provider or provider
        self.generation_id = self.generation_id or _text_field(raw, "id")
        self.finish_reason = _finish_reason(raw) or self.finish_reason
        usage = _usage_of(raw)
        if usage is not None:
            self.cached_input_tokens = _prompt_detail(usage, "cached_tokens")
            self.cache_write_tokens = _prompt_detail(usage, "cache_write_tokens")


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


def _finish_reason(raw: Any) -> str | None:
    choices = (
        raw.get("choices") if isinstance(raw, dict) else getattr(raw, "choices", None)
    )
    return _text_field(choices[0], "finish_reason") if choices else None


def _prompt_detail(usage: Any, key: str) -> int | None:
    """A count in ``prompt_tokens_details``; None when it is not reported."""
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    value = details.get(key) if isinstance(details, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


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
            self.last_timing = GenerationTiming(
                generation_ms=_ms(time.perf_counter() - started), streamed=False
            )
            self.last_timing.observe(getattr(response, "raw", None))
            return response

        # Filled in while chunks arrive, so a call cut off by a timeout keeps what
        # was observed up to then.
        timing = self.last_timing = GenerationTiming(streamed=True)
        text = ""
        usage_raw: Any = None
        kwargs = _STREAM_USAGE_KWARGS if _accepts_api_kwargs(self.inner) else {}
        async for chunk in await stream(prompt, **kwargs):
            delta = getattr(chunk, "delta", None) or ""
            if delta and timing.ttft_ms is None:
                timing.ttft_ms = _ms(time.perf_counter() - started)
            # LlamaIndex chunks carry the cumulative text; fall back to deltas.
            cumulative = getattr(chunk, "text", None)
            text = cumulative if isinstance(cumulative, str) else text + delta
            raw = getattr(chunk, "raw", None)
            timing.observe(raw)
            if _usage_of(raw) is not None:
                usage_raw = raw
        timing.generation_ms = _ms(time.perf_counter() - started)
        timing.output_tokens_per_second = tokens_per_second(
            output_tokens(_usage_of(usage_raw)), timing.ttft_ms, timing.generation_ms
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
