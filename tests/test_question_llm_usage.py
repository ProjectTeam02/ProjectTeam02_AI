"""문제 생성·검증 LLM 어댑터가 provider usage를 기록하는지 (네트워크 없음)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.core.config import Settings
from app.question_generation import llm as llm_module
from app.question_generation.llm import (
    LLMRequestError,
    OpenAICompatibleJsonLLM,
    provider_usage,
)

_REAL_CLIENT = httpx.AsyncClient


def _adapter(monkeypatch, body: dict | None, status: int = 200):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body)

    def client(**kwargs):
        return _REAL_CLIENT(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(llm_module.httpx, "AsyncClient", client)
    settings = Settings(
        _env_file=None, llm_provider="openrouter", openrouter_api_key="test-key"
    )
    return OpenAICompatibleJsonLLM(settings)


def _body(usage):
    body = {"choices": [{"message": {"content": json.dumps({"ok": True})}}]}
    if usage is not None:
        body["usage"] = usage
    return body


def test_usage_is_recorded_from_response(monkeypatch):
    adapter = _adapter(
        monkeypatch, _body({"prompt_tokens": 120, "completion_tokens": 30})
    )
    asyncio.run(adapter.complete_json(system_prompt="s", user_payload={}))
    assert adapter.last_usage == {"input_tokens": 120, "output_tokens": 30}


def test_missing_usage_stays_none(monkeypatch):
    adapter = _adapter(monkeypatch, _body(None))
    asyncio.run(adapter.complete_json(system_prompt="s", user_payload={}))
    assert adapter.last_usage is None


def test_usage_is_reset_when_a_later_call_fails(monkeypatch):
    adapter = _adapter(
        monkeypatch, _body({"prompt_tokens": 1, "completion_tokens": 1})
    )
    asyncio.run(adapter.complete_json(system_prompt="s", user_payload={}))
    failing = _adapter(monkeypatch, {"error": "x"}, status=500)
    failing.last_usage = adapter.last_usage
    with pytest.raises(LLMRequestError):
        asyncio.run(failing.complete_json(system_prompt="s", user_payload={}))
    assert failing.last_usage is None


def test_provider_usage_ignores_invalid_values():
    assert provider_usage({"usage": {"prompt_tokens": -1}}) is None
    assert provider_usage({"usage": {"prompt_tokens": True}}) is None
    assert provider_usage({"usage": "x"}) is None
    assert provider_usage({"usage": {"input_tokens": 5}}) == {
        "input_tokens": 5,
        "output_tokens": None,
    }
