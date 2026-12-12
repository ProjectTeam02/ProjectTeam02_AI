from __future__ import annotations

import json
from typing import Any, Protocol

import httpx

from app.core.config import Settings


class JsonLLM(Protocol):
    async def complete_json(
        self, *, system_prompt: str, user_payload: dict[str, Any]
    ) -> dict[str, Any] | str: ...


class LLMConfigurationError(RuntimeError):
    pass


class LLMRequestError(RuntimeError):
    pass


class OpenAICompatibleJsonLLM:
    """OpenRouter/OpenAI-compatible chat completion client.

    It asks the provider for a JSON object but still returns the raw parsed
    object to the application, which performs the authoritative schema checks.

    ``last_usage`` holds the token counts the provider reported for the last
    call (``None`` when the response had no usage). Nothing is estimated.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        configured_url = settings.llm_base_url
        if configured_url is None:
            configured_url = (
                "https://openrouter.ai/api/v1"
                if settings.llm_provider == "openrouter"
                else "https://api.openai.com/v1"
            )
        self.base_url = configured_url.rstrip("/")
        self.last_usage: dict[str, int | None] | None = None

    async def complete_json(
        self, *, system_prompt: str, user_payload: dict[str, Any]
    ) -> dict[str, Any] | str:
        self.last_usage = None
        if self.settings.llm_provider == "openrouter":
            api_key = self.settings.openrouter_api_key
        elif self.settings.llm_provider == "openai":
            api_key = self.settings.openai_api_key
        else:
            api_key = None
        if not api_key:
            raise LLMConfigurationError("LLM credentials are not configured")

        payload = {
            "model": self.settings.llm_model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        user_payload, ensure_ascii=False, separators=(",", ":")
                    ),
                },
            ],
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {api_key}"}
        if self.settings.llm_provider.casefold() == "openrouter":
            headers["HTTP-Referer"] = (
                "https://github.com/ProjectTeam02/ProjectTeam02_AI"
            )
            headers["X-Title"] = "Leren question generation"

        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.settings.llm_timeout_seconds,
            ) as client:
                response = await client.post(
                    "/chat/completions", json=payload, headers=headers
                )
                response.raise_for_status()
                body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMRequestError("LLM request failed") from exc

        self.last_usage = provider_usage(body)
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMRequestError("LLM response did not contain content") from exc
        if isinstance(content, dict):
            return content
        if not isinstance(content, str):
            raise LLMRequestError("LLM content was not JSON text")
        return content


def provider_usage(body: Any) -> dict[str, int | None] | None:
    """Input/output token counts from an OpenAI-compatible response body."""
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return None

    def count(*keys: str) -> int | None:
        for key in keys:
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
        return None

    result = {
        "input_tokens": count("prompt_tokens", "input_tokens"),
        "output_tokens": count("completion_tokens", "output_tokens"),
    }
    return result if any(value is not None for value in result.values()) else None
