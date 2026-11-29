"""`.env.example` documents every Settings field with its config.py default."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.core.config import Settings

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"
KEY = re.compile(r"^#?\s*([A-Z][A-Z0-9_]*)=")


def _documented_keys() -> list[str]:
    return [
        match.group(1)
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if (match := KEY.match(line))
    ]


def test_every_settings_field_is_documented_once():
    keys = _documented_keys()
    assert len(keys) == len(set(keys)), "duplicate keys in .env.example"
    assert sorted(keys) == sorted(name.upper() for name in Settings.model_fields)


def test_loading_env_example_reproduces_config_defaults(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    assert Settings(_env_file=ENV_EXAMPLE).model_dump() == Settings(
        _env_file=None
    ).model_dump()


@pytest.mark.parametrize(
    "secret", ["OPENROUTER_API_KEY", "OPENAI_API_KEY", "INTERNAL_API_TOKEN"]
)
def test_no_secret_value_is_committed(secret):
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{secret}="):
            pytest.fail(f"{secret} must stay commented out without a value")
