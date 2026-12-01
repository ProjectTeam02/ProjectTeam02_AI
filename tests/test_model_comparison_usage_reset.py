"""비교 실행기: 근거 없는 사례에 앞 사례의 usage가 남지 않아야 한다.

외부 호출 없음.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.model_comparison.catalog import MODEL_SPECS
from app.model_comparison.contracts import ComparisonCase
from app.model_comparison.runner import ModelComparisonRunner
from tests.test_model_comparison import comparison_case

USAGE = {"prompt_tokens": 2000, "completion_tokens": 150, "total_tokens": 2150}


class FakeLLM:
    model_id = "fake/usage"

    def __init__(self):
        self.calls = 0

    async def acomplete(self, prompt: str):
        self.calls += 1
        return SimpleNamespace(
            text="GDP는 최종 재화와 서비스의 가치예요.\n[출처: DOC-1/DOC-1:1]",
            raw={"usage": USAGE},
        )


def no_evidence_case() -> ComparisonCase:
    return ComparisonCase(case_id="TEST-EMPTY", question="환율이 뭐야?", corpus=[])


@pytest.mark.asyncio
async def test_no_evidence_row_does_not_inherit_previous_usage(tmp_path: Path):
    llm = FakeLLM()
    output = tmp_path / "results.jsonl"
    runner = ModelComparisonRunner(
        settings=Settings(_env_file=None),
        model_specs=MODEL_SPECS[:1],
        llm_builder=lambda spec, settings: llm,
    )
    await runner.run(
        [comparison_case(), no_evidence_case()], str(output), execute=True
    )
    first, second = [
        json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
    ]

    assert llm.calls == 1
    assert first["usage"]["input_tokens"] == 2000
    assert first["estimated_cost_usd"] is not None

    assert second["status"] == "no_evidence"
    assert second["usage"]["input_tokens"] is None
    assert second["usage"]["output_tokens"] is None
    assert second["estimated_cost_usd"] is None
