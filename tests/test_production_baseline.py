"""G2 준비: 운영 튜터 모델을 Settings에서 읽어 비교 기준선으로 넣는다.

외부 호출 없음.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.core.config import Settings
from app.evaluation.model_selection import analyze_model_selection
from app.model_comparison.catalog import (
    MODEL_SPECS,
    PRODUCTION_BASELINE_ROLE,
    production_baseline_spec,
    with_production_baseline,
)
from app.model_comparison.openrouter_catalog import OpenRouterModelMetadata
from app.model_comparison.runner import ModelComparisonRunner, _estimate_cost
from tests.test_model_comparison import comparison_case

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "vendor/baseline-model"


def _settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_baseline_reads_tutor_model_from_settings():
    spec = production_baseline_spec(_settings(tutor_llm_model=BASELINE))
    assert spec.model_id == BASELINE
    assert spec.comparison_role == PRODUCTION_BASELINE_ROLE
    assert spec.input_price_per_million is None
    assert spec.output_price_per_million is None


def test_baseline_falls_back_to_llm_model():
    settings = _settings(llm_model=BASELINE)
    assert production_baseline_spec(settings).model_id == BASELINE


def test_baseline_refuses_non_openrouter_tutor_provider():
    with pytest.raises(ValueError, match="openrouter"):
        production_baseline_spec(
            _settings(tutor_llm_provider="openai", tutor_llm_model=BASELINE)
        )


def test_baseline_goes_first_and_is_not_duplicated():
    specs = with_production_baseline(MODEL_SPECS, _settings(tutor_llm_model=BASELINE))
    assert [spec.model_id for spec in specs] == [BASELINE] + [
        spec.model_id for spec in MODEL_SPECS
    ]
    candidate = MODEL_SPECS[2].model_id
    same = with_production_baseline(
        MODEL_SPECS, _settings(tutor_llm_model=candidate)
    )
    assert same == MODEL_SPECS


def test_baseline_cost_is_null_without_catalog_prices():
    spec = production_baseline_spec(_settings(tutor_llm_model=BASELINE))
    usage = {"input_tokens": 1000, "output_tokens": 200}
    assert _estimate_cost(spec, usage) is None
    metadata = OpenRouterModelMetadata(
        model_id=BASELINE,
        name=None,
        available=True,
        reason=None,
        context_window=128_000,
        input_price_per_million=0.15,
        output_price_per_million=0.60,
        supported_parameters=(),
        structured_output_supported=False,
        endpoints=(),
        providers=(),
        fetched_at="2026-12-02T00:00:00Z",
    )
    # 실행 시 OpenRouter 카탈로그가 준 단가가 있을 때만 계산한다.
    assert _estimate_cost(spec, usage, metadata) == pytest.approx(0.00027)


@pytest.mark.asyncio
async def test_baseline_rows_do_not_change_selection_gates(tmp_path: Path):
    specs = with_production_baseline(
        MODEL_SPECS[:1], _settings(tutor_llm_model=BASELINE)
    )
    runner = ModelComparisonRunner(settings=_settings(), model_specs=specs)
    results = await runner.run([comparison_case()], str(tmp_path / "r.jsonl"))
    rows = [result.as_dict() for result in results]
    assert {row["model_id"] for row in rows} == {BASELINE, MODEL_SPECS[0].model_id}

    record = analyze_model_selection(
        comparison_rows=rows,
        quality_rows=[],
        dataset_rows=[],
        human_review_rows=[],
        context_rows=[],
    )
    assert BASELINE not in record["models"]
    assert set(record["models"]) == {spec.model_id for spec in MODEL_SPECS}


def test_script_flag_adds_baseline_in_offline_mode(tmp_path: Path):
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps(
            {
                "case_id": "B-001",
                "question": "GDP가 뭐야?",
                "history": [],
                "corpus": [
                    {
                        "document_id": "DOC-1",
                        "chunk_id": "DOC-1:1",
                        "content": (
                            "GDP는 한 나라 안에서 생산된 최종 재화와 서비스의 가치다."
                        ),
                        "source": "approved-test",
                    }
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "results.jsonl"
    env = {
        **os.environ,
        "TUTOR_LLM_PROVIDER": "openrouter",
        "TUTOR_LLM_MODEL": BASELINE,
    }
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/compare_tutor_models.py",
            str(cases),
            "--output",
            str(output),
            "--model",
            MODEL_SPECS[0].model_id,
            "--include-production-baseline",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"production baseline model (from Settings): {BASELINE}" in completed.stdout
    lines = output.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert [row["model_id"] for row in rows] == [BASELINE, MODEL_SPECS[0].model_id]
    assert {row["mode"] for row in rows} == {"mock"}
