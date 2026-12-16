"""P5: 보고서가 조건을 섞지 않고, 뺀 행을 세고, 원문을 싣지 않는지 검사한다."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from app.model_comparison.latency_report import (
    Judgement,
    as_dict,
    build_sections,
    combo_label,
    render_markdown,
)
from scripts import report_latency_experiment as script
from tests.test_latency_experiment import lab, server  # 계획 파일을 만드는 fixture

__all__ = ["lab", "server"]
A, B = "vendor/fast", "vendor/slow"


def rows(
    model, scale, *, routing="PINNED", seed=0, blocks=3, cases=6, repeats=3, **common
):
    rng = np.random.default_rng(seed)
    found = []
    for block in range(blocks):
        for repeat in range(repeats):
            for case in range(cases):
                value = round(scale * math.exp(rng.normal(0, 0.2)))
                pinned = routing == "PINNED"
                found.append({
                    "case_id": f"사례표식{case}", "model_id": model, "status": "ok",
                    "mode": "experiment", "prompt_version": "v",
                    "answer": "답변원문표식", "grounding_status": "GROUNDED",
                    "output_truncated": False, "usage": {"output_tokens": 100},
                    "generation_ms": value, "ttft_ms": 400, "latency_ms": value,
                    "tpot_ms": 9.5,
                    "conditions": {
                        "requested_model_id": model, "route": "openrouter",
                        "routing_mode": routing, "run_location": "box",
                        "cache_mode": "RECORD", "streamed": True, "retry_count": 0,
                        "repetition": block * repeats + repeat + 1,
                        "time_block": f"b{block}", "timeout_ms": 20000,
                        "first_attempt_outcome": "ok",
                        "first_call_for_model": False,
                        "requested_provider": "p" if pinned else None,
                        "requested_provider_name": "P" if pinned else None,
                        "response_provider": "P", "cached_input_tokens": 0,
                        **common,
                    },
                })
    return found


def build(found, *, difference=100, pairs=20, plans=None):
    sections, _ = build_sections(
        found, plans or {}, unplanned=Judgement("generation_ms", difference),
        min_pairs=pairs, resamples=2000,
    )
    return sections


def render(sections, **kwargs):
    options = {"baseline": None, "min_pairs": 20, "resamples": 2000, "seed": 0}
    return render_markdown(sections, **{**options, **kwargs})


def test_pinned_result_answers_the_first_question_only():
    (section,) = build(rows(A, 1500) + rows(B, 3000, seed=1))
    assert section.ranks == {(A, "p"): 1, (B, "p"): 2}
    text = render([section], baseline=B)
    assert f"`{A} @ p`이(가) `{B} @ p`보다 빠름" in text
    assert text.index("## 답") < text.index("## 판정 방법") < text.index("## 한계")
    for question in ("Q2", "Q3", "Q4"):
        assert f"**{question}." in text
    assert text.count("판단할 수 없음.") == 3
    assert f"기준선 `{B}`의 속도 판정: 느림 1쌍" in text
    assert "예비, 비Gold" in text and "처리량은 재지" in text


def test_pinned_and_auto_are_separate_and_compared_only_by_verdict():
    found = rows(A, 1500) + rows(B, 3000, seed=1)
    found += rows(A, 1500, routing="AUTO", seed=2)
    auto = rows(B, 3000, routing="AUTO", seed=3)
    for line in auto[:18]:
        line["conditions"]["response_provider"] = "Other"
    sections = build(found + auto)
    assert [s.routing_mode for s in sections] == ["PINNED", "AUTO"]
    facts = sections[1].combos[(B, None)]
    assert facts["n"] == 54
    assert facts["provider_change_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert facts["providers"] == {"P": 36, "Other": 18}
    assert sections[0].combos[(B, "p")]["provider_change_rate"] is None
    assert "1쌍 중 1쌍에서 판정이 같다" in render(sections)


def test_excluded_rows_are_counted_by_reason():
    found = rows(A, 1500) + rows(B, 1500, seed=1)
    extra = rows(A, 1500, blocks=1, repeats=1, cases=6, seed=2)
    extra[0]["conditions"]["first_call_for_model"] = True
    extra[1]["conditions"]["retry_count"] = 1
    extra[2]["conditions"]["response_provider"] = "Q"
    extra[3]["status"] = "no_evidence"
    extra[4].update(status="error", generation_ms=None)
    extra[5]["conditions"]["requested_provider"] = "missing"
    extra[5]["status"] = "excluded_condition_not_met"
    (section,) = build(found + extra)
    assert dict(section.excluded) == {
        "first_call": 1, "retried": 1, "provider_different": 1, "no_evidence": 1,
        "error": 1, "condition_not_met": 1,
    }
    facts = section.combos[(A, "p")]
    assert facts["n"] == 54 and facts["calls"] == 57
    assert facts["error_rate"] == facts["retry_rate"] == round(1 / 57, 4)
    unmet = [c for c in section.comparisons if (A, "missing") in (c.first, c.second)]
    assert {c.reason for c in unmet} == {"조건 불충족"}
    assert section.ranks[(A, "missing")] is None
    assert section.ranks[(A, "p")] == section.ranks[(B, "p")] == 1


def test_timeouts_stay_in_the_distribution():
    found = rows(A, 1500)
    for line in found[:5]:
        line.update(status="error", generation_ms=None, ttft_ms=None)
        line["conditions"].update(
            first_attempt_outcome="timeout", retry_count=1, response_provider=None,
        )
    (section,) = build(found + rows(B, 1500, seed=1))
    facts = section.combos[(A, "p")]
    assert facts["n"] == 54 and facts["timeout_samples"] == 5
    assert facts["timeout_rate"] == round(5 / 54, 4) and facts["error_rate"] == 0
    assert "20,000 이상" in render([section])


def test_different_conditions_make_different_sections():
    found = rows(A, 1500)
    for change in ({"run_location": "other"}, {"cache_mode": "AVOID"}):
        found += rows(A, 1500, **change)
    assert len(build(found)) == 3


def test_planned_rows_use_the_thresholds_of_their_plan(lab):
    from app.model_comparison.experiment import load_plan

    plan, sha256 = load_plan(lab.path)
    found = rows(A, 1500, plan_sha256=sha256)
    with pytest.raises(ValueError, match="give the plan file"):
        build(found)
    (section,) = build(found, difference=1, plans={sha256: plan})
    assert section.judgement == Judgement("generation_ms", 100)


def test_threshold_is_required_for_unplanned_rows():
    with pytest.raises(ValueError, match="smallest meaningful difference"):
        build_sections(rows(A, 1500), {}, min_pairs=20, resamples=2000)


def test_command_writes_aggregates_and_charts_without_text(tmp_path, capsys):
    results, folder = tmp_path / "r.jsonl", tmp_path / "out"
    few = rows("vendor/few", 1500, blocks=1, cases=6, repeats=3)
    found = rows(A, 1500) + rows(B, 3000, seed=1) + few + [{"mode": "mock"}]
    results.write_text("".join(json.dumps(r) + "\n" for r in found), "utf-8")
    command = [str(results), "--min-pairs", "20", "--output-dir", str(folder)]
    with pytest.raises(SystemExit, match="smallest meaningful difference"):
        script.main(command)
    script.main([*command, "--min-difference-ms", "100", "--resamples", "2000"])
    names = {path.name for path in folder.iterdir()}
    charts = {f"1_pinned_{n}.png" for n in
              ("distribution", "percentiles", "time_blocks", "composition")}
    assert names == {"report.md", "report.json"} | charts
    text = (folder / "report.md").read_text("utf-8")
    data = (folder / "report.json").read_text("utf-8")
    assert all(name in text for name in charts)
    assert "표본 부족" in text and "모의 실행 1건은 뺐다" in text
    for secret in ("답변원문표식", "사례표식"):
        assert secret not in text + data + capsys.readouterr().out
    parsed = json.loads(data)
    assert parsed["gold"] is False and len(parsed["sections"]) == 1


def test_combinations_with_few_samples_are_not_drawn():
    from app.model_comparison.latency_charts import drawable

    few = rows("vendor/few", 1500, blocks=1, cases=6, repeats=3)
    (section,) = build(rows(A, 1500) + few)
    assert [combo_label(c) for c in drawable(section)] == [f"{A} @ p"]


def test_same_input_gives_the_same_report():
    found = rows(A, 1500) + rows(B, 1600, seed=1)
    assert as_dict(build(found), None) == as_dict(build(list(found)), None)
