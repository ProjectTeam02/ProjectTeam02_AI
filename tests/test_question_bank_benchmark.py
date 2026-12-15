"""B3: 문제은행 문항 풀이 비교. 합성 문항과 모의 모델만 쓰고 외부 호출이 없다."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.evaluation import question_bank_benchmark as bench
from app.evaluation import qv_review as qr
from app.model_comparison.catalog import MODEL_SPECS
from app.model_comparison.openrouter_catalog import OpenRouterModelMetadata
from app.model_comparison.runner import ComparisonBudget
from app.question_generation import prompts
from scripts import benchmark_question_bank as cli
from tests.test_qv_review import EVIDENCE, ITEMS, approve_values, write_jsonl

SPECS = MODEL_SPECS[:2]
GOOD, BAD = SPECS[0].model_id, SPECS[1].model_id
USAGE = {"prompt_tokens": 100, "completion_tokens": 10}
ANSWER_TEXT = {item["question"]: item["choices"][item["correctAnswerIndex"]]
               for item in ITEMS}


@pytest.fixture()
def files(tmp_path: Path):
    return (
        write_jsonl(tmp_path / "items.jsonl", ITEMS),
        write_jsonl(tmp_path / "evidence.jsonl", EVIDENCE),
    )


@pytest.fixture()
def loaded(files):
    return qr.load_sample_items(files[0]), qr.load_evidence(files[1])


def review(rows, *, answer=None):
    """두 검수자와 조정 기록을 만든다 (테스트 전용)."""
    events = []
    for row in rows:
        values = approve_values(row)
        if answer is not None:
            values["correctAnswerIndex"] = answer
        for name in ("reviewer-a", "reviewer-b"):
            events.append(qr.create_review_event(row, name, values))
        events.append(
            qr.create_adjudication_event(
                row, "adjudicator", {**values, "notes": "합성"}, events
            )
        )
    return events


def original_rows(samples, evidence):
    rows, _ = qr.build_queue(
        samples, evidence, source_file_sha256="test", mutation_types=[]
    )
    return rows


def prompt_payload(prompt: str) -> dict:
    return json.loads(prompt.split("입력 JSON:\n", 1)[1])


class Solver:
    """입력만 보고 푸는 모의 모델. ``right``이면 정답 보기의 번호를 고른다."""

    def __init__(self, right=True, usage=USAGE, reply=None, fail_times=0):
        self.right = right
        self.usage = usage
        self.reply = reply
        self.fail_times = fail_times
        self.prompts: list[str] = []

    async def acomplete(self, prompt: str):
        self.prompts.append(prompt)
        if len(self.prompts) <= self.fail_times:
            raise RuntimeError("synthetic provider failure")
        payload = prompt_payload(prompt)
        target = ANSWER_TEXT[payload["question"]]
        number = next(
            choice["number"]
            for choice in payload["choices"]
            if (choice["text"] == target) == self.right
        )
        text = self.reply or json.dumps({"answerNumber": number})
        return SimpleNamespace(text=text, raw={"usage": self.usage})


def metadata(model_id, input_price=1.0, output_price=2.0):
    return OpenRouterModelMetadata(
        model_id=model_id, name=None, available=True, reason=None,
        context_window=None, input_price_per_million=input_price,
        output_price_per_million=output_price, supported_parameters=(),
        structured_output_supported=False, endpoints=(), providers=(),
        fetched_at="2026-12-15T00:00:00+00:00",
    )


def collect(items, output: Path, solvers, *, budget=None, repeat=1, prices=None):
    runner = bench.QuestionBankRunner(
        settings=Settings(_env_file=None),
        model_specs=SPECS,
        llm_builder=lambda spec, settings, supported=None: solvers[spec.model_id],
        model_metadata=prices or {s.model_id: metadata(s.model_id) for s in SPECS},
        budget=budget or ComparisonBudget(),
    )
    cases = bench.build_cases(items)
    asyncio.run(
        runner.run(
            cases, str(output), execute=True, run_label=bench.MODE_LIVE,
            repetitions=repeat, run_location="test-box",
        )
    )
    return bench.read_result_rows(output, cases, bench.MODE_LIVE)


def evaluate(items, rows, *, repeat=1, ceiling=1.0):
    return bench.evaluate(
        items, rows, [GOOD, BAD], repetitions=repeat,
        ceiling_accuracy=ceiling, min_latency_samples=1,
    )


# --- 모델 입력 ------------------------------------------------------------------


def test_answer_and_explanation_never_reach_the_model(loaded):
    samples, evidence = loaded
    items = bench.build_items(samples, evidence)
    for sample, item in zip(samples, items, strict=True):
        closed = bench.build_prompt(item, bench.NO_EVIDENCE)
        opened = bench.build_prompt(item, bench.WITH_EVIDENCE)
        source = evidence[sample.question["sourceIds"][0]].content
        for prompt in (closed, opened):
            assert sample.question["explanation"] not in prompt
            assert "correctAnswerIndex" not in prompt
            assert sample.item_id not in prompt
        assert set(prompt_payload(closed)) == {"question", "choices"}
        assert set(prompt_payload(opened)) == {"question", "choices", "evidence"}
        assert source in opened and source not in closed
    # 정답 번호만 다른 문항은 모델 입력이 같다.
    other = bench.BenchmarkItem(
        items[0].item_id, items[0].question, items[0].choices, items[0].evidence,
        answer_index=3, reviewed=False,
    )
    assert bench.build_prompt(other, bench.NO_EVIDENCE) == bench.build_prompt(
        items[0], bench.NO_EVIDENCE
    )


def test_choice_order_is_fixed_per_item_and_maps_back():
    orders = {bench.choice_order(f"item-{n}") for n in range(50)}
    assert len(orders) > 10
    assert all(sorted(order) == [0, 1, 2, 3] for order in orders)
    assert bench.choice_order("item-1") == bench.choice_order("item-1")
    order = (2, 0, 3, 1)
    chosen = [
        bench.parse_choice(json.dumps({"answerNumber": number}), order)
        for number in range(1, 5)
    ]
    assert chosen == [2, 0, 3, 1]


@pytest.mark.parametrize(
    "text",
    ["", "2번입니다", "[]", "{}", '{"answerNumber": 0}', '{"answerNumber": 5}',
     '{"answerNumber": true}', '{"answerNumber": 1.5}', '{"answerNumber": null}'],
)
def test_unreadable_answers_are_not_guessed(text):
    assert bench.parse_choice(text, (0, 1, 2, 3)) is None


def test_fenced_json_and_numeric_text_are_readable():
    order = (0, 1, 2, 3)
    assert bench.parse_choice('```json\n{"answerNumber": 2}\n```', order) == 1
    assert bench.parse_choice('{"answerNumber": "3"}', order) == 2


def test_prompt_is_versioned_and_service_prompts_are_unchanged():
    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    # 문구를 바꾸면 버전도 올리고 이 값을 고친다.
    solving = digest(prompts.QUESTION_SOLVING_SYSTEM_PROMPT)
    generation = digest(prompts.QUESTION_GENERATION_SYSTEM_PROMPT)
    validation = digest(prompts.QUESTION_VALIDATION_SYSTEM_PROMPT)
    assert (prompts.QS_PROMPT_VERSION, solving) == ("qs-v1", "e0d1879278062d51")
    assert (prompts.QG_PROMPT_VERSION, generation) == ("qg-v1", "194739165ba4e085")
    assert (prompts.QV_PROMPT_VERSION, validation) == ("qv-v1", "10ece728a50db0a8")


# --- 골든셋 조건 ----------------------------------------------------------------


def test_only_adjudicated_unchanged_items_are_reviewed(loaded):
    samples, evidence = loaded
    rows = original_rows(samples, evidence)
    events = review(rows)

    def reviewed(items):
        return [item.reviewed for item in items]

    def build(samples=samples, evidence=evidence, events=events):
        return bench.build_items(samples, evidence, queue_rows=rows, events=events)

    assert reviewed(bench.build_items(samples, evidence)) == [False, False]
    assert reviewed(build()) == [True, True]
    # 조정이 없거나 한 사람만 본 문항은 검수 완료가 아니다.
    assert reviewed(build(events=events[:2])) == [False, False]
    assert reviewed(build(events=events[:1])) == [False, False]
    # 검수한 근거와 지금 근거가 다르면 검수 완료가 아니다.
    changed = dict(evidence)
    changed["SYN-SRC-1"] = evidence["SYN-SRC-1"].model_copy(
        update={"content": "바뀐 합성 근거"}
    )
    assert reviewed(build(evidence=changed)) == [False, True]


def test_adjudicated_answer_is_the_gold_answer(loaded):
    samples, evidence = loaded
    rows = original_rows(samples, evidence)
    items = bench.build_items(
        samples, evidence, queue_rows=rows, events=review(rows, answer=2)
    )
    assert [item.answer_index for item in items] == [2, 2]


def test_one_unreviewed_item_makes_the_result_preliminary(loaded, tmp_path):
    samples, evidence = loaded
    rows = original_rows(samples, evidence)
    events = review(rows)
    solvers = {GOOD: Solver(), BAD: Solver(right=False)}
    full = bench.build_items(samples, evidence, queue_rows=rows, events=events)
    result_rows = collect(full, tmp_path / "r.jsonl", solvers)
    assert evaluate(full, result_rows)["goldStatus"] == bench.GOLD_REVIEWED

    partial = bench.build_items(samples, evidence, queue_rows=rows, events=events[:3])
    report = evaluate(partial, result_rows)
    assert report["goldStatus"] == bench.GOLD_PRELIMINARY
    assert (report["items"], report["reviewedItems"]) == (2, 1)
    markdown = bench.render_markdown(report, mode=bench.MODE_LIVE)
    assert "골든셋: **예비**" in markdown
    assert "## 근거 없이 풀기 (예비)" in markdown


def test_items_without_approved_evidence_are_refused(loaded):
    samples, evidence = loaded
    with pytest.raises(ValueError, match="without approved evidence: SYN-Q1"):
        bench.build_items(samples, {"SYN-SRC-2": evidence["SYN-SRC-2"]})


# --- 실행과 지표 ----------------------------------------------------------------


def test_accuracy_and_cost_per_model_and_condition(loaded, tmp_path):
    items = bench.build_items(*loaded)
    solvers = {GOOD: Solver(), BAD: Solver(right=False)}
    rows = collect(items, tmp_path / "r.jsonl", solvers, repeat=2)
    assert len(rows) == 2 * 2 * 2 * 2
    # 모든 모델이 같은 입력을 받는다.
    assert sorted(solvers[GOOD].prompts) == sorted(solvers[BAD].prompts)
    assert {row["prompt_version"] for row in rows} == {prompts.QS_PROMPT_VERSION}

    report = evaluate(items, rows, repeat=2)
    assert report["status"] == "EVALUATED"
    cost = 100 / 1e6 * 1.0 + 10 / 1e6 * 2.0
    for condition in bench.CONDITIONS:
        section = report["conditions"][condition]
        good, bad = section["models"][GOOD], section["models"][BAD]
        # 반복은 문항 수를 늘리지 않는다.
        assert (good["items"], good["answers"]) == (2, 4)
        assert (good["accuracy"], bad["accuracy"]) == (1.0, 0.0)
        assert good["accuracyCi95"] == [
            round(v, 4) for v in bench.wilson_interval(1.0, 2)
        ]
        assert good["costPerAnswerUsd"] == pytest.approx(cost)
        assert good["costPerCorrectUsd"] == pytest.approx(cost)
        assert bad["costPerCorrectUsd"] is None
        latency = section["latency"]
        assert all(
            g["condition"]["run_location"] == "test-box" for g in latency["groups"]
        )


def test_wilson_interval_matches_known_values():
    low, high = bench.wilson_interval(0.8, 10)
    assert (round(low, 4), round(high, 4)) == (0.4902, 0.9433)
    assert bench.wilson_interval(1.0, 10)[1] == pytest.approx(1.0)


def test_format_errors_are_wrong_answers_and_counted(loaded, tmp_path):
    items = bench.build_items(*loaded)
    solvers = {GOOD: Solver(), BAD: Solver(reply="정답은 2번")}
    report = evaluate(items, collect(items, tmp_path / "r.jsonl", solvers))
    bad = report["conditions"][bench.NO_EVIDENCE]["models"][BAD]
    assert (bad["accuracy"], bad["formatErrorRate"], bad["failedCalls"]) == (0, 1.0, 0)


@pytest.mark.parametrize("case", ["usage", "partial_usage", "price"])
def test_cost_is_null_when_tokens_or_prices_are_missing(loaded, tmp_path, case):
    items = bench.build_items(*loaded)
    usage = {"usage": None, "partial_usage": {"prompt_tokens": 1}}.get(case, USAGE)
    output_price = None if case == "price" else 2.0
    rows = collect(
        items,
        tmp_path / "r.jsonl",
        {GOOD: Solver(usage=usage), BAD: Solver()},
        prices={GOOD: metadata(GOOD, 1.0, output_price), BAD: metadata(BAD)},
    )
    models = evaluate(items, rows)["conditions"][bench.NO_EVIDENCE]["models"]
    assert models[GOOD]["costPerAnswerUsd"] is None
    assert models[GOOD]["costPerCorrectUsd"] is None
    assert models[BAD]["costPerAnswerUsd"] is not None


def test_incomplete_run_blocks_every_metric_then_resumes(loaded, tmp_path):
    items = bench.build_items(*loaded)
    output = tmp_path / "r.jsonl"
    solvers = {GOOD: Solver(), BAD: Solver(right=False, fail_times=1)}
    report = evaluate(items, collect(items, output, solvers))
    assert report["status"] == "NOT_EVALUATED_INCOMPLETE_PREDICTIONS"
    assert report["conditions"] is None
    assert report["missingAnswers"] == {BAD: 1}
    markdown = bench.render_markdown(report, mode=bench.MODE_LIVE)
    assert "정답률 |" not in markdown and "신뢰구간" not in markdown

    # 이어 실행하면 실패한 한 건만 다시 부르고, 실패 수는 남는다.
    rows = collect(items, output, solvers)
    assert len(solvers[GOOD].prompts) == 4
    assert len(solvers[BAD].prompts) == 5
    report = evaluate(items, rows)
    assert report["status"] == "EVALUATED"
    failed = [
        report["conditions"][c]["models"][BAD]["failedCalls"] for c in bench.CONDITIONS
    ]
    assert sum(failed) == 1


def test_call_limit_stops_requests_and_leaves_the_run_incomplete(loaded, tmp_path):
    items = bench.build_items(*loaded)
    solvers = {GOOD: Solver(), BAD: Solver()}
    rows = collect(
        items, tmp_path / "r.jsonl", solvers, budget=ComparisonBudget(max_calls=3)
    )
    assert len(solvers[GOOD].prompts) + len(solvers[BAD].prompts) == 3
    report = evaluate(items, rows)
    assert report["status"] == "NOT_EVALUATED_INCOMPLETE_PREDICTIONS"
    assert sum(report["missingAnswers"].values()) == 5
    # 상한에 막힌 행은 실패한 호출이 아니다.
    assert sum(report["failedCalls"].values()) == 0


def test_changed_question_is_not_mixed_with_old_rows(loaded, files, tmp_path):
    output = tmp_path / "r.jsonl"
    collect(
        bench.build_items(*loaded), output, {GOOD: Solver(), BAD: Solver()}
    )
    changed = [dict(ITEMS[0], question=ITEMS[0]["question"] + " (수정)"), ITEMS[1]]
    items = bench.build_items(
        qr.load_sample_items(write_jsonl(files[0], changed)), loaded[1]
    )
    with pytest.raises(ValueError, match="use a new output"):
        bench.read_result_rows(output, bench.build_cases(items), bench.MODE_LIVE)


# --- 비교 -----------------------------------------------------------------------


def test_overlapping_intervals_are_not_ranked():
    def model(accuracy, low, high):
        return {"accuracy": accuracy, "accuracyCi95": [low, high]}

    overlapping = {"a": model(0.8, 0.6, 0.9), "b": model(0.7, 0.5, 0.85)}
    result = bench._compare(overlapping, 1.0)
    assert (result["ranking"], result["note"]) == (None, bench.NO_DIFFERENCE)

    separate = {"a": model(0.3, 0.2, 0.4), "b": model(0.8, 0.7, 0.9)}
    assert bench._compare(separate, 1.0)["ranking"] == ["b", "a"]

    # 한 쌍이라도 겹치면 전체 순위를 매기지 않는다.
    mixed = {**separate, "c": model(0.75, 0.6, 0.85)}
    assert bench._compare(mixed, 1.0)["ranking"] is None

    easy = {"a": model(0.95, 0.94, 0.96), "b": model(0.99, 0.98, 1.0)}
    result = bench._compare(easy, 0.9)
    assert (result["ranking"], result["note"]) == (None, bench.TOO_EASY)


# --- CLI ------------------------------------------------------------------------


def cli_args(files, tmp_path, command, *extra):
    return [
        command, "--items", str(files[0]), "--evidence", str(files[1]),
        "--queue", str(tmp_path / "none.jsonl"),
        "--events", str(tmp_path / "none2.jsonl"),
        "--output", str(tmp_path / "out.jsonl"), *extra,
    ]


def test_cli_default_is_mock_and_report_has_no_item_text(files, tmp_path, capsys):
    assert cli.main(cli_args(files, tmp_path, "run")) == 0
    output = capsys.readouterr().out
    assert "a live run needs 20 call(s)" in output
    markdown = tmp_path / "report.md"
    json_output = tmp_path / "report.json"
    cli.main(
        cli_args(
            files, tmp_path, "report", "--ceiling-accuracy", "0.95",
            "--min-latency-samples", "30", "--markdown-output", str(markdown),
            "--json-output", str(json_output),
        )
    )
    text = markdown.read_text(encoding="utf-8")
    assert text.index("## 한계") < text.index("## 상태")
    assert "60점 루브릭" in text and "게이트를 바꾸지 않는다" in text
    assert "모의 실행이다" in text
    combined = text + json_output.read_text(encoding="utf-8")
    for item in ITEMS:
        for value in (item["question"], item["explanation"], item["itemId"]):
            assert value not in combined
    # 모의 실행에는 비용과 응답 시간이 없다.
    assert "잰 값이 없다" in text
    assert "null" in text


def test_cli_execute_needs_explicit_limits(files, tmp_path):
    with pytest.raises(SystemExit, match="--max-calls and --max-cost-usd"):
        cli.main(
            cli_args(files, tmp_path, "run", "--execute", "--run-location", "x")
        )
    assert not (tmp_path / "out.jsonl").exists()


def test_cli_reviewed_only_refuses_when_nothing_is_reviewed(files, tmp_path):
    with pytest.raises(SystemExit, match="no items to solve"):
        cli.main(cli_args(files, tmp_path, "run", "--reviewed-only"))
