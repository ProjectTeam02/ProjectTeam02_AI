"""P4: 실험 계획, 시간대 묶음, 캐시 기록과 회피를 검사한다.

127.0.0.1의 가짜 서버만 쓰고 외부 호출이 없다.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.core.config import Settings
from app.model_comparison import experiment as ex
from app.model_comparison.latency_summary import format_markdown, summarize_latency
from app.rag.generation.answer_generator import TUTOR_PROMPT_RULES, TUTOR_PROMPT_VERSION
from scripts import run_latency_experiment as script
from tests.test_comparison_latency_samples import row, timeout_row
from tests.test_comparison_routing import MODEL, catalog, endpoint

EVIDENCE = "GDP는 한 나라 안에서 생산된 최종 재화와 서비스의 가치다."


@pytest.fixture()
def server():
    """받은 프롬프트를 모으고 답을 돌려준다. fail에 든 순번의 요청에는 500."""
    state = {"prompts": [], "fail": set(), "on_request": None}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            state["prompts"].append(body["messages"][0]["content"])
            if state["on_request"]:
                state["on_request"]()
            if len(state["prompts"]) in state["fail"]:
                self._send(500, b"{}")
                return
            base = {
                "id": "gen", "object": "chat.completion.chunk", "created": 1,
                "model": body["model"], "provider": "Alpha Cloud",
            }
            delta = {"role": "assistant", "content": f"{EVIDENCE} [출처: 1]"}
            usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
            lines = [
                {**base, "choices": [{"index": 0, "delta": delta}]},
                {**base, "choices": [], "usage": usage},
            ]
            data = "".join(f"data: {json.dumps(line)}\n\n" for line in lines)
            self._send(200, f"{data}data: [DONE]\n\n".encode(), "text/event-stream")

        def _send(self, status, payload, kind="application/json"):
            self.send_response(status)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            del args

    http = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    state["url"] = f"http://127.0.0.1:{http.server_port}/v1"
    yield state
    http.shutdown()
    http.server_close()
    thread.join()


@pytest.fixture()
def lab(tmp_path, monkeypatch, server):
    """사례 파일, 계획 파일, 가짜 카탈로그와 설정을 갖춘 실험실."""
    cases = tmp_path / "cases.jsonl"
    corpus = [{
        "document_id": "D", "chunk_id": "D:1", "source": "test", "content": EVIDENCE,
    }]
    rows = [
        {"case_id": f"C{n}", "question": "GDP가 뭐야?" + " GDP" * n, "corpus": corpus}
        for n in range(6)
    ]
    rows.append({"case_id": "SILENT", "question": "GDP가 뭐야?", "corpus": []})
    cases.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    settings = Settings(
        _env_file=None, llm_provider="openrouter", llm_model="tutor/model",
        openrouter_api_key="sk-or-v1-fake", llm_base_url=server["url"],
    )

    class Catalog:
        async def fetch(self, model_ids):
            return {
                model_id: catalog(endpoint("alpha", "Alpha Cloud"))
                for model_id in model_ids
            }

    monkeypatch.setattr(script, "get_settings", lambda: settings)
    monkeypatch.setattr(script, "OpenRouterCatalogClient", Catalog)
    monkeypatch.setattr(script, "check_code", lambda commit: None)

    class Lab:
        path = tmp_path / "plan.json"
        output = tmp_path / "out.jsonl"

        def write(self, **changes):
            plan = {
                "schema_version": 1, "name": "t", "kind": "PINNED",
                "combinations": [{"model": MODEL, "provider": "alpha"}],
                "cases_path": str(cases), "cases_sha256": ex.file_sha256(cases),
                "case_ids": ["C0", "C1"],
                "time_blocks": [
                    {"name": "am", "repetitions": 2}, {"name": "pm", "repetitions": 1},
                ],
                "primary_metric": "generation_ms", "cache_mode": "RECORD",
                "prompt_version": TUTOR_PROMPT_VERSION, "commit": "c",
                "run_location": "box", "max_calls": 50, "max_cost_usd": 1.0,
                "min_meaningful_difference_ms": 100, **changes,
            }
            self.path.write_text(json.dumps(plan), "utf-8")
            return plan

        def run(self, block, *extra):
            return script.main(
                ["run", str(self.path), "--block", block, "--output",
                 str(self.output), *extra]
            )

        def rows(self):
            lines = self.output.read_text("utf-8").splitlines()
            return [json.loads(line) for line in lines]

    lab = Lab()
    lab.cases = cases
    lab.write()
    return lab


# --- 계획 파일 ------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"kind": "AUTO"},
        {"combinations": [{"model": MODEL}]},
        {"case_ids": ["C0", "C0"]},
        {"time_blocks": [{"name": "am", "repetitions": 0}]},
        {"max_calls": 0},
        {"min_meaningful_difference_ms": -1},
        {"primary_metric": "speed"},
        {"unknown_field": 1},
        {"schema_version": 2},
    ],
)
def test_invalid_plans_are_refused(lab, changes):
    with pytest.raises(ex.PlanError):
        ex.parse_plan(lab.write(**changes))


def test_draft_leaves_human_values_null_and_takes_only_generating_cases(lab, capsys):
    output = lab.path.with_name("draft.json")
    script.main(
        ["draft", str(lab.cases), "--name", "n", "--combination", MODEL,
         "--block", "am=3", "--block", "pm=3", "--cases-per-size", "2",
         "--primary-metric", "generation_ms", "--output", str(output)]
    )
    plan = json.loads(output.read_text("utf-8"))
    assert [plan[name] for name in ex.HUMAN_FIELDS] == [None] * 4
    assert sorted(plan["case_ids"]) == [f"C{n}" for n in range(6)]
    assert plan["kind"] == "AUTO" and plan["prompt_version"] == TUTOR_PROMPT_VERSION
    assert "still to be decided" in capsys.readouterr().out


def test_cases_are_taken_from_both_ends_and_the_middle():
    lengths = {name: index for index, name in enumerate("abcdefg")}
    assert ex.pick_by_length(lengths, 1) == {
        "short": ["a"], "middle": ["d"], "long": ["g"],
    }
    with pytest.raises(ex.PlanError, match="only 7"):
        ex.pick_by_length(lengths, 3)


def test_live_run_needs_every_human_value(lab, server):
    lab.write(min_meaningful_difference_ms=None, run_location=None)
    with pytest.raises(SystemExit, match="run_location, min_meaningful"):
        lab.run("am", "--execute")
    assert server["prompts"] == [] and not lab.output.exists()


def test_default_run_is_mock(lab, server):
    lab.run("am")
    assert server["prompts"] == []
    assert {r["mode"] for r in lab.rows()} == {"mock"}
    with pytest.raises(SystemExit, match="mixes mock and live"):
        lab.run("am", "--execute")


def test_changed_cases_or_silent_cases_are_refused(lab):
    lab.write(case_ids=["C0", "SILENT"])
    with pytest.raises(SystemExit, match="never reach the model: SILENT"):
        lab.run("am")
    lab.write(cases_sha256="0" * 64)
    with pytest.raises(SystemExit, match="case file differs"):
        lab.run("am")


def test_code_must_match_the_commit_in_the_plan():
    with pytest.raises(ex.PlanError, match="not found"):
        script.check_code("0" * 40)


def test_unknown_model_is_not_accepted(lab):
    plan = ex.parse_plan(lab.write(
        kind="AUTO", combinations=[{"model": "no/model"}, {"model": "tutor/model"}]
    ))
    with pytest.raises(ex.PlanError, match="no/model"):
        ex.base_specs(plan, script.get_settings())


# --- 시간대 묶음 실행 -------------------------------------------------------------


def test_blocks_run_in_order_and_rows_name_their_block(lab, server):
    with pytest.raises(SystemExit, match="'am' is not finished"):
        lab.run("pm", "--execute")
    lab.run("am", "--execute")
    lab.run("am", "--execute")  # 끝난 묶음은 다시 부르지 않는다
    assert len(server["prompts"]) == 4
    lab.run("pm", "--execute")
    rows = lab.rows()
    found = [
        (r["conditions"]["time_block"], r["conditions"]["repetition"]) for r in rows
    ]
    assert found == [("am", 1)] * 2 + [("am", 2)] * 2 + [("pm", 3)] * 2
    sha256 = ex.file_sha256(lab.path)
    assert {r["conditions"]["plan_sha256"] for r in rows} == {sha256}
    assert {r["status"] for r in rows} == {"ok"}
    # 묶음마다 첫 호출(연결 수립)이 따로 표시된다.
    assert sum(r["conditions"]["first_call_for_model"] for r in rows) == 2
    (group,) = summarize_latency(rows, min_samples=1)["groups"]
    assert group["time_blocks"] == {"am": 3, "pm": 1}


def test_limits_count_the_earlier_blocks(lab, server):
    lab.write(max_calls=6)
    lab.run("am", "--execute")
    server["fail"] = {5}  # 재시도 때문에 마지막 사례의 호출이 모자란다
    lab.run("pm", "--execute")
    assert len(server["prompts"]) == 6
    # 보내지 못한 행을 끝난 것으로 세지 않는다.
    plan, sha256 = ex.load_plan(lab.path)
    progress = ex.check_progress(plan, sha256, lab.rows(), ex.MODE_LIVE)
    assert progress.calls == 6 and progress.remaining == {"am": 0, "pm": 1}


def test_plan_above_its_own_call_limit_does_not_start(lab, server):
    lab.write(max_calls=5)
    with pytest.raises(SystemExit, match="needs 6 calls, above max_calls"):
        lab.run("am", "--execute")
    assert server["prompts"] == []


def test_failed_call_is_a_result_and_is_not_repeated(lab, server):
    server["fail"] = {1, 2}
    lab.run("am", "--execute")
    assert [r["status"] for r in lab.rows()].count("error") == 1
    calls = len(server["prompts"])
    lab.run("am", "--execute")
    assert len(server["prompts"]) == calls


def test_plan_changed_during_the_run_stops_it(lab, server):
    def change():
        if len(server["prompts"]) == 2:
            lab.write(min_meaningful_difference_ms=1)

    server["on_request"] = change
    with pytest.raises(SystemExit, match="changed during the run"):
        lab.run("am", "--execute")
    assert len(server["prompts"]) == 2 and len(lab.rows()) == 2
    server["on_request"] = None
    with pytest.raises(SystemExit, match="another plan"):
        lab.run("am", "--execute")
    assert len(server["prompts"]) == 2


# --- 비용 ------------------------------------------------------------------------


def test_expected_cost_uses_reported_tokens_or_stays_unknown(lab, capsys):
    plan = ex.parse_plan(lab.write())
    reported = [
        {"model_id": MODEL, "case_id": case_id, "mode": "live_smoke",
         "usage": {"input_tokens": 1000, "output_tokens": tokens}}
        for case_id, tokens in (("C0", 100), ("C0", 300), ("C1", 200))
    ]
    prices = {(MODEL, "alpha"): (1.0, 2.0)}
    tokens = ex.measured_tokens(reported)
    assert tokens[(MODEL, "C0")] == (1000, 200)
    assert ex.planned_calls(plan) == 6
    cost = ex.expected_cost(plan, prices, tokens)
    assert cost == pytest.approx(2 * 3 * 0.0014)
    # 하나라도 모르면 일부만 더한 값을 내지 않는다.
    del tokens[(MODEL, "C1")]
    assert ex.expected_cost(plan, prices, tokens) is None
    script.main(["check", str(lab.path)])
    assert "earlier): unknown" in capsys.readouterr().out


# --- 캐시 ------------------------------------------------------------------------


def test_avoiding_the_cache_changes_only_the_start_of_the_prompt(lab, server):
    lab.run("am", "--execute")
    plain = list(server["prompts"])
    assert plain[0] == plain[2] and plain[0].startswith(TUTOR_PROMPT_RULES)
    assert {r["conditions"]["cache_mode"] for r in lab.rows()} == {"RECORD"}

    server["prompts"].clear()
    lab.write(cache_mode="AVOID")
    lab.output = lab.output.with_name("avoid.jsonl")
    lab.run("am", "--execute")
    avoided = server["prompts"]
    assert len({prompt.split("\n", 1)[0] for prompt in avoided}) == 4
    assert [prompt.split("\n", 1)[1] for prompt in avoided] == plain
    assert {r["conditions"]["cache_mode"] for r in lab.rows()} == {"AVOID"}


def test_summary_splits_cache_hits_misses_and_unknown():
    rows = [
        row(1000.0, cached_input_tokens=0), row(1200.0, cached_input_tokens=0),
        row(400.0, cached_input_tokens=1024), row(700.0), timeout_row(),
    ]
    summary = summarize_latency(rows, min_samples=2)
    (group,) = summary["groups"]
    parts = group["by_cache"]
    assert {k: v["sample_count"] for k, v in parts.items()} == {
        "miss": 2, "hit": 1, "unknown": 2,
    }
    assert parts["hit"]["metrics"]["generation_ms"]["median"] == 400.0
    assert parts["unknown"]["metrics"]["generation_ms"]["at_least"]["max"] == 20000
    text = format_markdown(summary)
    assert "| 적중 | 1 (표본 부족) |" in text and "| 모름 | 2 |" in text


def test_cache_avoiding_rows_are_a_separate_condition():
    rows = [row(cache_mode="RECORD"), row(cache_mode="AVOID")]
    assert len(summarize_latency(rows, min_samples=1)["groups"]) == 2
