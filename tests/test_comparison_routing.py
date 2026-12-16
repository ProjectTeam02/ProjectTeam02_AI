"""P2: 제공사 고정(PINNED)과 자동 라우팅(AUTO)의 요청, 기록, 집계를 검사한다.

127.0.0.1의 가짜 서버만 쓰고 외부 호출이 없다.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from app.core.config import Settings
from app.model_comparison.catalog import MODEL_SPECS
from app.model_comparison.latency_summary import format_markdown, summarize_latency
from app.model_comparison.openrouter_catalog import (
    OpenRouterModelMetadata,
    _providers_from_payload,
)
from app.model_comparison.routing import ProviderPin, parse_pins, pinned_specs
from app.model_comparison.runner import ComparisonBudget, ModelComparisonRunner
from app.rag.indexing.llm_factory import LLMFactory
from scripts import compare_tutor_models
from tests.test_comparison_latency_samples import row, timeout_row
from tests.test_model_comparison import comparison_case

SPEC = MODEL_SPECS[0]
MODEL = SPEC.model_id
PARAMETERS = ["max_tokens", "temperature"]


def endpoint(tag, name, tier=None, parameters=PARAMETERS, price="0.000002"):
    return {
        "tag": tag, "provider_name": name, "service_tier": tier, "status": 0,
        "quantization": "fp8", "supported_parameters": parameters,
        "pricing": {"prompt": "0.000001", "completion": price},
    }


def catalog(*endpoints) -> OpenRouterModelMetadata:
    return OpenRouterModelMetadata(
        model_id=MODEL, name=None, available=True, reason=None, context_window=1000,
        input_price_per_million=9.0, output_price_per_million=9.0,
        supported_parameters=tuple(PARAMETERS), structured_output_supported=False,
        endpoints=(), fetched_at="t",
        providers=_providers_from_payload({"data": {"endpoints": list(endpoints)}}),
    )


CATALOG = catalog(
    endpoint("alpha", "Alpha Cloud"),
    endpoint("alpha/fast", "Alpha Cloud", "priority", price="0.000004"),
    endpoint("beta/eu", "Beta"),
)


# --- 슬러그 맞추기 ----------------------------------------------------------------


def test_pin_takes_name_quantization_and_price_from_the_catalog():
    (spec,) = pinned_specs(MODEL_SPECS, [(MODEL, "alpha")], {MODEL: CATALOG})
    assert spec.provider == ProviderPin("alpha", "Alpha Cloud", "fp8", 1.0, 2.0)
    assert spec.key == (MODEL, "alpha")
    (fast,) = pinned_specs(MODEL_SPECS, [(MODEL, "alpha/fast")], {MODEL: CATALOG})
    assert fast.provider.output_price_per_million == 4.0


@pytest.mark.parametrize("slug", ["beta", "gamma", "Alpha Cloud"])
def test_unlisted_slug_is_refused_and_the_listed_ones_are_shown(slug):
    with pytest.raises(ValueError, match="alpha, alpha/fast, beta/eu"):
        pinned_specs(MODEL_SPECS, [(MODEL, slug)], {MODEL: CATALOG})


def test_base_slug_that_also_matches_a_region_is_refused():
    listing = catalog(endpoint("alpha", "Alpha"), endpoint("alpha/us", "Alpha"))
    with pytest.raises(ValueError, match="alpha/us"):
        pinned_specs(MODEL_SPECS, [(MODEL, "alpha")], {MODEL: listing})


def test_parameters_missing_from_the_endpoint_are_reported_not_dropped():
    listing = catalog(endpoint("alpha", "Alpha", parameters=["temperature"]))
    (spec,) = pinned_specs(MODEL_SPECS, [(MODEL, "alpha")], {MODEL: listing})
    assert spec.provider.unlisted_parameters == ("max_tokens",)


def test_pin_arguments_are_checked():
    assert parse_pins(["a/b=c/d", "a/b=e"]) == [("a/b", "c/d"), ("a/b", "e")]
    for bad in (["a/b"], ["a/b="], ["=c"], ["a=b", "a=b"]):
        with pytest.raises(ValueError):
            parse_pins(bad)
    with pytest.raises(ValueError, match="unknown"):
        pinned_specs(MODEL_SPECS, [("no/model", "alpha")], None)


# --- 요청과 기록 -----------------------------------------------------------------


@pytest.fixture()
def provider_server():
    """요청 본문을 모으고 정해진 조각을 스트리밍한다. missing 슬러그에는 404."""
    state = {"bodies": [], "usage": {}, "provider": "Alpha Cloud",
             "reasoning": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            state["bodies"].append(body)
            if body.get("provider", {}).get("only") == ["missing"]:
                payload = b'{"error":{"code":404,"message":"No endpoints found"}}'
                self._send(404, "application/json", payload)
                return
            base = {
                "id": "gen-1", "object": "chat.completion.chunk", "created": 1,
                "model": body["model"],
            }
            if state["provider"]:
                base["provider"] = state["provider"]
            text = "GDP는 한 나라 안에서 생산된 최종 재화와 서비스의 가치예요."
            if not body.get("stream"):
                message = {"role": "assistant", "content": text}
                choice = {"index": 0, "finish_reason": "stop", "message": message}
                payload = {**base, "object": "chat.completion", "choices": [choice]}
                self._send(200, "application/json", json.dumps(payload).encode())
                return

            def chunk(delta, finish=None, **extra):
                choice = {"index": 0, "delta": delta, "finish_reason": finish}
                return {**base, "choices": [choice], **extra}

            usage = {
                "prompt_tokens": 2000, "completion_tokens": 10, "total_tokens": 2010,
                **state["usage"],
            }
            lines = [
                *(chunk(delta) for delta in state["reasoning"]),
                chunk({"role": "assistant", "content": text}),
                chunk({"content": ""}, "stop"),
                {**base, "choices": [], "usage": usage},
            ]
            data = "".join(f"data: {json.dumps(line)}\n\n" for line in lines)
            self._send(200, "text/event-stream", f"{data}data: [DONE]\n\n".encode())

        def _send(self, status, kind, payload):
            self.send_response(status)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            del args

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state["url"] = f"http://127.0.0.1:{server.server_port}/v1"
    yield state
    server.shutdown()
    server.server_close()
    thread.join()


def settings(server) -> Settings:
    return Settings(
        _env_file=None, llm_provider="openrouter", llm_model=MODEL,
        openrouter_api_key="sk-or-v1-fake", llm_base_url=server["url"],
    )


def pinned(slug, name="Alpha Cloud"):
    return dataclasses.replace(SPEC, provider=ProviderPin(slug, name, None, 1.0, 2.0))


def case(number=1):
    return dataclasses.replace(comparison_case(), case_id=f"C{number}")


async def run(server, output: Path, *specs, cases=None, budget=None, **kwargs):
    runner = ModelComparisonRunner(
        settings=settings(server), model_specs=specs, budget=budget
    )
    await runner.run(
        cases or [case()], str(output), execute=True, run_location="box", **kwargs
    )
    return [json.loads(line) for line in output.read_text("utf-8").splitlines()]


@pytest.mark.asyncio
async def test_only_pinned_requests_carry_a_provider_object(provider_server, tmp_path):
    factory = LLMFactory(settings(provider_server))
    await factory.create().acomplete("x")
    await run(provider_server, tmp_path / "pinned.jsonl", pinned("alpha"))
    await run(provider_server, tmp_path / "auto.jsonl", SPEC)
    await factory.create().acomplete("x")
    before, pin, auto, after = provider_server["bodies"]
    assert pin["provider"] == {
        "only": ["alpha"], "allow_fallbacks": False, "require_parameters": True,
    }
    # 운영이 쓰는 LLMFactory의 요청은 고정 실행 뒤에도 한 글자도 바뀌지 않는다.
    assert before == after and "provider" not in before
    # AUTO와 고정 실행의 차이는 provider 객체뿐이다.
    assert {k: v for k, v in pin.items() if k != "provider"} == auto
    # AUTO와 운영 요청의 차이는 스트리밍과 질문뿐이다.
    assert set(auto) - set(before) == {"stream_options"}
    for key in set(before) - {"stream", "messages"}:
        assert auto[key] == before[key]


@pytest.mark.asyncio
async def test_rows_record_routing_generation_cache_and_finish(
    provider_server, tmp_path
):
    provider_server["usage"] = {
        "prompt_tokens_details": {"cached_tokens": 1024, "cache_write_tokens": 0}
    }
    (line,) = await run(provider_server, tmp_path / "a.jsonl", pinned("alpha"))
    conditions = line["conditions"]
    assert line["status"] == "ok" and line["schema_version"] == 3
    assert conditions["routing_mode"] == "PINNED"
    assert conditions["requested_provider"] == "alpha"
    assert conditions["requested_provider_name"] == "Alpha Cloud"
    assert conditions["response_provider"] == "Alpha Cloud"
    assert conditions["generation_id"] == "gen-1"
    assert conditions["cached_input_tokens"] == 1024
    assert conditions["cache_write_tokens"] == 0
    assert conditions["finish_reason"] == "stop"
    # 고정한 엔드포인트의 단가로 계산한다.
    assert line["estimated_cost_usd"] == pytest.approx(0.002 + 0.00002)


@pytest.mark.asyncio
async def test_reasoning_chunks_are_seen_through_the_real_adapter(
    provider_server, tmp_path
):
    provider_server["reasoning"] = [{"content": "", "reasoning": "추론원문표식"}]
    output = tmp_path / "a.jsonl"
    (line,) = await run(provider_server, output, pinned("alpha"))
    assert line["first_reasoning_ms"] is not None
    assert line["first_reasoning_ms"] <= line["ttft_ms"]
    assert line["content_chunk_count"] == 1 and line["tpot_ms"] is None
    assert "추론원문표식" not in output.read_text("utf-8")
    # 어댑터는 content가 null인 첫 조각을 넘기지 않는다. 있는 척 채우지 않는다.
    provider_server["reasoning"] = [{"content": None, "reasoning": "생각"}]
    (line,) = await run(provider_server, tmp_path / "b.jsonl", pinned("alpha"))
    assert line["first_reasoning_ms"] is None and line["status"] == "ok"


@pytest.mark.asyncio
async def test_values_the_response_does_not_report_stay_null(provider_server, tmp_path):
    provider_server["provider"] = None
    (line,) = await run(provider_server, tmp_path / "a.jsonl", SPEC)
    conditions = line["conditions"]
    assert conditions["routing_mode"] == "AUTO"
    for name in (
        "requested_provider", "requested_provider_name", "response_provider",
        "cached_input_tokens", "cache_write_tokens",
    ):
        assert conditions[name] is None, name


@pytest.mark.asyncio
async def test_404_marks_only_that_combination_and_is_not_repeated(
    provider_server, tmp_path
):
    budget = ComparisonBudget(max_retries=2)
    rows = await run(
        provider_server, tmp_path / "a.jsonl", pinned("missing"), pinned("alpha"),
        cases=[case(1), case(2), case(3)], budget=budget,
    )
    by_slug: dict[str, list] = {"missing": [], "alpha": []}
    for line in rows:
        by_slug[line["conditions"]["requested_provider"]].append(line)
    statuses = [line["status"] for line in by_slug["missing"]]
    assert statuses == ["excluded_condition_not_met"] * 3
    assert by_slug["missing"][0]["error"]["provider_status"] == 404
    assert [line["status"] for line in by_slug["alpha"]] == ["ok"] * 3
    sent = [body["provider"]["only"][0] for body in provider_server["bodies"]]
    assert sent.count("missing") == 1 and sent.count("alpha") == 3
    assert all(
        body["provider"]["require_parameters"] and "max_tokens" in body
        for body in provider_server["bodies"]
    )


@pytest.mark.asyncio
async def test_providers_and_auto_resume_separately(provider_server, tmp_path):
    output = tmp_path / "a.jsonl"
    await run(provider_server, output, pinned("alpha"))
    await run(provider_server, output, pinned("alpha"), pinned("beta/eu", "Beta"))
    rows = await run(provider_server, output, SPEC)
    assert [line["conditions"]["requested_provider"] for line in rows] == [
        "alpha", "beta/eu", None,
    ]
    assert len(provider_server["bodies"]) == 3


# --- 집계 ------------------------------------------------------------------------


def pinned_row(provider="Alpha Cloud", make=row, **kwargs):
    return make(
        provider=provider, routing_mode="PINNED", requested_provider="alpha",
        requested_provider_name="Alpha Cloud", **kwargs,
    )


def test_rows_from_another_or_unnamed_provider_are_excluded_and_counted():
    rows = [pinned_row(), pinned_row(), pinned_row("Beta"), pinned_row(None)]
    summary = summarize_latency(rows, min_samples=1)
    (group,) = summary["groups"]
    assert group["sample_count"] == 2
    (excluded,) = summary["pinned_rows_excluded"]
    assert excluded["requested_provider"] == "alpha"
    assert excluded["provider_different"] == excluded["provider_missing"] == 1
    assert summary["stability"][0]["calls"] == 2
    text = format_markdown(summary)
    assert "다른 제공자가 응답 1건, 제공자 값 없음 1건" in text


def test_pinned_row_without_a_catalog_name_is_not_guessed():
    unknown = pinned_row()
    unknown["conditions"]["requested_provider_name"] = None
    summary = summarize_latency([unknown], min_samples=1)
    assert summary["groups"] == []
    assert summary["pinned_rows_excluded"][0]["provider_different"] == 1


def test_pinned_timeout_belongs_to_the_only_provider_it_could_reach():
    rows = [pinned_row(), pinned_row(None, make=timeout_row)]
    summary = summarize_latency(rows, min_samples=1)
    (group,) = summary["groups"]
    assert group["sample_count"] == 2 and group["timeout_samples"] == 1
    assert group["labels"] == [] and summary["pinned_rows_excluded"] == []


def test_auto_and_pinned_rows_are_never_merged_or_ranked_together():
    auto = row(500.0, provider="Alpha Cloud", routing_mode="AUTO")
    older = row(700.0, provider="Alpha Cloud")
    summary = summarize_latency([auto, pinned_row(), older], min_samples=1)
    modes = {g["condition"]["routing_mode"]: g for g in summary["groups"]}
    assert set(modes) == {"AUTO", "PINNED", None}
    assert all(group["rank"] == 1 for group in modes.values())


# --- CLI -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--pin", f"{MODEL}=alpha", "--model", MODEL], "--model"),
        (["--pin", "no/model=alpha"], "unknown"),
        (["--pin", MODEL], "MODEL=PROVIDER_SLUG"),
    ],
)
def test_cli_refuses_bad_pins_before_any_request(tmp_path: Path, extra, message):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"case_id": "A", "question": "q"}) + "\n", "utf-8")
    args = compare_tutor_models.build_parser().parse_args([str(path), *extra])
    with pytest.raises(SystemExit, match=message):
        asyncio.run(compare_tutor_models.run(args))


def test_cli_mock_run_records_the_requested_pin(tmp_path: Path):
    path, output = tmp_path / "cases.jsonl", tmp_path / "out.jsonl"
    path.write_text(json.dumps({"case_id": "A", "question": "q"}) + "\n", "utf-8")
    args = compare_tutor_models.build_parser().parse_args(
        [str(path), "--output", str(output), "--pin", f"{MODEL}=alpha",
         "--pin", f"{MODEL}=beta/eu"]
    )
    asyncio.run(compare_tutor_models.run(args))
    rows = [json.loads(line) for line in output.read_text("utf-8").splitlines()]
    assert [r["conditions"]["requested_provider"] for r in rows] == ["alpha", "beta/eu"]
